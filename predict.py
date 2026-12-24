#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
r"""Ground a text in an image or a video with ConCor-1 or ConCor-2.

The text is not a query: the model decides which spans are grounded, groups co-referring
mentions, segments what they refer to, and decides how many correspondences exist.

    # an image and a caption
    python predict.py --model concor2 --image examples/bear.jpg \
        --text "A brown bear sits in lush green grass." --output_dir outputs/

    # a category list is just another text
    python predict.py --model concor1 --image examples/bear.jpg --text "bear . grass . tree . person"

    # a video (ConCor-2): objects with a mask on every input frame, and actions with a temporal mask
    python predict.py --model concor2 --video examples/handstand.mp4 \
        --text "A man tries to handstand on a rock. But he flips forward." --output_dir outputs/

    # many pairs: a JSON list of {"image" or "video": path, "text": str}
    python predict.py --model concor1 --input_json examples/examples.json --output_dir outputs/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

# See train.py: an allocator hint that must be set before NumPy is imported.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from concor import ConCorModel, ConCorProcessor  # noqa: E402
from concor.processing_concor import describe_video, load_frames  # noqa: E402
from concor.visualization import render_correspondences, render_text_html, render_video_correspondences  # noqa: E402

DEFAULT_CHECKPOINTS = {"concor1": "UWGZQ/ConCor-1", "concor2": "UWGZQ/ConCor-2-0.8B"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(DEFAULT_CHECKPOINTS), required=True, help="model family")
    parser.add_argument("--checkpoint", default=None, help="Hub id or checkpoint folder (default: the released model)")
    parser.add_argument("--device", default=None, help="default: cuda when available")
    parser.add_argument("--attn_implementation", default=None, help="e.g. flash_attention_2 or sdpa")

    source = parser.add_argument_group("input: --text with --image or --video, or --input_json")
    source.add_argument("--image", type=Path, default=None)
    source.add_argument("--video", type=Path, default=None, help="a video file or a folder of frames")
    source.add_argument("--source_fps", type=float, default=None, help="frame rate of a folder of frames")
    source.add_argument("--text", default=None, help="caption, referring expression or category list")
    source.add_argument("--input_json", type=Path, default=None, help="paths resolve relative to the JSON file")

    parser.add_argument("--output_dir", type=Path, default=None, help="write figures and correspondences.json here")
    parser.add_argument("--save_html", action="store_true", help="also write the grounded text as HTML")

    thresholds = parser.add_argument_group(
        "thresholds (default: those stored with the checkpoint)",
        "A score threshold is on the scale of the printed score: the presence probability for ConCor-1 and "
        "sqrt(presence x alignment) for ConCor-2.",
    )
    for name in ("score", "mask", "text", "nms_iou", "action_score", "action_temporal", "action_text"):
        thresholds.add_argument(f"--{name}_threshold", type=float, default=None)

    args = parser.parse_args()
    if (args.input_json is None) == (args.text is None):
        parser.error("give either --text (with --image or --video) or --input_json")
    if args.text is not None and (args.image is None) == (args.video is None):
        parser.error("--text needs exactly one of --image and --video")
    return args


def load_pairs(args: argparse.Namespace) -> List[Dict]:
    """The inputs as a list of `{"image" | "video": Path, "text": str}`."""
    if args.input_json is None:
        key = "image" if args.image is not None else "video"
        return [{key: args.image or args.video, "text": args.text}]
    entries = json.loads(args.input_json.read_text())
    root = args.input_json.resolve().parent
    pairs = []
    for position, entry in enumerate(entries):
        key = "image" if "image" in entry else "video"
        if "text" not in entry or key not in entry:
            raise SystemExit(f"Entry {position} of {args.input_json} needs 'text' and 'image' or 'video'.")
        pairs.append({key: root / entry[key], "text": entry["text"]})
    return pairs


def video_input(path: Path):
    """A video file as it is, a folder of frames as the sorted list of its image files."""
    if path.is_dir():
        frames = sorted(p for p in path.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        if not frames:
            raise SystemExit(f"No .jpg or .png frames in {path}")
        return frames
    return path


def describe(correspondences: List[Dict], kind: str) -> str:
    """One line per correspondence."""
    lines = []
    for index, item in enumerate(correspondences):
        phrases = " / ".join(item["text_phrases"]) or "(no text span)"
        if kind == "action":
            where = ", ".join(f"{start:.1f}-{end:.1f} s" for start, end in item["segments"]) or "(no frame)"
        else:
            where = f"mask {100.0 * item['mask'].mean():.2f}%"
        lines.append(
            f"  {kind} {index + 1:2d}  score={item['score']:.3f}  {where}  spans={item['text_spans']}  |  {phrases}"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    pairs = load_pairs(args)
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINTS[args.model]
    print(f"Loading {checkpoint} ...", flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs = {} if args.attn_implementation is None else {"attn_implementation": args.attn_implementation}
    model = ConCorModel.from_pretrained(checkpoint, **load_kwargs).to(device).eval()
    processor = ConCorProcessor.from_pretrained(checkpoint, config=model.config)
    if model.config.model_name != args.model:
        raise SystemExit(f"--model {args.model} was given, but {checkpoint} is a {model.config.model_name} checkpoint.")
    thresholds = {key: value for key, value in vars(args).items() if key.endswith("_threshold") and value is not None}
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for index, pair in enumerate(pairs):
        is_video = "video" in pair
        path = pair["video"] if is_video else pair["image"]
        if is_video:
            if processor.video_inputs is None:
                raise SystemExit(f"{checkpoint} is an image model: it takes --image, not --video.")
            source = video_input(path)
            result = model.predict(processor, video=source, text=pair["text"], source_fps=args.source_fps, **thresholds)
        else:
            image = Image.open(path).convert("RGB")
            result = model.predict(processor, image=image, text=pair["text"], **thresholds)

        print(f"\n[{index + 1}/{len(pairs)}] {path}\n  text: {pair['text']}")
        print(describe(result["objects"], "object") or "  no object correspondence")
        if is_video:
            print(describe(result["actions"], "action") or "  no action correspondence")

        # The JSON file carries the spans and the timing; the figure carries the pixels.
        records.append(
            {
                "input": str(path),
                "text": pair["text"],
                "objects": [
                    {
                        "score": item["score"],
                        "text_spans": item["text_spans"],
                        "text_phrases": item["text_phrases"],
                        "mask_area_fraction": float(item["mask"].mean()),
                    }
                    for item in result["objects"]
                ],
                "actions": [
                    {
                        "score": item["score"],
                        "text_spans": item["text_spans"],
                        "text_phrases": item["text_phrases"],
                        "segments": item["segments"],
                    }
                    for item in result["actions"]
                ],
                **({"frame_times": result["frame_times"]} if is_video else {}),
            }
        )
        if args.output_dir is None:
            continue
        stem = f"{index:03d}_{path.stem}"
        if is_video:
            description = describe_video(source, args.source_fps, default_fps=model.config.video_fps)
            frames = [Image.fromarray(frame) for frame in load_frames(description, result["frame_indices"])]
            figure = render_video_correspondences(frames, pair["text"], result["objects"], result["actions"])
        else:
            figure = render_correspondences(image, pair["text"], result["objects"])
        figure.save(args.output_dir / f"{stem}.png")
        if args.save_html:
            html = render_text_html(pair["text"], result["objects"] + result["actions"])
            (args.output_dir / f"{stem}.html").write_text(html, encoding="utf-8")

    if args.output_dir is not None:
        path = args.output_dir / "correspondences.json"
        path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {len(records)} result(s) to {args.output_dir}")


if __name__ == "__main__":
    main()
