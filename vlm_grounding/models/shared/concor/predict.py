#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Predict ConCor masks and spans without loading a training or evaluation dataset."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List


@dataclass
class PredictionModel:
    name: str = ""
    checkpoint: str = ""
    device: str | None = None
    attn_implementation: str | None = None


@dataclass
class PredictionInput:
    image: str | None = None
    video: str | None = None
    text: str | None = None
    source_fps: float | None = None
    input_json: str | None = None

    def validate(self):
        if self.source_fps is not None and self.source_fps <= 0:
            raise ValueError("input.source_fps must be positive")
        if self.input_json is not None and any(v is not None for v in (self.text, self.video, self.image)):
            raise ValueError("provide input_json or a single image/video and text")
        if self.image is not None and self.video is not None:
            raise ValueError("provide only one of --image and --video")


@dataclass
class Thresholds:
    score_threshold: float | None = None
    mask_threshold: float | None = None
    text_threshold: float | None = None
    nms_iou_threshold: float | None = None
    action_score_threshold: float | None = None
    action_temporal_threshold: float | None = None
    action_text_threshold: float | None = None

    def validate(self):
        for key, value in asdict(self).items():
            if value is not None and (type(value) not in (int, float) or not 0 <= value <= 1):
                raise ValueError(f"thresholds.{key} must be in [0,1]")


@dataclass
class PredictSettings:
    model: PredictionModel = field(default_factory=PredictionModel)
    input: PredictionInput = field(default_factory=PredictionInput)
    thresholds: Thresholds = field(default_factory=Thresholds)
    output_dir: str | None = None
    save_html: bool = False

    def validate(self):
        if self.input.video is not None:
            self.check_video()

    def check_video(self):
        if self.model.name == "concor1":
            raise ValueError("ConCor-1 takes --image. For --video use --model concor2.")


def add_predict_options(parser):
    parser.add_argument("--device", dest="model.device", help="default: cuda when available")
    parser.add_argument("--attn_implementation", "--attn-implementation", dest="model.attn_implementation")
    parser.add_argument("--save_html", "--save-html", action="store_true")
    source = parser.add_argument_group("input: text with an image/video, or a list of requests")
    source.add_argument("--image", dest="input.image")
    source.add_argument("--video", dest="input.video", help="video file or folder of frames")
    source.add_argument("--text", dest="input.text", help="caption, expression or category list")
    source.add_argument("--source_fps", "--source-fps", type=float, dest="input.source_fps")
    source.add_argument("--input_json", "--input-json", dest="input.input_json")
    thresholds = parser.add_argument_group("thresholds (default: checkpoint values)")
    for key in Thresholds.__annotations__:
        thresholds.add_argument("--" + key, "--" + key.replace("_", "-"), type=float, dest="thresholds." + key)


def load_pairs(args: PredictionInput) -> List[Dict]:
    """Resolve JSON media paths relative to the input file."""
    if args.input_json is None:
        if not (args.text and args.text.strip() and (args.image or args.video)):
            raise ValueError("provide --text with --image or --video, or use --input_json")
        key = "image" if args.image else "video"
        return [{key: Path(args.image or args.video), "text": args.text}]
    path = Path(args.input_json)
    entries = json.loads(path.read_text())
    root = path.resolve().parent
    pairs = []
    for position, entry in enumerate(entries):
        if "text" not in entry or ("image" in entry) == ("video" in entry):
            raise ValueError(f"Entry {position} of {path} needs text and one image or video.")
        key = "image" if "image" in entry else "video"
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


def predict(settings: PredictSettings, args) -> None:
    try:
        pairs = load_pairs(settings.input)
        if any("video" in pair for pair in pairs):
            settings.check_video()
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    name, checkpoint = settings.model.name, settings.model.checkpoint
    if not checkpoint:
        raise SystemExit("provide --checkpoint or set model.checkpoint")
    output_dir = Path(settings.output_dir) if settings.output_dir else None
    import torch
    from PIL import Image

    from vlm_grounding.models.shared.concor.visualization import (
        render_correspondences,
        render_text_html,
        render_video_correspondences,
    )
    from vlm_grounding.models.shared.hf.modeling_concor import ConCorModel
    from vlm_grounding.models.shared.hf.processing_concor import ConCorProcessor, describe_video, load_frames

    print(f"Loading {checkpoint} ...", flush=True)
    device = settings.model.device or ("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs = (
        {}
        if settings.model.attn_implementation is None
        else {"attn_implementation": settings.model.attn_implementation}
    )
    model = ConCorModel.from_pretrained(checkpoint, **load_kwargs).to(device).eval()
    processor = ConCorProcessor.from_pretrained(checkpoint, config=model.config)
    if model.config.model_name != name:
        raise SystemExit(f"--model {name} was given, but {checkpoint} is a {model.config.model_name} checkpoint.")
    thresholds = {key: value for key, value in asdict(settings.thresholds).items() if value is not None}
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for index, pair in enumerate(pairs):
        is_video = "video" in pair
        path = pair["video"] if is_video else pair["image"]
        if is_video:
            if processor.video_inputs is None:
                raise SystemExit(f"{checkpoint} is an image model: it takes --image, not --video.")
            source = video_input(path)
            result = model.predict(
                processor, video=source, text=pair["text"], source_fps=settings.input.source_fps, **thresholds
            )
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
        if output_dir is None:
            continue
        stem = f"{index:03d}_{path.stem}"
        if is_video:
            description = describe_video(source, settings.input.source_fps, default_fps=model.config.video_fps)
            frames = [Image.fromarray(frame) for frame in load_frames(description, result["frame_indices"])]
            figure = render_video_correspondences(frames, pair["text"], result["objects"], result["actions"])
        else:
            figure = render_correspondences(image, pair["text"], result["objects"])
        figure.save(output_dir / f"{stem}.png")
        if settings.save_html:
            html = render_text_html(pair["text"], result["objects"] + result["actions"])
            (output_dir / f"{stem}.html").write_text(html, encoding="utf-8")

    if output_dir is not None:
        path = output_dir / "correspondences.json"
        path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nWrote {len(records)} result(s) to {output_dir}")
