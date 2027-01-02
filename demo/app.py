#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Local Gradio demo for ConCor-1 and ConCor-2.

    pip install -e ".[demo]"
    python demo/app.py --checkpoint UWGZQ/ConCor-2-0.8B            # images and videos
    python demo/app.py --checkpoint UWGZQ/ConCor-1                 # images
    python demo/app.py --checkpoint /path/to/checkpoint --port 7861 --share

Give it an image or a video and its text. It returns every correspondence between a text
span and what it refers to: instance masks for objects and, for videos, temporal masks for
actions, each in the colour of its text span.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

# The linear-attention kernels are compiled at runtime; keep their cache somewhere writable.
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
# See vlm_grounding/catalog.py, an allocator hint that must be set before NumPy is imported.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run from a checkout without installing

from vlm_grounding.models.concor import ConCorModel, ConCorOutput, ConCorProcessor  # noqa: E402
from vlm_grounding.models.shared.concor.visualization import (  # noqa: E402
    PALETTE,
    label_for,
    render_text_html,
    render_video_correspondences,
)
from vlm_grounding.models.shared.hf.processing_concor import describe_video, load_frames  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
HEX_PALETTE = ["#%02x%02x%02x" % color for color in PALETTE]
CACHED_OUTPUTS = (
    "presence_logits",
    "text_mask_logits",
    "mask_logits",
    "action_presence_logits",
    "action_text_mask_logits",
    "action_temporal_mask_logits",
)
CACHED_BATCH_ENTRIES = (
    "input_ids",
    "visual_grid_thw",
    "text",
    "text_token_char_offsets",
    "original_size",
    "sampled_frame_indices",
    "clip_fps",
    "clip_duration",
)

DESCRIPTION = """
# ConCor: Vision-Language Grounding as Bidirectional Concept Correspondence

**Give an image or a video and its text.** ConCor recovers *all* correspondences between text spans and what they refer
to. The text spans are **not** given as queries: the model decides which parts of the text are grounded, groups
co-referring mentions, segments the matching object, and decides how many correspondences exist. For videos, ConCor-2
also grounds actions in time.

A caption, a referring expression and a category list are all just "the text".
"""

USAGE_NOTES = """
### How to read the output

* **Masks**: one mask per object correspondence, in the colour of its text mask. For a video, the mask is shown on
  evenly spaced input frames (the model reads the clip at 1 fps).
* **Grounded text**: the predicted text mask of each correspondence. A text mask can be several disjoint spans, which is
  how repeated and co-referring mentions are grouped. One span can also carry several underlines.
* **Actions** (videos): one timeline row per action; the filled cells are the input frames of its temporal mask.

The sliders start at the thresholds stored with the checkpoint and re-render from cached logits.
"""


def load_examples() -> List[list]:
    """`examples/examples.json`, with image paths resolved against the repository root."""
    manifest = REPO_ROOT / "examples" / "examples.json"
    if not manifest.exists():
        return []
    examples = []
    for entry in json.loads(manifest.read_text()):
        path = (manifest.parent / entry["image"]).resolve() if entry.get("image") else None
        if path is not None and path.exists():
            examples.append([str(path), entry["text"]])
    return examples


def build_demo(model, processor) -> gr.Blocks:
    config = model.config
    device = next(model.parameters()).device
    has_actions = config.has_action_tokens

    @torch.inference_mode()
    def run_model(example: dict) -> Dict:
        """One forward pass; the logits are cached so that thresholds re-render without the model."""
        batch = processor.collate([example])
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            output = model(**processor.model_inputs(batch, device))
        logits = {
            name: getattr(output, name).float().cpu() for name in CACHED_OUTPUTS if getattr(output, name) is not None
        }
        return {"logits": logits, "batch": {key: batch[key] for key in CACHED_BATCH_ENTRIES if key in batch}}

    def decode(cache: Dict, score, mask, text, nms, action_score, action_temporal, action_text) -> Dict:
        result = processor.decode(
            ConCorOutput(**cache["logits"]),
            cache["batch"],
            score_threshold=score,
            mask_threshold=mask,
            text_threshold=text,
            nms_iou_threshold=nms,
            action_score_threshold=action_score,
            action_temporal_threshold=action_temporal,
            action_text_threshold=action_text,
        )[0]
        result["objects"].sort(key=lambda item: -item["score"])
        return result

    def details_html(result: Dict) -> str:
        rows = []
        items = [("object", item) for item in result["objects"]] + [("action", item) for item in result["actions"]]
        if not items:
            return "<div style='padding:10px;'>No correspondence reached the score threshold. Try lowering it.</div>"
        for index, (kind, item) in enumerate(items):
            color = HEX_PALETTE[index % len(HEX_PALETTE)]
            phrases = " / ".join(f"&ldquo;{phrase}&rdquo;" for phrase in item["text_phrases"]) or "-"
            if kind == "action":
                where = ", ".join(f"{start:.1f}-{end:.1f} s" for start, end in item["segments"]) or "-"
            else:
                where = f"{100.0 * item['mask'].mean():.2f}% of the pixels"
            rows.append(
                f"<tr><td style='padding:4px 10px;'><span style='display:inline-block;width:11px;height:11px;"
                f"border-radius:2px;background:{color};'></span></td><td style='padding:4px 10px;'>{kind}</td>"
                f"<td style='padding:4px 10px;'>{item['score']:.3f}</td><td style='padding:4px 10px;'>{phrases}</td>"
                f"<td style='padding:4px 10px;'>{where}</td></tr>"
            )
        header = "".join(
            f"<th style='padding:4px 10px;text-align:left;'>{name}</th>"
            for name in ("", "kind", "score", "text mask", "mask")
        )
        return (
            "<div style='overflow-x:auto;'><table style='border-collapse:collapse;font-size:14px;'><tr>"
            + header
            + "</tr>"
            + "".join(rows)
            + "</table></div>"
        )

    def render(cache, *thresholds):
        if not cache:
            return gr.update(value=None), gr.update(value=None), "", ""
        result = decode(cache, *thresholds)
        text = cache["batch"]["text"][0]
        grounded = result["objects"] + result["actions"]
        html = render_text_html(text, grounded)
        if "frames" in cache:
            figure = render_video_correspondences(cache["frames"], text, result["objects"], result["actions"])
            return gr.update(value=None), gr.update(value=figure), html, details_html(result)
        labels = [label_for(index, item) for index, item in enumerate(result["objects"])]
        annotations = [
            (item["mask"], labels[index]) for index, item in enumerate(result["objects"]) if item["mask"].any()
        ]
        annotated = gr.update(
            value=(np.array(cache["image"], dtype=np.uint8), annotations),
            color_map={label: HEX_PALETTE[index % len(HEX_PALETTE)] for index, label in enumerate(labels)},
        )
        return annotated, gr.update(value=None), html, details_html(result)

    def ground(image: Optional[Image.Image], video: Optional[str], text: str, *thresholds):
        text = (text or "").strip()
        if not text:
            raise gr.Error("Enter the text to ground: a caption, a referring expression or a category list.")
        if (image is None) == (video is None):
            raise gr.Error("Give either an image or a video.")
        if video is not None:
            example = processor.preprocess_video(video, text)
            cache = run_model(example)
            frame_indices = [int(position) for position in cache["batch"]["sampled_frame_indices"][0]]
            description = describe_video(video, None, default_fps=config.video_fps)
            cache["frames"] = [Image.fromarray(frame) for frame in load_frames(description, frame_indices)]
        else:
            image = image.convert("RGB")
            cache = run_model(processor.preprocess_image(image, text))
            cache["image"] = image
        return (cache,) + render(cache, *thresholds)

    with gr.Blocks(title="ConCor: Bidirectional Concept Correspondence") as demo:
        gr.Markdown(DESCRIPTION)
        cache_state = gr.State(value=None)
        with gr.Row():
            with gr.Column(scale=4):
                image_input = gr.Image(label="Image", type="pil", height=300)
                video_input = gr.Video(label="Video", height=300, visible=has_actions)
                text_input = gr.TextArea(
                    label="Text to ground",
                    placeholder="A caption, a referring expression, or a category list (`bear . grass . tree`).",
                    lines=4,
                )
                run_button = gr.Button("Find correspondences", variant="primary")
                with gr.Accordion("Thresholds", open=False):
                    sliders = [
                        gr.Slider(0.0, 1.0, value=config.presence_threshold, step=0.005, label="Object score"),
                        gr.Slider(0.0, 1.0, value=config.mask_threshold, step=0.01, label="Mask"),
                        gr.Slider(0.0, 1.0, value=config.text_threshold, step=0.01, label="Text mask"),
                        gr.Slider(0.0, 1.0, value=config.nms_iou_threshold, step=0.01, label="NMS IoU"),
                        gr.Slider(
                            0.0,
                            1.0,
                            value=config.action_presence_threshold,
                            step=0.005,
                            label="Action score",
                            visible=has_actions,
                        ),
                        gr.Slider(
                            0.0,
                            1.0,
                            value=config.action_temporal_threshold,
                            step=0.01,
                            label="Action temporal mask",
                            visible=has_actions,
                        ),
                        gr.Slider(
                            0.0,
                            1.0,
                            value=config.action_text_threshold,
                            step=0.01,
                            label="Action text mask",
                            visible=has_actions,
                        ),
                    ]
            with gr.Column(scale=6):
                annotated_output = gr.AnnotatedImage(label="Image masks (one per correspondence)", height=430)
                video_output = gr.Image(label="Video frames, grounded text and action timeline", visible=has_actions)
                text_output = gr.HTML(label="Grounded text")
                details_output = gr.HTML(label="Correspondences")

        examples = load_examples()
        if examples:
            gr.Examples(examples=examples, inputs=[image_input, text_input], cache_examples=False)
        gr.Markdown(USAGE_NOTES)

        outputs = [annotated_output, video_output, text_output, details_output]
        inputs = [image_input, video_input, text_input] + sliders
        run_button.click(fn=ground, inputs=inputs, outputs=[cache_state] + outputs)
        text_input.submit(fn=ground, inputs=inputs, outputs=[cache_state] + outputs)
        for slider in sliders:
            slider.release(fn=render, inputs=[cache_state] + sliders, outputs=outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", default="UWGZQ/ConCor-2-0.8B", help="Hub id or checkpoint folder")
    parser.add_argument("--device", default=None)
    parser.add_argument("--attn_implementation", default=None, help="e.g. flash_attention_2 or sdpa")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print(f"Loading {args.checkpoint} ...", flush=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    load_kwargs = {} if args.attn_implementation is None else {"attn_implementation": args.attn_implementation}
    model = ConCorModel.from_pretrained(args.checkpoint, **load_kwargs).to(device).eval()
    processor = ConCorProcessor.from_pretrained(args.checkpoint, config=model.config)
    build_demo(model, processor).queue().launch(server_port=args.port, share=args.share, show_error=True)


if __name__ == "__main__":
    main()
