#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Print and render a sample of the released data.

Every dataset is a table of annotations; the media comes from the source datasets
(docs/DATA.md). This script builds a dataset as the training and evaluation code does, prints
one sample, and renders its ground-truth correspondences: the same colour on a text span and
on its mask.

    python tools/visualize_data.py --dataset coconut_pancap --split validation --index 0 --output sample.png
    python tools/visualize_data.py --dataset coco/vocabulary/collage --index 3 --output collage.png
    python tools/visualize_data.py --dataset vicas --split validation --index 0 --output clip.png
    python tools/visualize_data.py --list
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from concor.data.datasets import build_dataset, dataset_names  # noqa: E402
from concor.data.frames import load_frames  # noqa: E402
from concor.data.masks import decode_instance_masks, decode_masklet_frames  # noqa: E402
from concor.data.paths import load_data_paths  # noqa: E402
from concor.visualization import render_correspondences, render_video_correspondences  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default=None, help="dataset name, e.g. coconut_pancap or coco/vocabulary")
    parser.add_argument("--split", default="train", choices=["train", "validation"])
    parser.add_argument("--index", type=int, default=0, help="row of the dataset")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random choices of the sample")
    parser.add_argument("--paths", default="configs/data/paths.yaml", help="data-paths file")
    parser.add_argument("--output", type=Path, default=None, help="render the sample to this image file")
    parser.add_argument("--max_frames", type=int, default=8, help="frames drawn for a video sample")
    parser.add_argument("--list", action="store_true", help="list the dataset names of both splits and exit")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.list or args.dataset is None:
        for split in ("train", "validation"):
            print(f"{split}:\n  " + "\n  ".join(dataset_names(split)))
        print("\nCategory-list datasets also take an augmentation: <source>/<text mode>/collage | crop | flip.")
        return

    dataset = build_dataset(args.dataset, args.split, load_data_paths(args.paths))
    sample = dataset.get(args.index, np.random.RandomState(args.seed))
    text = sample["text"]
    print(f"{dataset.name} [{args.split}]: {len(dataset)} rows; row {args.index}")
    print(f"text: {text}")
    for position, spans in enumerate(sample["text_spans"]):
        phrases = " / ".join(text[start:end] for start, end in spans)
        print(f"  object {position:3d}  spans={list(map(list, spans))}  |  {phrases}")
    for position, action in enumerate(sample.get("actions") or []):
        phrases = " / ".join(text[start:end] for start, end in action["text_spans"])
        print(f"  action {position:3d}  frame spans={list(map(list, action['frame_spans']))}  |  {phrases}")
    if args.output is None:
        return

    video = sample.get("video")
    if video is None:
        image = sample["image"]
        image = image.convert("RGB") if isinstance(image, Image.Image) else Image.open(image).convert("RGB")
        masks = decode_instance_masks(sample["instances"], image.height, image.width)
        objects = [
            {
                "score": 1.0,
                "text_spans": spans,
                "text_phrases": [text[start:end] for start, end in spans],
                "mask": masks[index],
            }
            for index, spans in enumerate(sample["text_spans"])
        ]
        figure = render_correspondences(image, text, objects)
    else:
        num_frames = int(video["num_frames"])
        positions = np.unique(np.linspace(0, num_frames - 1, min(args.max_frames, num_frames)).round().astype(int))
        frames = [Image.fromarray(frame) for frame in load_frames(video, positions)]
        if video.get("composite") is not None:
            raise SystemExit("Rendering augmented video samples is not supported; use the unaugmented dataset.")
        masks = decode_masklet_frames(sample["instances"], positions, int(video["height"]), int(video["width"]))
        objects = [
            {
                "score": 1.0,
                "text_spans": spans,
                "text_phrases": [text[start:end] for start, end in spans],
                "mask": masks[index].astype(bool),
            }
            for index, spans in enumerate(sample["text_spans"])
        ]
        actions = []
        for action in sample.get("actions") or []:
            shown = np.zeros(len(positions), dtype=bool)
            for first, last in action["frame_spans"]:
                shown |= (positions >= first) & (positions <= last)
            actions.append(
                {
                    "score": 1.0,
                    "text_spans": action["text_spans"],
                    "frames": shown,
                    "text_phrases": [text[start:end] for start, end in action["text_spans"]],
                }
            )
        figure = render_video_correspondences(frames, text, objects, actions, max_frames=len(frames))
    figure.save(args.output)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
