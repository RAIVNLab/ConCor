# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training augmentations of the category-list video datasets: flip, crop and collage.

An augmentation wraps a `VideoCategoryDataset`. It reads no frame and decodes no mask: it
returns a sample whose `video` describes how to compose the augmented clip from the source
clips, and the video preprocessor composes only the frames and masks that it samples
(`vlm_grounding.data.concor.frames.load_composite_frames`, `compose_masklet_frames`).

The `video` of an augmented sample is

    {"frames_dir": "<flip>" | "<crop>" | "<collage>",   placeholder, the clip has no files
     "frame_names": ["00000", "00001", ...],            placeholder names of the output frames
     "num_frames", "fps", "height", "width",            the output clip
     "composite": {"kind": "flip" | "crop" | "collage",
                   "height": H, "width": W,             canvas size of the output clip
                   "sources": [source, ...],
                   "min_kept_area": None | (fraction, pixels)}}

and a source places one clip on the canvas:

    {"video": {...},               `video` of the source clip
     "frame_index": [int, ...],    frame of the source clip shown by every output frame
     "box": (x, y, w, h),          crop of the source frame, in annotation pixels
     "hflip": bool,                mirror the crop left-right
     "size": (w, h),               size the crop is resized to
     "window": (x, y, w, h),       part of the resized crop that is kept
     "offset": (x, y)}             where the window is pasted on the canvas

Every instance of an augmented sample has a `source` entry, the index of its source clip;
its `segmentations` are those of the source clip, untouched.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from vlm_grounding.data.concor.datasets.base import GroundingDataset
from vlm_grounding.data.concor.datasets.category_text import join_categories, mirror_left_right
from vlm_grounding.data.concor.datasets.image_augmentation import (
    CROP_AREA_RANGE,
    CROP_ASPECT_RANGE,
    MIN_KEPT_AREA_FRACTION,
    MIN_KEPT_AREA_PIXELS,
)
from vlm_grounding.data.concor.datasets.video_category import TEXT_MODES, VideoCategoryDataset

# Smallest side of a crop box, of a collage cell and of a clip that is cropped.
MIN_SIDE = 32

# A collage canvas above this size is scaled down before any frame is composed. The video
# preprocessor resizes every frame to a much smaller size, so the cap bounds the memory of
# a sample and not the resolution of the model input.
MAX_COLLAGE_PIXELS = 1920 * 1080

# ── composite description ─────────────────────────────────────────────────────


def identity_source(video: dict, **geometry) -> dict:
    """A source that shows a clip unchanged on a canvas of its own size; `geometry` overrides entries."""
    num_frames, width, height = int(video["num_frames"]), int(video["width"]), int(video["height"])
    source = {
        "video": video,
        "frame_index": list(range(num_frames)),
        "box": (0, 0, width, height),
        "hflip": False,
        "size": (width, height),
        "window": (0, 0, width, height),
        "offset": (0, 0),
    }
    source.update(geometry)
    return source


def composite_video(
    kind: str,
    sources: List[dict],
    height: int,
    width: int,
    num_frames: int,
    fps: float,
    min_kept_area: Optional[Tuple[float, int]] = None,
) -> dict:
    """The `video` entry of an augmented sample (see the module docstring)."""
    return {
        "frames_dir": f"<{kind}>",
        "frame_names": [f"{index:05d}" for index in range(num_frames)],
        "num_frames": int(num_frames),
        "fps": float(fps),
        "height": int(height),
        "width": int(width),
        "composite": {
            "kind": kind,
            "height": int(height),
            "width": int(width),
            "sources": sources,
            "min_kept_area": min_kept_area,
        },
    }


def collage_layout(layout: str, sizes: Sequence[Tuple[int, int]], scale: float) -> Tuple[int, int, List[dict]]:
    """Canvas size and placement of the clips of a collage.

    Args:
        layout: `"grid"` (2 x 2 cells of the median clip size; every clip is resized to
            cover its cell and centre-cropped), `"hconcat"` (clips resized to the median
            height, side by side) or `"vconcat"` (clips resized to the median width, stacked).
        sizes: `(width, height)` of every clip.
        scale: factor applied to the median size.

    Returns:
        `(canvas_height, canvas_width, placements)` with one
        `{"size", "window", "offset"}` per clip (see the module docstring).
    """
    widths = [width for width, _ in sizes]
    heights = [height for _, height in sizes]
    placements = []
    if layout == "grid":
        cell_height = max(int(np.median(heights) * scale), MIN_SIDE)
        cell_width = max(int(np.median(widths) * scale), MIN_SIDE)
        offsets = [(0, 0), (cell_width, 0), (0, cell_height), (cell_width, cell_height)]
        for (width, height), offset in zip(sizes, offsets):
            factor = max(cell_height / height, cell_width / width)
            new_height = max(int(round(height * factor)), cell_height)
            new_width = max(int(round(width * factor)), cell_width)
            window = ((new_width - cell_width) // 2, (new_height - cell_height) // 2, cell_width, cell_height)
            placements.append({"size": (new_width, new_height), "window": window, "offset": offset})
        return 2 * cell_height, 2 * cell_width, placements
    if layout == "hconcat":
        target_height = max(int(np.median(heights) * scale), MIN_SIDE)
        x = 0
        for width, height in sizes:
            new_width = max(int(round(width * target_height / height)), 1)
            placements.append(
                {"size": (new_width, target_height), "window": (0, 0, new_width, target_height), "offset": (x, 0)}
            )
            x += new_width
        return target_height, x, placements
    target_width = max(int(np.median(widths) * scale), MIN_SIDE)
    y = 0
    for width, height in sizes:
        new_height = max(int(round(height * target_width / width)), 1)
        placements.append(
            {"size": (target_width, new_height), "window": (0, 0, target_width, new_height), "offset": (0, y)}
        )
        y += new_height
    return y, target_width, placements


# ── datasets ──────────────────────────────────────────────────────────────────


class VideoAugmentationDataset(GroundingDataset):
    """Base class of the augmentations: a view of a `VideoCategoryDataset` whose samples are transformed.

    The rows are those of the wrapped dataset (`base`): `data` reads and replaces its table.

    Args:
        base: dataset of the unaugmented clips (training split).
        name: dataset name; defaults to `<base name>/<augmentation>`.
    """

    augmentation: str = ""

    def __init__(self, base: VideoCategoryDataset, name: Optional[str] = None):
        if base.split != "train":
            raise ValueError(f"{type(self).__name__} is a training augmentation; got split {base.split!r}.")
        # The attributes are set directly: `GroundingDataset.__init__` would assign `data`,
        # which belongs to the wrapped dataset.
        self.base = base
        self.name = name or f"{base.name}/{self.augmentation}"
        self.split = base.split
        self.text_mode = base.text_mode
        self.vocabulary = list(base.vocabulary)
        self.has_objects = base.has_objects
        self.has_actions = base.has_actions
        self.allow_zero_instances = base.allow_zero_instances

    @property
    def data(self):
        """The rows of the wrapped dataset."""
        return self.base.data

    @data.setter
    def data(self, rows) -> None:
        self.base.data = rows


class VideoFlipDataset(VideoAugmentationDataset):
    """Every sample is the sample of the wrapped dataset mirrored left-right.

    The frames and the masks of every frame are mirrored. "left" and "right" are swapped in
    the text and in the category names, so that a name such as "left shoe" stays true of
    what is shown.
    """

    augmentation = "flip"

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The mirrored sample of row `index`; `rng` is used by the wrapped dataset only."""
        sample = self.base.get(index, rng)
        video = sample["video"]
        text, shift = mirror_left_right(sample["text"])
        return {
            "video": composite_video(
                "flip",
                [identity_source(video, hflip=True)],
                video["height"],
                video["width"],
                video["num_frames"],
                video["fps"],
            ),
            "text": text,
            "instances": [
                dict(instance, category_name=mirror_left_right(instance["category_name"])[0], source=0)
                for instance in sample["instances"]
            ],
            "text_spans": [[(shift(start), shift(end)) for start, end in spans] for spans in sample["text_spans"]],
            "actions": sample["actions"],
            "metadata": dict(sample["metadata"], augmentation="flip"),
        }


class VideoCropDataset(VideoAugmentationDataset):
    """Every sample is the sample of the wrapped dataset cropped to one random box.

    The box is the same for all frames and is drawn as for a cropped image: it covers 40 %
    to 80 % of the frame area with an aspect ratio between 0.75 and 1.33, and is at least 32
    pixels wide and high. The text and the instances are those of the wrapped sample. The
    video preprocessor drops an instance of which less than 5 % of its area, or fewer than
    100 pixels, lie inside the box on the sampled frames. A clip narrower or lower than 32
    pixels is returned as it is.
    """

    augmentation = "crop"

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The cropped sample of row `index`; `rng` draws the box after the wrapped dataset used it."""
        sample = self.base.get(index, rng)
        video = sample["video"]
        width, height = int(video["width"]), int(video["height"])
        if width < MIN_SIDE or height < MIN_SIDE:
            return sample

        area_fraction = rng.uniform(CROP_AREA_RANGE[0], CROP_AREA_RANGE[1])
        aspect = rng.uniform(CROP_ASPECT_RANGE[0], CROP_ASPECT_RANGE[1])
        crop_area = height * width * area_fraction
        crop_width = int(round(np.sqrt(crop_area * aspect)))
        crop_height = int(round(np.sqrt(crop_area / aspect)))
        crop_width = min(max(crop_width, MIN_SIDE), width)
        crop_height = min(max(crop_height, MIN_SIDE), height)
        x = int(rng.randint(0, width - crop_width + 1))
        y = int(rng.randint(0, height - crop_height + 1))

        source = identity_source(
            video,
            box=(x, y, crop_width, crop_height),
            size=(crop_width, crop_height),
            window=(0, 0, crop_width, crop_height),
        )
        return {
            "video": composite_video(
                "crop",
                [source],
                crop_height,
                crop_width,
                video["num_frames"],
                video["fps"],
                min_kept_area=(MIN_KEPT_AREA_FRACTION, MIN_KEPT_AREA_PIXELS),
            ),
            "text": sample["text"],
            "instances": [dict(instance, source=0) for instance in sample["instances"]],
            "text_spans": sample["text_spans"],
            "actions": sample["actions"],
            "metadata": dict(sample["metadata"], augmentation="crop", crop_box=(x, y, crop_width, crop_height)),
        }


class VideoCollageDataset(VideoAugmentationDataset):
    """Every sample shows several clips side by side.

    With probability 0.6 the collage is a 2 x 2 grid of four clips, with probability 0.2
    each a horizontal or a vertical strip of two or three clips. The first clip is the row
    of the sample and the others are drawn at random. The shortest clip (in seconds) sets
    the length of the collage: output frame `j` is the time `j / fps` of that clip, and
    every clip shows its frame nearest to that time; longer clips are cut at the end.

    The wrapped dataset provides all masklets of a clip, so it has to be in text mode
    `"present"`. The text of the collage is chosen over the categories of all its clips.

    Args:
        base: dataset of the single clips, in text mode `"present"`.
        text_mode: text of the collage: `"present"`, `"vocabulary"` or `"pos_neg"`.
        name: dataset name; defaults to `<base name>/collage`.
    """

    augmentation = "collage"

    def __init__(self, base: VideoCategoryDataset, text_mode: str, name: Optional[str] = None):
        if text_mode not in TEXT_MODES:
            raise ValueError(f"Unknown text mode {text_mode!r}; expected one of {TEXT_MODES}.")
        if base.text_mode != "present":
            raise ValueError(f"A collage wraps a dataset in text mode 'present', got {base.text_mode!r}.")
        super().__init__(base, name)
        self.text_mode = text_mode

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The collage whose first clip is row `index`.

        `rng` draws the layout, the number of clips and the other clips, is used by the
        wrapped dataset for every clip, and then chooses the text.
        """
        draw = rng.random()
        if draw < 0.6:
            layout, num_clips = "grid", 4
        elif draw < 0.8:
            layout, num_clips = "hconcat", int(rng.randint(2, 4))
        else:
            layout, num_clips = "vconcat", int(rng.randint(2, 4))
        num_rows = len(self.data)
        indices = [index] + [int(rng.randint(0, num_rows)) for _ in range(num_clips - 1)]
        samples = [self.base.get(clip_index, rng) for clip_index in indices]
        videos = [sample["video"] for sample in samples]

        # Timeline: the shortest clip sets the length; every clip shows its frame nearest to each output time.
        durations = [int(video["num_frames"]) / float(video["fps"]) for video in videos]
        reference = videos[int(np.argmin(durations))]
        num_frames, fps = int(reference["num_frames"]), float(reference["fps"])
        frame_indices = [
            [
                min(int(video["num_frames"]) - 1, int(math.floor(position * float(video["fps"]) / fps + 0.5)))
                for position in range(num_frames)
            ]
            for video in videos
        ]

        # Geometry: the canvas is capped at MAX_COLLAGE_PIXELS.
        sizes = [(int(video["width"]), int(video["height"])) for video in videos]
        canvas_height, canvas_width, placements = collage_layout(layout, sizes, 1.0)
        if canvas_height * canvas_width > MAX_COLLAGE_PIXELS:
            canvas_height, canvas_width, placements = collage_layout(
                layout, sizes, math.sqrt(MAX_COLLAGE_PIXELS / (canvas_height * canvas_width))
            )
        sources = [
            identity_source(video, frame_index=frame_index, **placement)
            for video, frame_index, placement in zip(videos, frame_indices, placements)
        ]

        # Text over the categories of all clips; every instance keeps its source clip.
        present = sorted({instance["category_name"] for sample in samples for instance in sample["instances"]})
        rows = [self.data[clip_index] for clip_index in indices] if self.text_mode == "pos_neg" else []
        categories, grounded = self.base.select_categories(self.text_mode, present, rows, rng)
        text, spans = join_categories(categories)
        instances: List[dict] = []
        text_spans: List[List[Tuple[int, int]]] = []
        for source_index, sample in enumerate(samples):
            for instance in sample["instances"]:
                if instance["category_name"] in grounded:
                    instances.append(dict(instance, source=source_index))
                    text_spans.append([spans[instance["category_name"]]])

        metadata: Dict[str, object] = {
            "video_id": [sample["metadata"]["video_id"] for sample in samples],
            "video_key": [sample["metadata"]["video_key"] for sample in samples],
            "augmentation": "collage",
            "layout": layout,
        }
        return {
            "video": composite_video("collage", sources, canvas_height, canvas_width, num_frames, fps),
            "text": text,
            "instances": instances,
            "text_spans": text_spans,
            "actions": None,
            "metadata": metadata,
        }


__all__ = [
    "MAX_COLLAGE_PIXELS",
    "VideoAugmentationDataset",
    "VideoCollageDataset",
    "VideoCropDataset",
    "VideoFlipDataset",
    "collage_layout",
    "composite_video",
    "identity_source",
]
