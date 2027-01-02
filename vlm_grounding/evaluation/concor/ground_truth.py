# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Ground-truth correspondences of a sample, in the form the evaluators take.

Every annotated instance of a sample is one ground-truth correspondence: its mask (its
masks on the evaluated frames of a video) and its text spans. Instances are never merged,
so several instances named by one phrase ("two dogs") are several ground truths that share
the span of that phrase, and an instance named by several phrases has several spans.

Object ground truth of an image::

    {"text": str,                         # the input text
     "size": (height, width),             # original image size
     "objects": [{"mask": mask, "text_spans": [[start, end), ...]}, ...]}

Object ground truth of a video::

    {"text": str,
     "size": (height, width),             # original frame size
     "frame_indices": [int, ...],         # evaluated frames: positions in the video's frame list
     "objects": [{"masks": [mask or None, one per evaluated frame], "text_spans": [...]}, ...]}

Action ground truth of a video::

    {"text": str,
     "frame_indices": [int, ...],
     "actions": [{"frames": bool array (T,), "text_spans": [...]}, ...]}

A `mask` is a boolean `(height, width)` array, a COCO RLE dict or COCO polygons; masks are
decoded when a sample is scored. Text spans index characters of `text`, end exclusive. A
video is evaluated on the frames given to the model, whatever their number: `frames[t]`
tells whether the action takes place in evaluated frame `t`, i.e. whether that frame lies
inside one of the action's annotated frame spans.

The evaluators apply the rules that depend on the evaluated frames: an object without any
pixel on them and an action without any evaluated frame are not ground truths of the sample.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from vlm_grounding.models.shared.hf.processing_concor import resize_masks_nearest

CATEGORY_SEPARATOR = " . "


def decode_mask(segmentation, size: Tuple[int, int], resize: bool = False) -> np.ndarray:
    """Boolean `(height, width)` mask of one segmentation.

    Args:
        segmentation: a boolean (or 0/1 uint8) `(h, w)` array, a COCO RLE dict (compressed
            or uncompressed), COCO polygons (one polygon or a list of polygons) or None
            (empty mask).
        size: `(height, width)` of the result.
        resize: resize a mask stored at another size with nearest-neighbour sampling
            instead of raising an error.
    """
    height, width = (int(length) for length in size)
    if segmentation is None or (isinstance(segmentation, (list, tuple)) and len(segmentation) == 0):
        return np.zeros((height, width), dtype=bool)
    if isinstance(segmentation, np.ndarray) and segmentation.ndim == 2 and segmentation.dtype in (bool, np.uint8):
        mask = segmentation.astype(bool)
    elif isinstance(segmentation, Mapping):
        mask = _decode_rle(segmentation)
    else:
        mask = _decode_polygons(segmentation, height, width)
    if mask.shape != (height, width):
        if not resize:
            raise ValueError(f"Mask of size {mask.shape} for an image of size {(height, width)}")
        mask = resize_masks_nearest(mask, (height, width))
    return mask


def _decode_rle(rle: Mapping) -> np.ndarray:
    from pycocotools import mask as mask_utils

    counts = rle["counts"]
    size = [int(rle["size"][0]), int(rle["size"][1])]
    if isinstance(counts, list):
        encoded = mask_utils.frPyObjects([{"size": size, "counts": counts}], size[0], size[1])[0]
    else:
        encoded = {"size": size, "counts": counts.encode("ascii") if isinstance(counts, str) else counts}
    # An RLE without any foreground pixel is not decoded: its buffer may be left unset.
    if mask_utils.area(encoded) == 0:
        return np.zeros(size, dtype=bool)
    return mask_utils.decode(encoded).astype(bool)


def _decode_polygons(polygons: Sequence, height: int, width: int) -> np.ndarray:
    from pycocotools import mask as mask_utils

    flat = [[float(value) for value in polygon] for polygon in _flatten_polygons(polygons)]
    if not flat:
        return np.zeros((height, width), dtype=bool)
    return mask_utils.decode(mask_utils.merge(mask_utils.frPyObjects(flat, height, width))).astype(bool)


def _flatten_polygons(polygons: Sequence) -> List[Sequence]:
    """Polygons `[x1, y1, x2, y2, ...]` of a possibly nested list of polygons."""
    polygons = polygons.tolist() if isinstance(polygons, np.ndarray) else polygons
    if len(polygons) == 0:
        return []
    if isinstance(polygons[0], (int, float, np.integer, np.floating)):
        return [polygons]
    return [polygon for item in polygons for polygon in _flatten_polygons(item)]


def _text_spans(spans: Sequence[Sequence[int]]) -> List[List[int]]:
    return [[int(start), int(end)] for start, end in spans]


def _instance_text_spans(sample: Mapping) -> List[List[List[int]]]:
    """Text spans of every instance of a sample; an instance without an entry has none."""
    text_spans = sample.get("text_spans") or []
    return [
        _text_spans(text_spans[index]) if index < len(text_spans) else [] for index in range(len(sample["instances"]))
    ]


def image_ground_truth(sample: Mapping, image_size: Tuple[int, int]) -> Dict:
    """Object ground truth of an image sample: one correspondence per instance.

    Args:
        sample: dataset sample with `text`, `instances` (each with a `segmentation`) and
            `text_spans` (the spans of every instance).
        image_size: `(height, width)` of the original image.
    """
    return {
        "text": sample["text"],
        "size": (int(image_size[0]), int(image_size[1])),
        "objects": [
            {"mask": instance.get("segmentation"), "text_spans": spans}
            for instance, spans in zip(sample["instances"], _instance_text_spans(sample))
        ],
    }


def video_ground_truth(sample: Mapping, frame_indices: Sequence[int]) -> Dict:
    """Object ground truth of a video sample on the evaluated frames.

    Args:
        sample: dataset sample with `text`, `video` (`height`, `width`), `instances` (each
            with `segmentations`: one mask or None per frame of the video's frame list) and
            `text_spans`.
        frame_indices: positions, in the video's frame list, of the frames given to the model.
    """
    frame_indices = [int(index) for index in frame_indices]
    objects = []
    for instance, spans in zip(sample["instances"], _instance_text_spans(sample)):
        segmentations = instance.get("segmentations") or []
        masks = [segmentations[index] if index < len(segmentations) else None for index in frame_indices]
        objects.append({"masks": masks, "text_spans": spans})
    video = sample["video"]
    return {
        "text": sample["text"],
        "size": (int(video["height"]), int(video["width"])),
        "frame_indices": frame_indices,
        "objects": objects,
    }


def action_ground_truth(sample: Mapping, frame_indices: Sequence[int]) -> Optional[Dict]:
    """Action ground truth of a video sample on the evaluated frames.

    An evaluated frame belongs to an action when it lies inside one of the action's frame
    spans (`[first, last]`, inclusive positions in the video's frame list).

    Returns:
        The ground-truth record, or None when the sample carries no action annotation
        (`sample["actions"] is None`).
    """
    if sample.get("actions") is None:
        return None
    frame_indices = [int(index) for index in frame_indices]
    positions = np.asarray(frame_indices, dtype=np.int64)
    actions = []
    for action in sample["actions"]:
        frames = np.zeros(len(positions), dtype=bool)
        for first, last in action.get("frame_spans") or []:
            frames |= (positions >= int(first)) & (positions <= int(last))
        actions.append({"frames": frames, "text_spans": _text_spans(action.get("text_spans") or [])})
    return {"text": sample["text"], "frame_indices": frame_indices, "actions": actions}


def category_list_text(categories: Sequence[str]) -> Tuple[str, Dict[str, Tuple[int, int]]]:
    """Input text of a category-list benchmark and the character span of every category.

    The text lists the whole vocabulary in sorted order, separated by `" . "`
    (`"airplane . apple . backpack"`), so it is the same for every sample of the benchmark.
    """
    ordered = sorted(set(categories))
    spans: Dict[str, Tuple[int, int]] = {}
    position = 0
    for category in ordered:
        spans[category] = (position, position + len(category))
        position += len(category) + len(CATEGORY_SEPARATOR)
    return CATEGORY_SEPARATOR.join(ordered), spans


def category_list_text_spans(
    instance_categories: Sequence[str], vocabulary: Sequence[str]
) -> Tuple[str, List[List[Tuple[int, int]]]]:
    """Text and per-instance text spans of a sample of a category-list benchmark.

    Every instance is one ground-truth correspondence whose text span is the name of its
    category in the text of `category_list_text(vocabulary)`.

    Returns:
        `(text, text_spans)`: the `text` and `text_spans` entries of the sample.
    """
    text, spans = category_list_text(vocabulary)
    return text, [[spans[category]] for category in instance_categories]


__all__ = [
    "CATEGORY_SEPARATOR",
    "action_ground_truth",
    "category_list_text",
    "category_list_text_spans",
    "decode_mask",
    "image_ground_truth",
    "video_ground_truth",
]
