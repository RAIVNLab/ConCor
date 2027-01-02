# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Ground-truth instance masks: decoding, resizing and cell occupancy.

Annotations store a mask as a COCO run-length encoding (or polygons) at the annotation
resolution; a video instance has a *masklet*, one mask (or none) per frame of the clip.
The model is supervised at the *processed* resolution, the size the image or video
processor resizes the pixels to, so every mask is resized to that size with
nearest-neighbour sampling.

Nearest resizing follows PIL: `nearest_resize_index` reads, for one axis, the source pixel
PIL takes for each output pixel, and the masks are gathered with these indices. The result
equals `PIL.Image.resize(..., NEAREST)` on every mask, without one PIL round trip per mask.

Cell occupancy is the fraction of a square cell that a mask covers. The bridge assignment
uses it on the grid of visual tokens (`vlm_grounding.data.concor.assignment`).
"""

from __future__ import annotations

import functools
from typing import List, Optional, Sequence

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

# ── decoding ──────────────────────────────────────────────────────────────────


def _is_coordinate_list(value) -> bool:
    """Whether `value` is a non-empty flat polygon `[x1, y1, x2, y2, ...]`."""
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and isinstance(value[0], (int, float, np.integer, np.floating))
    )


def _collect_polygons(segmentation: Sequence) -> List[List[float]]:
    """Flat polygons of a COCO polygon annotation.

    Accepts one polygon `[x1, y1, ...]`, a list of polygons, or a list of polygon lists.
    """
    if _is_coordinate_list(segmentation):
        return [list(map(float, segmentation))]
    polygons = []
    for item in segmentation:
        item = item.tolist() if isinstance(item, np.ndarray) else item
        if _is_coordinate_list(item):
            polygons.append(list(map(float, item)))
            continue
        for polygon in item:
            polygon = polygon.tolist() if isinstance(polygon, np.ndarray) else polygon
            if _is_coordinate_list(polygon):
                polygons.append(list(map(float, polygon)))
    return polygons


def decode_segmentation(segmentation, height: int, width: int) -> np.ndarray:
    """Decode a COCO segmentation into one boolean mask.

    Args:
        segmentation: a compressed RLE `{"size": [h, w], "counts": str | bytes}`, an
            uncompressed RLE (`counts` is a list), polygons (all parts are merged), or
            `None` / an empty list for an empty mask.
        height, width: size of the annotated image. An RLE is decoded at its own `size`.

    Returns:
        `(height, width)` bool array.
    """
    if segmentation is None:
        return np.zeros((height, width), dtype=bool)

    if isinstance(segmentation, dict):
        if isinstance(segmentation.get("counts"), list):
            rle_height, rle_width = height, width
            size = segmentation.get("size")
            if isinstance(size, (list, tuple)) and len(size) == 2:
                rle_height, rle_width = int(size[0]), int(size[1])
            segmentation = mask_utils.frPyObjects([segmentation], rle_height, rle_width)[0]
        return mask_utils.decode(segmentation).astype(bool)

    if isinstance(segmentation, np.ndarray):
        segmentation = segmentation.tolist()
    if isinstance(segmentation, (list, tuple)):
        polygons = _collect_polygons(segmentation)
        if polygons:
            merged = mask_utils.merge(mask_utils.frPyObjects(polygons, height, width))
            return mask_utils.decode(merged).astype(bool)
    return np.zeros((height, width), dtype=bool)


def decode_instance_masks(instances: Optional[Sequence[dict]], height: int, width: int) -> Optional[np.ndarray]:
    """Masks of all instances of an image at the annotation resolution.

    Args:
        instances: dicts with a `segmentation` entry (see `decode_segmentation`).

    Returns:
        `(num_instances, height, width)` bool array, or `None` without instances.
    """
    if instances is None or len(instances) == 0:
        return None
    return np.stack(
        [decode_segmentation(instance.get("segmentation"), height, width) for instance in instances], axis=0
    )


def decode_masklet_frames(
    instances: Sequence[dict], frame_positions: Sequence[int], height: int, width: int
) -> np.ndarray:
    """Decode the masklets of a clip on selected frames.

    Args:
        instances: dicts whose `segmentations` list holds one RLE (or `None` when the
            instance is absent) per frame of the clip.
        frame_positions: positions in the frame list to decode.
        height, width: annotation size of the clip.

    Returns:
        `(num_instances, len(frame_positions), height, width)` bool array.
    """
    masks = np.zeros((len(instances), len(frame_positions), height, width), dtype=bool)
    for index, instance in enumerate(instances):
        segmentations = instance["segmentations"]
        for frame, position in enumerate(frame_positions):
            rle = segmentations[position]
            if rle is None:
                continue
            masks[index, frame] = mask_utils.decode({"size": rle["size"], "counts": rle["counts"]}).astype(bool)
    return masks


# ── nearest resizing ──────────────────────────────────────────────────────────


@functools.lru_cache(maxsize=4096)
def nearest_resize_index(input_size: int, output_size: int) -> np.ndarray:
    """Source pixel that PIL's nearest resize reads for each output pixel along one axis.

    The indices are read from PIL itself (a ramp resized with `NEAREST`), so gathering
    with them reproduces `Image.resize(..., NEAREST)` exactly, including PIL's rounding.

    Returns:
        `(output_size,)` int64 array (read-only, cached).
    """
    ramp = Image.fromarray(np.arange(input_size, dtype=np.int32)[None, :])
    index = np.asarray(ramp.resize((output_size, 1), Image.NEAREST), dtype=np.int64)[0]
    index.setflags(write=False)
    return index


def resize_instance_masks(
    instances: Optional[Sequence[dict]], height: int, width: int, resized_height: int, resized_width: int
) -> Optional[np.ndarray]:
    """Decode the masks of an image and resize them to the processed resolution.

    Every mask is decoded once and its sampled pixels are gathered directly, so the
    annotation-resolution masks are never stacked.

    Returns:
        `(num_instances, resized_height, resized_width)` uint8 array of 0 / 1, or `None`
        without instances.

    Raises:
        ValueError: if the masks of one image differ in size or a mask is empty-sized.
    """
    if instances is None or len(instances) == 0:
        return None

    resized = np.empty((len(instances), resized_height, resized_width), dtype=np.uint8)
    mask_shape = None
    for index, instance in enumerate(instances):
        mask = decode_segmentation(instance.get("segmentation"), height, width)
        if mask_shape is None:
            mask_shape = mask.shape
        if mask.shape != mask_shape or 0 in mask.shape:
            raise ValueError(f"The masks of one image must share a non-empty size, got {mask.shape} and {mask_shape}.")
        rows = nearest_resize_index(mask_shape[0], resized_height)
        columns = nearest_resize_index(mask_shape[1], resized_width)
        # Gather along the contiguous axis first (pycocotools masks are column-major).
        if mask.flags.f_contiguous:
            resized[index] = mask[:, columns][rows, :]
        else:
            resized[index] = mask[rows, :][:, columns]
    return resized


def resize_frame_masks(frame_masks: np.ndarray, resized_height: int, resized_width: int) -> np.ndarray:
    """Resize the masks of a clip to the processed resolution.

    Args:
        frame_masks: `(num_instances, num_frames, height, width)` bool or uint8.

    Returns:
        `(num_instances, num_frames, resized_height, resized_width)` uint8 array of 0 / 1.
    """
    num_instances, num_frames, height, width = frame_masks.shape
    if height == resized_height and width == resized_width:
        return np.ascontiguousarray(frame_masks).astype(np.uint8, copy=False)
    rows = nearest_resize_index(height, resized_height)
    columns = nearest_resize_index(width, resized_width)
    flat = frame_masks.reshape(num_instances * num_frames, height, width)
    resized = flat[:, rows, :][:, :, columns]
    return resized.reshape(num_instances, num_frames, resized_height, resized_width).astype(np.uint8, copy=False)


# ── cell occupancy ────────────────────────────────────────────────────────────


def cell_occupancy(masks: np.ndarray, cell_size: int) -> np.ndarray:
    """Fraction of every `cell_size x cell_size` cell that each mask covers.

    Args:
        masks: `(num_instances, num_frames, height, width)` uint8 of 0 / 1, with height
            and width divisible by `cell_size`.

    Returns:
        `(num_instances, num_frames * cells_per_frame)` float32, frames in order and the
        cells of a frame in row-major order: the order of the visual tokens.
    """
    num_instances, num_frames, height, width = masks.shape
    grid_height, grid_width = height // cell_size, width // cell_size
    cells = masks.reshape(num_instances, num_frames, grid_height, cell_size, grid_width, cell_size)
    occupancy = cells.mean(axis=(3, 5), dtype=np.float32)
    return occupancy.reshape(num_instances, num_frames * grid_height * grid_width)


def reading_order(occupancy: np.ndarray) -> np.ndarray:
    """Order of the instances by their first occupied cell (ties keep the input order).

    Args:
        occupancy: `(num_instances, num_cells)` cell occupancy.

    Returns:
        `(num_instances,)` int64 permutation.
    """
    num_instances, num_cells = occupancy.shape
    first_cell = np.full(num_instances, num_cells, dtype=np.int64)
    for index in range(num_instances):
        occupied = np.where(occupancy[index] > 0)[0]
        if len(occupied) > 0:
            first_cell[index] = occupied[0]
    return np.argsort(first_cell, kind="stable")


__all__ = [
    "cell_occupancy",
    "decode_instance_masks",
    "decode_masklet_frames",
    "decode_segmentation",
    "nearest_resize_index",
    "reading_order",
    "resize_frame_masks",
    "resize_instance_masks",
]
