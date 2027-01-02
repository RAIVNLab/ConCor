# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Augmented clips: flips, crops and collages that are composed on the fly.

The frames of a plain clip are read by `vlm_grounding.models.shared.hf.processing_concor.load_frames`. An augmented
clip adds one more frame source to the `video` dict of a sample, `composite`: its frames
are composed from the frames of one or more source clips. A composite is a dict

    {"height": H, "width": W,                canvas size of the output clip
     "sources": [source, ...],
     "min_kept_area": None | (fraction, pixels)}

and a source places one clip on the canvas:

    {"video": {...},                         video dict of the source clip
     "frame_index": [int, ...],              source frame shown by every output frame
     "box": (x, y, w, h),                    crop of the source frame (annotation pixels)
     "hflip": bool,                          mirror the crop left-right
     "size": (w, h),                         size the crop is resized to
     "window": (x, y, w, h),                 part of the resized crop that is kept
     "offset": (x, y)}                       where the window is pasted on the canvas

Frames are resized with Lanczos and masks with nearest-neighbour sampling. Every instance
of a composite sample names its source clip in `instance["source"]`. With `min_kept_area`,
an instance is dropped when fewer than `max(fraction * area, pixels)` of its pixels on the
sampled frames lie inside the crop box.

Only the requested frames are read and only the requested masks are decoded.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from vlm_grounding.data.concor.masks import nearest_resize_index
from vlm_grounding.models.shared.hf import processing_concor
from vlm_grounding.models.shared.hf.processing_concor import NUM_FRAME_THREADS, open_video_file


def load_frames(video: dict, positions: Sequence[int]) -> np.ndarray:
    """Read the frames of a clip, plain or augmented, at the given positions of its frame list.

    Returns:
        `(len(positions), H, W, 3)` uint8 RGB array.
    """
    composite = video.get("composite")
    if composite is not None:
        return load_composite_frames(composite, positions)
    return processing_concor.load_frames(video, positions)


# ── composite clips: frames ───────────────────────────────────────────────────


def _to_annotation_size(image: Image.Image, video: dict) -> Image.Image:
    """Resize a frame to the annotation size of its clip, which the source geometry refers to."""
    size = (int(video["width"]), int(video["height"]))
    return image if image.size == size else image.resize(size, Image.BILINEAR)


def _read_source_image(video: dict, position: int) -> Image.Image:
    image = Image.open(f"{video['frames_dir']}/{video['frame_names'][position]}.jpg").convert("RGB")
    return _to_annotation_size(image, video)


def _read_source_video(video: dict, positions: Sequence[int]) -> List[Image.Image]:
    arrays = open_video_file(video["video_path"]).get_batch(positions).asnumpy()
    return [_to_annotation_size(Image.fromarray(array), video) for array in arrays]


def _place_source_frame(image: Image.Image, source: dict) -> np.ndarray:
    """Crop, mirror and resize one source frame, and keep its window."""
    x, y, width, height = source["box"]
    if (x, y, width, height) != (0, 0) + image.size:
        image = image.crop((x, y, x + width, y + height))
    if source["hflip"]:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if tuple(source["size"]) != image.size:
        image = image.resize(tuple(source["size"]), Image.LANCZOS)
    window_x, window_y, window_width, window_height = source["window"]
    if (window_x, window_y, window_width, window_height) != (0, 0) + image.size:
        image = image.crop((window_x, window_y, window_x + window_width, window_y + window_height))
    return np.asarray(image)


def load_composite_frames(composite: dict, positions: Sequence[int]) -> np.ndarray:
    """Compose the output frames of an augmented clip.

    Args:
        composite: the composite spec (see the module docstring).
        positions: output frame positions.

    Returns:
        `(len(positions), composite["height"], composite["width"], 3)` uint8 RGB array.
    """
    sources = composite["sources"]
    source_positions = [[source["frame_index"][int(position)] for position in positions] for source in sources]
    needed = [sorted(set(frame_positions)) for frame_positions in source_positions]
    with ThreadPoolExecutor(NUM_FRAME_THREADS) as pool:
        reads = {}
        for index, source in enumerate(sources):
            if source["video"].get("video_path"):
                reads[index] = pool.submit(_read_source_video, source["video"], needed[index])
            else:
                for position in needed[index]:
                    reads[(index, position)] = pool.submit(_read_source_image, source["video"], position)
        frames = {}
        for index, source in enumerate(sources):
            if source["video"].get("video_path"):
                images = reads[index].result()
                frames.update({(index, position): image for position, image in zip(needed[index], images)})
            else:
                frames.update({(index, position): reads[(index, position)].result() for position in needed[index]})
        keys = list(frames)
        placed = dict(zip(keys, pool.map(lambda key: _place_source_frame(frames[key], sources[key[0]]), keys)))

    output = np.zeros((len(positions), composite["height"], composite["width"], 3), dtype=np.uint8)
    for index, source in enumerate(sources):
        offset_x, offset_y = source["offset"]
        window_width, window_height = source["window"][2:]
        rows = slice(offset_y, offset_y + window_height)
        columns = slice(offset_x, offset_x + window_width)
        for frame, position in enumerate(source_positions[index]):
            output[frame, rows, columns] = placed[(index, position)]
    return output


# ── composite clips: masks ────────────────────────────────────────────────────


def _source_pixel_maps(
    source: dict, output_rows: np.ndarray, output_columns: np.ndarray
) -> Tuple[int, int, np.ndarray, int, int, np.ndarray]:
    """Where one source lands in the resized output, and which source pixels it shows.

    Args:
        output_rows, output_columns: canvas row / column read by every row / column of the
            resized output.

    Returns:
        `(row_start, row_end, source_rows, column_start, column_end, source_columns)`: the
        output rows `[row_start, row_end)` and columns `[column_start, column_end)` that
        the source covers, and the row / column of the source annotation that each shows.
    """
    x, y, width, height = source["box"]
    resized_width, resized_height = source["size"]
    window_x, window_y, window_width, window_height = source["window"]
    offset_x, offset_y = source["offset"]
    rows = np.flatnonzero((output_rows >= offset_y) & (output_rows < offset_y + window_height))
    columns = np.flatnonzero((output_columns >= offset_x) & (output_columns < offset_x + window_width))
    source_rows = y + nearest_resize_index(height, resized_height)[output_rows[rows] - offset_y + window_y]
    # column of the (possibly mirrored) crop
    crop_columns = nearest_resize_index(width, resized_width)[output_columns[columns] - offset_x + window_x]
    source_columns = x + (width - 1 - crop_columns if source["hflip"] else crop_columns)
    row_start, row_end = (int(rows[0]), int(rows[-1]) + 1) if len(rows) else (0, 0)
    column_start, column_end = (int(columns[0]), int(columns[-1]) + 1) if len(columns) else (0, 0)
    # The index maps are monotonic, so the covered rows and columns are contiguous.
    assert row_end - row_start == len(rows) and column_end - column_start == len(columns)
    return row_start, row_end, source_rows, column_start, column_end, source_columns


def compose_masklet_frames(
    composite: dict, instances: Sequence[dict], positions: Sequence[int], resized_height: int, resized_width: int
) -> np.ndarray:
    """Masks of an augmented clip at the processed resolution.

    Equal to composing every mask on the canvas and resizing the canvas to
    `(resized_height, resized_width)` with nearest-neighbour sampling, without building a
    canvas-size array.

    Args:
        composite: the composite spec (see the module docstring).
        instances: dicts with `segmentations` (one RLE or `None` per frame of the source
            clip) and `source` (index of the source clip, default 0).
        positions: output frame positions.

    Returns:
        `(num_instances, len(positions), resized_height, resized_width)` bool array.
    """
    sources = composite["sources"]
    output_rows = nearest_resize_index(composite["height"], resized_height)
    output_columns = nearest_resize_index(composite["width"], resized_width)
    pixel_maps = [_source_pixel_maps(source, output_rows, output_columns) for source in sources]
    min_kept_area = composite.get("min_kept_area")

    masks = np.zeros((len(instances), len(positions), resized_height, resized_width), dtype=bool)
    for index, instance in enumerate(instances):
        source = sources[instance.get("source", 0)]
        row_start, row_end, source_rows, column_start, column_end, source_columns = pixel_maps[
            instance.get("source", 0)
        ]
        annotation_shape = (int(source["video"]["height"]), int(source["video"]["width"]))
        x, y, width, height = source["box"]
        full_area = kept_area = 0
        for frame, position in enumerate(positions):
            segmentation = instance["segmentations"][source["frame_index"][int(position)]]
            if segmentation is None:
                continue
            rle = {"size": segmentation["size"], "counts": segmentation["counts"]}
            if mask_utils.area(rle) == 0:
                continue  # absent on this frame
            mask = mask_utils.decode(rle)
            if mask.shape != annotation_shape:
                raise ValueError(f"Mask size {mask.shape} differs from the clip annotation size {annotation_shape}.")
            if min_kept_area is not None:
                full_area += int(mask.sum())
                kept_area += int(mask[y : y + height, x : x + width].sum())
            if row_end > row_start and column_end > column_start:
                # pycocotools masks are column-major: gather the columns first
                placed_mask = mask[:, source_columns][source_rows, :]
                masks[index, frame, row_start:row_end, column_start:column_end] = placed_mask
        if min_kept_area is not None and kept_area < max(min_kept_area[0] * full_area, min_kept_area[1]):
            masks[index] = False  # mostly cut off by the crop
    return masks


__all__ = ["compose_masklet_frames", "load_composite_frames", "load_frames"]
