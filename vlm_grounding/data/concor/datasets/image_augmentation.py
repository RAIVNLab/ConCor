# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training augmentations of category-list image datasets: collage, random crop and flip.

Each augmentation wraps a base dataset (`vlm_grounding.data.concor.datasets.image_category`) and shares
its annotation table. A sample of the base is read, the image and the instance masks are
transformed together, and the instances are put back in reading order of the new image.
The returned sample holds the composed image as a `PIL.Image` instead of a path.

    CollageDataset   two to four images in a 2 x 2 grid or in a strip; the text is rebuilt
                     over the instances of all images
    CropDataset      a random crop; instances that mostly fall outside are dropped and the
                     text is rebuilt over the remaining ones
    FlipDataset      the mirrored image; "left" and "right" are swapped in the text

The base dataset and the text mode of a wrapper are independent: a collage in `vocabulary`
mode wraps a base in `present` mode, whose own text is not used. Both draw from the
generator of the sample, so the pair is part of a dataset's definition.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils

from vlm_grounding.data.concor.datasets.base import GroundingDataset
from vlm_grounding.data.concor.datasets.category_text import (
    first_appearance,
    mirror_left_right,
    pos_neg_text,
    present_text,
    vocabulary_text,
)
from vlm_grounding.data.concor.datasets.image_category import TEXT_MODES, ImageCategoryDataset
from vlm_grounding.data.concor.masks import decode_segmentation

logger = logging.getLogger(__name__)

# Random crop: fraction of the image area and aspect ratio (width / height) of the crop.
CROP_AREA_RANGE = (0.4, 0.8)
CROP_ASPECT_RANGE = (0.75, 1.33)
# An instance stays in a crop if this fraction of its area and this many pixels remain.
MIN_KEPT_AREA_FRACTION = 0.05
MIN_KEPT_AREA_PIXELS = 100
# Smallest side of a crop, of a collage cell and of an image that is cropped.
MIN_SIDE = 32

# Collage layout from a uniform draw: a 2 x 2 grid below the first threshold, a horizontal
# strip below the second, a vertical strip otherwise (probabilities 0.6, 0.2 and 0.2).
COLLAGE_LAYOUT_THRESHOLDS = (0.6, 0.8)


# ── masks ─────────────────────────────────────────────────────────────────────


def _open_rgb(image) -> Image.Image:
    """The image of a sample (a path or a `PIL.Image`) in RGB."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    return Image.open(image).convert("RGB")


def _decode_mask(segmentation, height: int, width: int) -> np.ndarray:
    """A COCO segmentation as a uint8 mask of 0 / 1 (an RLE keeps its own size)."""
    return decode_segmentation(segmentation, height, width).astype(np.uint8)


def _encode_mask(mask: np.ndarray) -> dict:
    """A binary mask as a COCO RLE `{"size": [h, w], "counts": str}`."""
    rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def _first_pixel(mask: np.ndarray) -> Tuple[float, float]:
    """`(y, x)` of the first pixel of a mask in reading order; infinite for an empty mask."""
    rows = np.flatnonzero(mask.any(axis=1))
    if len(rows) == 0:
        return (float("inf"), float("inf"))
    first_row = int(rows[0])
    return (float(first_row), float(np.flatnonzero(mask[first_row])[0]))


def _resize_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    """Nearest-neighbour resize of a uint8 mask."""
    return np.array(Image.fromarray(mask).resize((width, height), Image.NEAREST), dtype=np.uint8)


def _transformed_instance(mask: np.ndarray, category_name: str) -> Optional[dict]:
    """The instance of a transformed mask, or `None` if the mask is empty."""
    if int(mask.sum()) == 0:
        return None
    return {"segmentation": _encode_mask(mask), "category_name": category_name, "first_pixel": _first_pixel(mask)}


# ── text and sample of the transformed image ──────────────────────────────────


def _category_text(
    instances: List[dict], vocabulary: Optional[Sequence[str]], text_mode: str, rng: np.random.RandomState
) -> Tuple[str, List[list], List[dict]]:
    """Text of a transformed image.

    Args:
        instances: the instances of the image, each with a `category_name`.
        text_mode: `"present"` (separators drawn from `rng`), `"vocabulary"` or `"pos_neg"`
            (balanced negatives).

    Returns:
        `(text, text_spans, kept_instances)`; `pos_neg` keeps the instances of the selected
        positive categories only. Without instances the text is empty and `rng` untouched.
    """
    if not instances:
        return "", [], []
    if text_mode == "vocabulary":
        text, spans = vocabulary_text(vocabulary, rng)
    elif text_mode == "pos_neg":
        present = sorted({instance["category_name"] for instance in instances})
        text, spans, positives = pos_neg_text(present, vocabulary, rng)
        selected = set(positives)
        instances = [instance for instance in instances if instance["category_name"] in selected]
    else:
        text, spans = present_text((instance["category_name"] for instance in instances), rng)
    return text, [[spans[instance["category_name"]]] for instance in instances], instances


def _augmented_sample(
    image: Image.Image, instances: List[dict], text_spans: List[list], text: str, augmentation: str
) -> dict:
    """Sample of a transformed image, its instances sorted in reading order."""
    order = sorted(range(len(instances)), key=lambda position: instances[position]["first_pixel"])
    return {
        "image": image,
        "text": text,
        "instances": [
            {"segmentation": instances[position]["segmentation"], "category_name": instances[position]["category_name"]}
            for position in order
        ],
        "text_spans": [text_spans[position] for position in order],
        "metadata": {"height": image.size[1], "width": image.size[0], "augmentation": augmentation},
    }


# ── wrappers ──────────────────────────────────────────────────────────────────


class _ImageAugmentation(GroundingDataset):
    """A view of a base dataset: `data` is the annotation table of the base.

    Filtering, capping or replacing `data` on the view therefore acts on the base.
    """

    def __init__(self, base: ImageCategoryDataset, name: Optional[str], augmentation: str):
        # The table belongs to the base: assigning `data` here would replace it.
        self.base = base
        self.name = name if name is not None else f"{base.name}/{augmentation}"
        self.split = base.split

    @property
    def data(self):
        return self.base.data

    @data.setter
    def data(self, rows) -> None:
        self.base.data = rows


def _check_text_mode(text_mode: str) -> None:
    if text_mode not in TEXT_MODES:
        raise ValueError(f"text_mode must be one of {TEXT_MODES}, got {text_mode!r}.")


class CollageDataset(_ImageAugmentation):
    """Collages of images of a base dataset.

    A sample draws a layout: a 2 x 2 grid of four images (probability 0.6), or a horizontal
    or a vertical strip (0.2 each) of two or three images. The first image is the row of
    the sample, the others are random rows. Grid cells have the median size of the images;
    every image is resized to cover its cell and cropped at the center. The images of a
    strip are resized to the median height (width for a vertical strip). An image that
    cannot be read is left out; a grid with fewer than four images becomes a horizontal
    strip.

    Args:
        base: dataset of the single images.
        text_mode: text of the collage: `"vocabulary"`, `"pos_neg"` or `"present"`.
        name: dataset name; defaults to `"<base name>/collage"`.
    """

    def __init__(self, base: ImageCategoryDataset, text_mode: str, name: Optional[str] = None):
        _check_text_mode(text_mode)
        super().__init__(base, name, "collage")
        self.text_mode = text_mode
        self.vocabulary = base.vocabulary if text_mode != "present" else None

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """A collage whose first image is row `index`; `image` is the composed `PIL.Image`."""
        draw = rng.random()
        if draw < COLLAGE_LAYOUT_THRESHOLDS[0]:
            layout, num_images = "grid", 4
        elif draw < COLLAGE_LAYOUT_THRESHOLDS[1]:
            layout, num_images = "horizontal", int(rng.randint(2, 4))
        else:
            layout, num_images = "vertical", int(rng.randint(2, 4))

        num_rows = len(self.data)
        row_indices = [index] + [int(rng.randint(0, num_rows)) for _ in range(num_images - 1)]

        images: List[Image.Image] = []
        masks_per_image: List[List[Tuple[np.ndarray, str]]] = []
        for row_index in row_indices:
            try:
                sample = self.base.get(row_index, rng)
                image = Image.open(sample["image"]).convert("RGB")
                width, height = image.size
                masks = [
                    (_decode_mask(instance["segmentation"], height, width), instance["category_name"])
                    for instance in sample["instances"]
                ]
            except Exception as error:  # an unreadable image is left out of the collage
                logger.warning("%s: row %d left out of a collage: %s", self.name, row_index, error)
                continue
            images.append(image)
            masks_per_image.append(masks)

        if not images:
            return self.base.get(index, rng)
        if layout == "grid" and len(images) < 4:
            layout = "horizontal"

        if layout == "grid":
            canvas, placed = _grid_collage(images, masks_per_image)
        elif layout == "horizontal":
            canvas, placed = _strip_collage(images, masks_per_image, horizontal=True)
        else:
            canvas, placed = _strip_collage(images, masks_per_image, horizontal=False)

        text, text_spans, kept = _category_text(placed, self.vocabulary, self.text_mode, rng)
        return _augmented_sample(canvas, kept, text_spans, text, "collage")


def _paste_masks(
    masks: Sequence[np.ndarray], category_names: Sequence[str], canvas_size: Tuple[int, int], top: int, left: int
) -> List[dict]:
    """Instances of the masks of one image placed at `(top, left)` on a canvas of `(height, width)`."""
    placed = []
    for mask, category_name in zip(masks, category_names):
        canvas_mask = np.zeros(canvas_size, dtype=np.uint8, order="F")
        canvas_mask[top : top + mask.shape[0], left : left + mask.shape[1]] = mask
        instance = _transformed_instance(canvas_mask, category_name)
        if instance is not None:
            placed.append(instance)
    return placed


def _grid_collage(images: List[Image.Image], masks_per_image: List[list]) -> Tuple[Image.Image, List[dict]]:
    """2 x 2 grid of four images, each resized to cover its cell and center-cropped."""
    cell_height = max(int(np.median([image.size[1] for image in images])), MIN_SIDE)
    cell_width = max(int(np.median([image.size[0] for image in images])), MIN_SIDE)
    canvas_size = (2 * cell_height, 2 * cell_width)
    canvas = Image.new("RGB", (canvas_size[1], canvas_size[0]))
    corners = [(0, 0), (cell_width, 0), (0, cell_height), (cell_width, cell_height)]

    placed: List[dict] = []
    for (left, top), image, masks in zip(corners, images, masks_per_image):
        width, height = image.size
        scale = max(cell_height / height, cell_width / width)
        resized_height = max(int(round(height * scale)), cell_height)
        resized_width = max(int(round(width * scale)), cell_width)
        crop_top = (resized_height - cell_height) // 2
        crop_left = (resized_width - cell_width) // 2

        resized = image.resize((resized_width, resized_height), Image.LANCZOS)
        canvas.paste(resized.crop((crop_left, crop_top, crop_left + cell_width, crop_top + cell_height)), (left, top))
        cell_masks = [
            _resize_mask(mask, resized_width, resized_height)[
                crop_top : crop_top + cell_height, crop_left : crop_left + cell_width
            ]
            for mask, _ in masks
        ]
        placed.extend(_paste_masks(cell_masks, [name for _, name in masks], canvas_size, top, left))
    return canvas, placed


def _strip_collage(
    images: List[Image.Image], masks_per_image: List[list], horizontal: bool
) -> Tuple[Image.Image, List[dict]]:
    """Images side by side at the median height (`horizontal`) or stacked at the median width."""
    if horizontal:
        height = max(int(np.median([image.size[1] for image in images])), MIN_SIDE)
        sizes = [(max(int(round(image.size[0] * (height / image.size[1]))), 1), height) for image in images]
        canvas_size = (height, sum(width for width, _ in sizes))
    else:
        width = max(int(np.median([image.size[0] for image in images])), MIN_SIDE)
        sizes = [(width, max(int(round(image.size[1] * (width / image.size[0]))), 1)) for image in images]
        canvas_size = (sum(height for _, height in sizes), width)
    canvas = Image.new("RGB", (canvas_size[1], canvas_size[0]))

    placed: List[dict] = []
    offset = 0
    for image, masks, (width, height) in zip(images, masks_per_image, sizes):
        top, left = (0, offset) if horizontal else (offset, 0)
        canvas.paste(image.resize((width, height), Image.LANCZOS), (left, top))
        resized_masks = [_resize_mask(mask, width, height) for mask, _ in masks]
        placed.extend(_paste_masks(resized_masks, [name for _, name in masks], canvas_size, top, left))
        offset += width if horizontal else height
    return canvas, placed


class CropDataset(_ImageAugmentation):
    """Random crops of the images of a base dataset.

    The crop covers 40 % to 80 % of the image area with an aspect ratio between 0.75 and
    1.33. An instance is kept if at least 5 % of its area and 100 pixels lie inside. The
    text is rebuilt over the kept instances. The sample of the base is returned unchanged
    if the image is smaller than 32 pixels on a side or no instance is kept.

    Args:
        base: dataset of the uncropped images.
        text_mode: text of the crop: `"vocabulary"`, `"pos_neg"` or `"present"`.
        name: dataset name; defaults to `"<base name>/crop"`.
    """

    def __init__(self, base: ImageCategoryDataset, text_mode: str, name: Optional[str] = None):
        _check_text_mode(text_mode)
        super().__init__(base, name, "crop")
        self.text_mode = text_mode
        self.vocabulary = base.vocabulary if text_mode != "present" else None
        self.allow_zero_instances = base.allow_zero_instances

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """A random crop of the sample of row `index`; `image` is the cropped `PIL.Image`."""
        sample = self.base.get(index, rng)
        image = _open_rgb(sample["image"])
        width, height = image.size
        if width < MIN_SIDE or height < MIN_SIDE:
            return sample

        crop_area = height * width * rng.uniform(CROP_AREA_RANGE[0], CROP_AREA_RANGE[1])
        aspect = rng.uniform(CROP_ASPECT_RANGE[0], CROP_ASPECT_RANGE[1])
        crop_width = min(max(int(round(np.sqrt(crop_area * aspect))), MIN_SIDE), width)
        crop_height = min(max(int(round(np.sqrt(crop_area / aspect))), MIN_SIDE), height)
        left = int(rng.randint(0, width - crop_width + 1))
        top = int(rng.randint(0, height - crop_height + 1))

        kept = []
        for instance in sample["instances"]:
            mask = _decode_mask(instance["segmentation"], height, width)
            area = int(mask.sum())
            if area == 0:
                continue
            cropped_mask = mask[top : top + crop_height, left : left + crop_width].copy()
            if int(cropped_mask.sum()) < max(MIN_KEPT_AREA_FRACTION * area, MIN_KEPT_AREA_PIXELS):
                continue
            kept.append(_transformed_instance(cropped_mask, instance["category_name"]))
        if not kept:
            return sample

        text, text_spans, kept = _category_text(kept, self.vocabulary, self.text_mode, rng)
        cropped_image = image.crop((left, top, left + crop_width, top + crop_height))
        return _augmented_sample(cropped_image, kept, text_spans, text, "crop")


class FlipDataset(_ImageAugmentation):
    """The samples of a base dataset mirrored left to right (every sample is flipped).

    "left" and "right" are swapped in the text and in the category names. A text that lists
    the present categories in reading order (base in `present` mode) is re-ordered for the
    mirrored image, each gap keeping its separator; other texts keep their order.

    Args:
        base: dataset of the unflipped images.
        name: dataset name; defaults to `"<base name>/flip"`.
    """

    def __init__(self, base: ImageCategoryDataset, name: Optional[str] = None):
        super().__init__(base, name, "flip")
        self.reading_order_text = base.text_mode == "present"
        self.allow_zero_instances = base.allow_zero_instances

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The mirrored sample of row `index`; `image` is the flipped `PIL.Image`."""
        sample = self.base.get(index, rng)
        image = _open_rgb(sample["image"])
        width, height = image.size
        flipped_image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        text, shift = mirror_left_right(sample["text"])
        instances, text_spans = [], []
        for instance, spans in zip(sample["instances"], sample["text_spans"]):
            mask = _decode_mask(instance["segmentation"], height, width)[:, ::-1]
            instances.append(
                {
                    "segmentation": _encode_mask(mask),
                    "category_name": mirror_left_right(instance["category_name"])[0],
                    "first_pixel": _first_pixel(mask),
                }
            )
            text_spans.append([(shift(start), shift(end)) for start, end in spans])

        if self.reading_order_text and instances:
            # The same categories and separators, in the reading order of the mirrored image.
            spans_in_text = sorted({spans[0] for spans in sample["text_spans"]})
            separators = [
                sample["text"][end:next_start] for (_, end), (next_start, _) in zip(spans_in_text, spans_in_text[1:])
            ]
            order = sorted(range(len(instances)), key=lambda position: instances[position]["first_pixel"])
            categories = first_appearance(instances[position]["category_name"] for position in order)
            parts, positions, position = [], {}, 0
            for rank, category in enumerate(categories):
                if rank > 0:
                    parts.append(separators[rank - 1])
                    position += len(separators[rank - 1])
                positions[category] = (position, position + len(category))
                parts.append(category)
                position += len(category)
            text = "".join(parts)
            text_spans = [[positions[instance["category_name"]]] for instance in instances]

        flipped = _augmented_sample(flipped_image, instances, text_spans, text, "flip")
        flipped["metadata"] = {**sample["metadata"], **flipped["metadata"]}
        return flipped


__all__ = [
    "CROP_AREA_RANGE",
    "CROP_ASPECT_RANGE",
    "MIN_KEPT_AREA_FRACTION",
    "MIN_KEPT_AREA_PIXELS",
    "CollageDataset",
    "CropDataset",
    "FlipDataset",
]
