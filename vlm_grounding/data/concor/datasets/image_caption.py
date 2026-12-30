# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Caption-style image datasets: a caption whose phrases are grounded to instance masks.

One annotation row is one image-text pair. The annotation is stored as *groups*: a phrase,
given by one or more character spans of the caption, and the instances it refers to.

    image_key     image path relative to the media root
    caption       the text
    groups_json   [{"char_spans": [[start, end], ...], "instance_ids": ["<id>", ...]}, ...]
    masks_json    {"<id>": {"size": [h, w], "counts": "<COCO RLE>"}}; a mask stored as
                  polygons has "polygon": [[x1, y1, x2, y2, ...], ...] in place of "counts"

Every group of a released file has at least one span and one instance, and its spans lie
inside the caption. A phrase may refer to several instances ("two dogs"), and an instance
may be referred to by several phrases ("a dog ... it").
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pycocotools import mask as mask_utils

from vlm_grounding.data.concor.datasets.base import GroundingDataset, read_annotation_rows, resolve_media_path

Span = Tuple[int, int]

COLUMNS = ("image_key", "image_id", "height", "width", "caption", "groups_json", "masks_json")


def collect_instance_spans(groups: Sequence[dict]) -> Dict[str, List[Span]]:
    """Character spans of every instance that the groups mention.

    Args:
        groups: `[{"char_spans": [[start, end], ...], "instance_ids": [...]}, ...]`.

    Returns:
        `{instance id: [(start, end), ...]}` in order of first mention. An instance listed
        by several groups receives the spans of all of them, in group order.
    """
    spans_by_instance: Dict[str, List[Span]] = {}
    for group in groups:
        spans = [(int(start), int(end)) for start, end in group["char_spans"]]
        for instance_id in group["instance_ids"]:
            spans_by_instance.setdefault(instance_id, []).extend(spans)
    return spans_by_instance


def to_rle(mask: dict) -> dict:
    """COCO run-length encoding of a stored mask.

    Args:
        mask: `{"size": [h, w], "counts": str}`, or `{"size": [h, w], "polygon": [...]}`
            whose polygons are rasterized at the stored size and merged.

    Returns:
        `{"size": [h, w], "counts": str}`.
    """
    height, width = mask["size"]
    if "polygon" in mask:
        merged = mask_utils.merge(mask_utils.frPyObjects(mask["polygon"], height, width))
        return {"size": [height, width], "counts": merged["counts"].decode("ascii")}
    return {"size": [height, width], "counts": mask["counts"]}


class ImageCaptionDataset(GroundingDataset):
    """An image and a caption with phrase-to-mask correspondences.

    Used for COCONut-PanCap, GroundedRef, GoldG (Flickr30k and GQA), GPIC and Flickr30k,
    for training and for evaluation.

    A sample has one instance per mask that the caption mentions, in order of first
    mention; masks of zero area are left out. `text_spans[i]` holds the character spans of
    all phrases that refer to instance `i`. The pair (mask of `instances[i]`,
    `text_spans[i]`) is one ground-truth correspondence: training supervises one bridge
    token with it, and evaluation matches the predictions against these pairs, in this
    order, with the masks at the resolution of the image.

    A sample is `{"image", "text", "instances", "text_spans", "metadata"}` with
    `instances[i] = {"id": str, "segmentation": COCO RLE}` and
    `metadata = {"image_id", "image_key", "height", "width"}`.

    Args:
        annotation_file: released parquet file of the dataset.
        media_root: folder that the `image_key` of a row is relative to.
        split: `"train"` or `"validation"`.
        name: dataset name; defaults to the name of the annotation file without extension.
    """

    def __init__(self, annotation_file: str, media_root: str, split: str = "train", name: Optional[str] = None):
        super().__init__(name or os.path.splitext(os.path.basename(annotation_file))[0], split)
        self.media_root = media_root
        self.data = read_annotation_rows(annotation_file, columns=COLUMNS)

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`. The sample is deterministic: `rng` is not used."""
        row = self.data[index]
        masks = json.loads(row["masks_json"])

        instances, text_spans = [], []
        for instance_id, spans in collect_instance_spans(json.loads(row["groups_json"])).items():
            if instance_id not in masks:
                continue
            segmentation = to_rle(masks[instance_id])
            if mask_utils.area(segmentation) == 0:
                continue
            instances.append({"id": instance_id, "segmentation": segmentation})
            text_spans.append(spans)

        return {
            "image": resolve_media_path(self.media_root, row["image_key"]),
            "text": row["caption"],
            "instances": instances,
            "text_spans": text_spans,
            "metadata": {
                "image_id": row["image_id"],
                "image_key": row["image_key"],
                "height": row["height"],
                "width": row["width"],
            },
        }


__all__ = ["ImageCaptionDataset", "collect_instance_spans", "to_rle"]
