# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Images annotated with instance masks and one category name per instance.

One annotation row is one image. A sample lists category names as its text
(`vlm_grounding.data.concor.datasets.category_text`) and holds the instances of the listed categories in
reading order: sorted by the first pixel of their mask, top to bottom, then left to right.
Every instance corresponds to the span of its category name.

COCO, COCONut, ADE20K, EntitySeg, LVIS, PixMo Points, SA-1B, Roboflow-VL-100 and FSC-147
are read with this class; they differ in the text mode and in the options below.
"""

from __future__ import annotations

import bisect
import copy
import json
from typing import List, Optional, Sequence

import numpy as np

from vlm_grounding.data.concor.datasets.base import GroundingDataset, read_annotation_rows, resolve_media_path
from vlm_grounding.data.concor.datasets.category_text import (
    NEGATIVE_COUNT_RULES,
    join_categories,
    pos_neg_text,
    present_text,
    sorted_vocabulary_text,
    vocabulary_text,
)

TEXT_MODES = ("present", "vocabulary", "pos_neg")


def reading_order(instances: List[dict]) -> List[dict]:
    """Instances sorted by the first pixel `(y, x)` of their mask; ties keep the stored order."""
    return sorted(instances, key=lambda instance: tuple(instance["first_pixel"]))


def instance_count_buckets(counts: Sequence[int], bounds: Sequence[Optional[int]]) -> List[np.ndarray]:
    """Group rows by their number of instances.

    Args:
        counts: number of instances of every row.
        bounds: increasing inclusive upper bounds, one per bucket: a row with `n` instances
            belongs to the first bucket whose bound is at least `n`. `None` as the last
            bound leaves the last bucket open. Rows above the last bound are in no bucket.

    Returns:
        The row indices (int64, increasing) of every non-empty bucket, buckets in order.
    """
    open_ended = len(bounds) > 0 and bounds[-1] is None
    finite_bounds = list(bounds[:-1] if open_ended else bounds)
    num_buckets = len(finite_bounds) + int(open_ended)
    members: List[List[int]] = [[] for _ in range(num_buckets)]
    for row_index, count in enumerate(counts):
        bucket = bisect.bisect_left(finite_bounds, int(count))
        if bucket < num_buckets:
            members[bucket].append(row_index)
    return [np.asarray(rows, dtype=np.int64) for rows in members if rows]


class ImageCategoryDataset(GroundingDataset):
    """Category-list samples of an image dataset.

    Args:
        annotation_file: parquet file with one row per image: `image_key`, `image_id`,
            `height`, `width` and `instances_json`, a list of
            `{"category_name", "segmentation", "first_pixel", ...}`.
        media_root: folder that `image_key` is relative to.
        split: `"train"` or `"validation"`. Validation samples list the vocabulary in
            alphabetical order and require `text_mode="vocabulary"`.
        text_mode: `"present"`, `"vocabulary"` or `"pos_neg"`
            (see `vlm_grounding.data.concor.datasets.category_text`). `pos_neg` samples keep only the
            instances of the selected positive categories.
        name: dataset name; defaults to `"<file name>/<text_mode>"`.
        draw_separators: in `present` mode, draw the separator of every gap from the
            generator of the sample instead of using the default separator.
        negative_count: rule for the number of negatives in `pos_neg` mode.
        bucket_bounds: when set, the row index passed to `get` is ignored: a sample draws
            one of the non-empty buckets of `instance_count_buckets` uniformly, then a row
            of that bucket uniformly, so that images with few and with many instances are
            seen equally often. Requires the column `total_instances`.
        allow_zero_instances: whether an image without instances is a valid sample. Its
            text lists the labels of the row (column `labels_json`).

    Attributes:
        vocabulary: sorted category names of the annotation file. It is read from the
            whole file when first needed (at construction for the text modes that list it).
    """

    def __init__(
        self,
        annotation_file: str,
        media_root: str,
        split: str = "train",
        *,
        text_mode: str,
        name: Optional[str] = None,
        draw_separators: bool = False,
        negative_count: str = "balanced",
        bucket_bounds: Optional[Sequence[Optional[int]]] = None,
        allow_zero_instances: bool = False,
    ):
        if text_mode not in TEXT_MODES:
            raise ValueError(f"text_mode must be one of {TEXT_MODES}, got {text_mode!r}.")
        if negative_count not in NEGATIVE_COUNT_RULES:
            raise ValueError(f"negative_count must be one of {NEGATIVE_COUNT_RULES}, got {negative_count!r}.")
        if split == "validation" and text_mode != "vocabulary":
            raise ValueError("Validation samples list the sorted vocabulary: use text_mode='vocabulary'.")
        if name is None:
            file_name = annotation_file.replace("\\", "/").rsplit("/", 1)[-1]
            name = f"{file_name.rsplit('.', 1)[0]}/{text_mode}"
        super().__init__(name, split)
        self.media_root = media_root
        self.text_mode = text_mode
        self.draw_separators = draw_separators
        self.negative_count = negative_count
        self.allow_zero_instances = allow_zero_instances

        columns = ["image_key", "image_id", "height", "width", "instances_json"]
        if allow_zero_instances:
            columns.append("labels_json")
        if bucket_bounds is not None:
            columns.append("total_instances")
        self.data = read_annotation_rows(annotation_file, columns)

        self._buckets: Optional[List[np.ndarray]] = None
        if bucket_bounds is not None:
            self._buckets = instance_count_buckets([row["total_instances"] for row in self.data], bucket_bounds)

        self._vocabulary: Optional[List[str]] = None
        self._sorted_text = None
        if text_mode != "present":
            self._vocabulary = self._read_vocabulary()
        if split == "validation":
            self._sorted_text = sorted_vocabulary_text(self._vocabulary)

    def _read_vocabulary(self) -> List[str]:
        names = set()
        for row in self.data:
            names.update(instance["category_name"] for instance in json.loads(row["instances_json"]))
        return sorted(names)

    @property
    def vocabulary(self) -> List[str]:
        """Sorted category names of the annotation file."""
        if self._vocabulary is None:
            self._vocabulary = self._read_vocabulary()
        return self._vocabulary

    def view(self, text_mode: str, name: Optional[str] = None) -> "ImageCategoryDataset":
        """A dataset over the same annotation table with another text mode.

        The view shares the rows and the vocabulary with this dataset, so the file is read
        once for all text modes of a source. Rows are never modified, and assigning `data`
        of one of the datasets leaves the other unchanged. Create views before the table is
        filtered or capped: the vocabulary is that of the whole file.

        Args:
            text_mode: text mode of the view.
            name: dataset name; defaults to the name of this dataset with the new text mode.
        """
        if text_mode not in TEXT_MODES:
            raise ValueError(f"text_mode must be one of {TEXT_MODES}, got {text_mode!r}.")
        if self.split == "validation" and text_mode != "vocabulary":
            raise ValueError("Validation samples list the sorted vocabulary: use text_mode='vocabulary'.")
        view = copy.copy(self)
        view.text_mode = text_mode
        view.name = name if name is not None else f"{self.name.rsplit('/', 1)[0]}/{text_mode}"
        if text_mode != "present":
            view._vocabulary = self.vocabulary
        return view

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index` (of a drawn row with `bucket_bounds`).

        Instances are `{"segmentation", "category_name"}` in reading order; `image` is a path.
        """
        if self._buckets is not None:
            bucket = self._buckets[rng.randint(len(self._buckets))]
            index = int(bucket[rng.randint(len(bucket))])
        row = self.data[index]
        instances = reading_order(json.loads(row["instances_json"]))

        if self.text_mode == "present":
            separator_rng = rng if self.draw_separators else None
            if instances or not self.allow_zero_instances:
                text, spans = present_text((instance["category_name"] for instance in instances), separator_rng)
            else:  # an image without instances: the text lists its labels as they are stored
                text, spans = join_categories(json.loads(row["labels_json"]), separator_rng)
        elif self.text_mode == "vocabulary":
            # Validation draws as training does, which keeps later draws of the sample in step.
            text, spans = vocabulary_text(self._vocabulary, rng)
            if self._sorted_text is not None:
                text, spans = self._sorted_text
        else:
            present = sorted({instance["category_name"] for instance in instances})
            text, spans, positives = pos_neg_text(present, self._vocabulary, rng, self.negative_count)
            selected = set(positives)
            instances = [instance for instance in instances if instance["category_name"] in selected]

        return {
            "image": resolve_media_path(self.media_root, row["image_key"]),
            "text": text,
            "instances": [
                {"segmentation": instance["segmentation"], "category_name": instance["category_name"]}
                for instance in instances
            ],
            "text_spans": [[spans[instance["category_name"]]] for instance in instances],
            "metadata": {
                "image_id": row["image_id"],
                "image_key": row["image_key"],
                "height": row["height"],
                "width": row["width"],
            },
        }


__all__ = ["TEXT_MODES", "ImageCategoryDataset", "instance_count_buckets", "reading_order"]
