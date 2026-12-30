# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""A dataset as the training stream and the evaluation loaders read it.

`SourceDataset` wraps a dataset object that follows this protocol:

    data                    list-like table of annotation rows
    get(index, rng)         the sample of row `index` (`rng`: numpy `RandomState`)
    name                    dataset name
    has_objects             False for sets without object annotation (action-only videos)
    has_actions             True for sets with action annotation
    allow_zero_instances    whether a sample without any object is a valid training sample

The wrapper drops the rows that carry no annotation when it is built. Its `data` can then
be capped (`max_examples` of a mixture) or replaced by a memory-mapped table
(`vlm_grounding.data.concor.shared_tables`); both reach the wrapped dataset, including a base dataset
behind an augmentation.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

logger = logging.getLogger(__name__)


def row_has_annotations(row: dict) -> bool:
    """Whether an annotation row lists at least one segment, instance or text span.

    The first of the entries `segment_infos`, `instances` and `seg_char_spans` that the
    row has decides; a row with none of them is kept.
    """
    if "segment_infos" in row:
        return len(row["segment_infos"]) > 0
    if "instances" in row:
        return len(row["instances"]) > 0
    if "seg_char_spans" in row:
        return len(row["seg_char_spans"]) > 0
    return True


class SourceDataset:
    """A dataset without its empty rows.

    Args:
        dataset: a dataset object (see the module docstring). Its `data` is filtered in place.
        has_annotations: predicate of the rows to keep.
    """

    def __init__(self, dataset, has_annotations: Callable[[dict], bool] = row_has_annotations):
        self.dataset = dataset
        self.name = dataset.name
        self.has_objects = bool(dataset.has_objects)
        self.has_actions = bool(dataset.has_actions)
        self.allow_zero_instances = bool(dataset.allow_zero_instances)

        num_rows = len(dataset.data)
        dataset.data = [row for row in dataset.data if has_annotations(row)]
        num_dropped = num_rows - len(dataset.data)
        if num_dropped > 0:
            logger.info(
                "[%s] dropped %d rows without annotation (%d -> %d)",
                self.name,
                num_dropped,
                num_rows,
                len(dataset.data),
            )

    @property
    def data(self):
        """The rows of the wrapped dataset."""
        return self.dataset.data

    @data.setter
    def data(self, rows) -> None:
        self.dataset.data = rows

    def __len__(self) -> int:
        return len(self.dataset.data)

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`; `rng` drives every random choice of the sample."""
        return self.dataset.get(index, rng)


__all__ = ["SourceDataset", "row_has_annotations"]
