# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Base class and helpers shared by all dataset classes.

A dataset is a table of annotation rows read from one released parquet file, together with
a rule that turns a row into a *sample*: the text to ground, the media to read and the
ground-truth correspondences. Media files are not part of the release; a dataset resolves
them under a user-provided media root.

Sample format (returned by `get`):

    image sample   {"image": path or PIL image, "text": str,
                    "instances": [{"segmentation": COCO RLE or polygons, ...}],
                    "text_spans": [[(start, end), ...] per instance], "metadata": {...}}
    video sample   {"video": {"frames_dir", "frame_names", "num_frames", "fps", "height", "width"},
                    "text": str,
                    "instances": [{"segmentations": [RLE or None per frame], ...}],
                    "text_spans": [...],
                    "actions": None or [{"text_spans": [...], "frame_spans": [(first, last), ...]}],
                    "metadata": {...}}

Character spans are `[start, end)` into the text. Frame spans are inclusive positions in the
frame list. `actions is None` means that the sample carries no action annotation, while an
empty list means that it is annotated and contains no action.
"""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

import numpy as np
import pyarrow.parquet as pq


def read_annotation_rows(annotation_file: str, columns: Optional[Sequence[str]] = None) -> List[dict]:
    """Rows of a released annotation file as dicts, in file order."""
    if not os.path.isfile(annotation_file):
        raise FileNotFoundError(
            f"Annotation file not found: {annotation_file}. Download the ConCor data and set "
            "`annotations` in the data paths YAML (see docs/DATA.md)."
        )
    table = pq.read_table(annotation_file, columns=list(columns) if columns is not None else None)
    return table.to_pylist()


def resolve_media_path(media_root: str, key: str) -> str:
    """Absolute path of a media file or folder given its key relative to the media root."""
    return os.path.join(media_root, key)


class GroundingDataset:
    """A table of annotation rows; `get` turns one row into a sample.

    Attributes:
        name: dataset name, as used in mixture and evaluation configs.
        split: `"train"` or `"validation"`.
        data: the rows. The training stream indexes them, filters and caps them, and may
            replace the list by a memory-mapped table shared by all processes of a node.
        has_objects: False for sets without object annotation (action-only videos); their
            samples receive no object losses.
        has_actions: True for sets with action annotation.
        allow_zero_instances: whether a sample without any object is a valid training sample.
    """

    has_objects: bool = True
    has_actions: bool = False
    allow_zero_instances: bool = False

    def __init__(self, name: str, split: str = "train"):
        self.name = name
        self.split = split
        self.data: List[dict] = []

    def __len__(self) -> int:
        return len(self.data)

    def get(self, index: int, rng: np.random.RandomState) -> dict:
        """The sample of row `index`. `rng` drives every random choice of the sample."""
        raise NotImplementedError


__all__ = ["GroundingDataset", "read_annotation_rows", "resolve_media_path"]
