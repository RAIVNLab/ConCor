# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Datasets: annotation tables and the rule that turns a row into a sample.

registry             dataset names -> dataset objects (`build_dataset`)
base                 `GroundingDataset` and the sample format
image_caption        images with captions or referring expressions
image_category       images with category lists
image_augmentation   collage, crop and flip of image category samples
video_caption        videos with captions: objects and actions, or actions only
video_category       videos with category lists
video_augmentation   collage, crop and flip of video category samples
category_text        the text of a category list
"""

from vlm_grounding.data.concor.datasets.base import GroundingDataset
from vlm_grounding.data.concor.datasets.registry import (
    SOURCES,
    build_dataset,
    dataset_names,
    is_video_dataset,
    parse_dataset_name,
)

__all__ = ["SOURCES", "GroundingDataset", "build_dataset", "dataset_names", "is_video_dataset", "parse_dataset_name"]
