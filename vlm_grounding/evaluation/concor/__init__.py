# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Scoring of predicted correspondences against a benchmark.

* `ground_truth`: ground-truth correspondences of a dataset sample;
* `metrics`: matching and the six metrics of one sample;
* `evaluators`: per-benchmark accumulation for images, videos and actions.

The predictions come from `vlm_grounding.models.shared.hf.processing_concor`, which decodes the logits of one sample
into correspondences for inference and evaluation alike.
"""

from vlm_grounding.evaluation.concor.evaluators import (
    ActionEvaluator,
    CorrespondenceEvaluator,
    ImageEvaluator,
    VideoEvaluator,
)
from vlm_grounding.evaluation.concor.ground_truth import (
    action_ground_truth,
    category_list_text,
    category_list_text_spans,
    decode_mask,
    image_ground_truth,
    video_ground_truth,
)
from vlm_grounding.evaluation.concor.metrics import (
    ACTION_METRICS,
    OBJECT_METRICS,
    action_correspondence_metrics,
    correspondence_metrics,
    merge_benchmarks,
)

__all__ = [
    "ACTION_METRICS",
    "OBJECT_METRICS",
    "ActionEvaluator",
    "CorrespondenceEvaluator",
    "ImageEvaluator",
    "VideoEvaluator",
    "action_correspondence_metrics",
    "action_ground_truth",
    "category_list_text",
    "category_list_text_spans",
    "correspondence_metrics",
    "decode_mask",
    "image_ground_truth",
    "merge_benchmarks",
    "video_ground_truth",
]
