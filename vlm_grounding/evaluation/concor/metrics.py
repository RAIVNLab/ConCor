# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Correspondence metrics.

A *correspondence* pairs a text mask (a set of character spans of the input text) with a
visual mask: an instance mask in an image, a mask tube over the frames of a video, or, for
an action, a temporal mask (a set of frames). The predicted correspondences of one sample
are compared with the ground-truth ones through two IoU matrices, the span IoU and the mask
IoU, and matched one-to-one with the Hungarian algorithm three times:

* on the span IoU     -> `TextF1`, `mSpanIoU`;
* on the mask IoU     -> `MaskF1`, `mMaskIoU` (`TemporalF1`, `mTemporalIoU` for actions);
* on the joint score `sqrt(span IoU * mask IoU)` -> `JointF1`, `mJS`.

A matched pair is correct when its IoU reaches the IoU threshold (0.5); a joint pair needs
both IoUs to reach it. F1 is computed per sample from the correct pairs, the predictions
and the ground truths. `mSpanIoU`, `mMaskIoU` and `mJS` are the sums of the matched scores
divided by the number of ground truths. Every metric is then averaged over the samples.

The span IoU and the mask IoU themselves are the ones the decoding uses for its duplicate
suppression (`vlm_grounding.models.shared.hf.processing_concor`). All counts are exact integers and all IoUs are
float64, so the metrics do not depend on the device that holds the masks.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from vlm_grounding.models.shared.hf.processing_concor import Masks, Span, mask_iou_matrix, span_iou_matrix

OBJECT_METRICS: Tuple[str, ...] = ("JointF1", "MaskF1", "TextF1", "mJS", "mMaskIoU", "mSpanIoU")
ACTION_METRICS: Tuple[str, ...] = ("JointF1", "TemporalF1", "TextF1", "mJS", "mTemporalIoU", "mSpanIoU")


# ── matching and per-sample metrics ──────────────────────────────────────────


def hungarian_match(similarity: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One-to-one matching that maximizes the total similarity.

    Args:
        similarity: `(num_ground_truths, num_predictions)`.

    Returns:
        `(rows, columns)`: the matched ground-truth and prediction indices, rows ascending.
        `min(num_ground_truths, num_predictions)` pairs are matched, whatever their similarity.
    """
    if similarity.shape[0] == 0 or similarity.shape[1] == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    return linear_sum_assignment(-similarity)


def f1_score(num_correct: int, num_predictions: int, num_ground_truths: int) -> float:
    """F1 of `num_correct` matched pairs among the predictions and the ground truths."""
    precision = num_correct / num_predictions if num_predictions > 0 else 0.0
    recall = num_correct / num_ground_truths if num_ground_truths > 0 else 0.0
    if precision + recall > 0:
        return 2 * precision * recall / (precision + recall)
    return 0.0


def _matched_sum(scores: np.ndarray, rows: np.ndarray, columns: np.ndarray) -> float:
    """Sum of the matched scores, added in ground-truth order."""
    total = 0.0
    for value in scores[rows, columns].tolist():
        total += value
    return total


def correspondence_metrics_from_iou(
    span_iou: np.ndarray,
    mask_iou: np.ndarray,
    iou_threshold: float = 0.5,
    metric_names: Sequence[str] = OBJECT_METRICS,
) -> Dict[str, float]:
    """The six correspondence metrics of one sample from its two IoU matrices.

    Args:
        span_iou: `(num_ground_truths, num_predictions)` text-span IoU.
        mask_iou: `(num_ground_truths, num_predictions)` IoU of the visual masks (temporal
            masks for actions).
        iou_threshold: lowest IoU of a correct pair.
        metric_names: keys of the result, in the order joint F1, mask F1, text F1, mean
            joint score, mean mask IoU, mean span IoU (`OBJECT_METRICS` or `ACTION_METRICS`).

    Returns:
        `{name: value}` with values in [0, 1]. Without predictions every metric is 0.
    """
    if span_iou.shape != mask_iou.shape:
        raise ValueError(f"IoU matrices have shapes {span_iou.shape} and {mask_iou.shape}")
    num_ground_truths, num_predictions = span_iou.shape
    if num_ground_truths == 0:
        raise ValueError("A sample without ground truth cannot be scored")

    rows, columns = hungarian_match(span_iou)
    num_correct = int(np.count_nonzero(span_iou[rows, columns] >= iou_threshold))
    text_f1 = f1_score(num_correct, num_predictions, num_ground_truths)
    mean_span_iou = _matched_sum(span_iou, rows, columns) / num_ground_truths

    joint_f1 = mask_f1 = mean_joint_score = mean_mask_iou = 0.0
    if num_predictions > 0:
        rows, columns = hungarian_match(mask_iou)
        num_correct = int(np.count_nonzero(mask_iou[rows, columns] >= iou_threshold))
        mask_f1 = f1_score(num_correct, num_predictions, num_ground_truths)
        mean_mask_iou = _matched_sum(mask_iou, rows, columns) / num_ground_truths

        joint_score = np.sqrt(span_iou * mask_iou)
        rows, columns = hungarian_match(joint_score)
        correct = (span_iou[rows, columns] >= iou_threshold) & (mask_iou[rows, columns] >= iou_threshold)
        joint_f1 = f1_score(int(np.count_nonzero(correct)), num_predictions, num_ground_truths)
        mean_joint_score = _matched_sum(joint_score, rows, columns) / num_ground_truths

    values = (joint_f1, mask_f1, text_f1, mean_joint_score, mean_mask_iou, mean_span_iou)
    return {name: float(value) for name, value in zip(metric_names, values)}


def correspondence_metrics(
    ground_truth_spans: Sequence[Sequence[Span]],
    predicted_spans: Sequence[Sequence[Span]],
    ground_truth_masks: Masks,
    predicted_masks: Masks,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Object metrics of one sample: `JointF1`, `MaskF1`, `TextF1`, `mJS`, `mMaskIoU`, `mSpanIoU`.

    Args:
        ground_truth_spans / predicted_spans: one text mask (list of `[start, end)` spans,
            already trimmed) per ground-truth / predicted correspondence.
        ground_truth_masks / predicted_masks: the matching boolean masks, `(n, H, W)` for
            an image or `(n, T, H, W)` for a video.
    """
    mask_iou = np.zeros((len(ground_truth_spans), len(predicted_spans)), dtype=np.float64)
    if mask_iou.size:
        mask_iou = mask_iou_matrix(ground_truth_masks, predicted_masks)
    return correspondence_metrics_from_iou(
        span_iou_matrix(ground_truth_spans, predicted_spans), mask_iou, iou_threshold, OBJECT_METRICS
    )


def action_correspondence_metrics(
    ground_truth_spans: Sequence[Sequence[Span]],
    predicted_spans: Sequence[Sequence[Span]],
    ground_truth_frames: Masks,
    predicted_frames: Masks,
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Action metrics of one sample: `JointF1`, `TemporalF1`, `TextF1`, `mJS`, `mTemporalIoU`, `mSpanIoU`.

    Same as `correspondence_metrics` with temporal masks, boolean `(n, T)` over the
    evaluated frames, in place of instance masks.
    """
    temporal_iou = np.zeros((len(ground_truth_spans), len(predicted_spans)), dtype=np.float64)
    if temporal_iou.size:
        temporal_iou = mask_iou_matrix(ground_truth_frames, predicted_frames)
    return correspondence_metrics_from_iou(
        span_iou_matrix(ground_truth_spans, predicted_spans), temporal_iou, iou_threshold, ACTION_METRICS
    )


# ── aggregation ──────────────────────────────────────────────────────────────


def average_metrics(per_sample: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Mean of every metric over the samples, summed in the given order.

    Returns the metrics and `num_samples`; the metrics are NaN when there is no sample.
    """
    totals: Dict[str, float] = {}
    for metrics in per_sample:
        for name, value in metrics.items():
            totals[name] = totals.get(name, 0.0) + value
    num_samples = len(per_sample)
    averaged = {name: (total / num_samples if num_samples else float("nan")) for name, total in totals.items()}
    averaged["num_samples"] = num_samples
    return averaged


def merge_benchmarks(results: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Metrics of the union of several benchmarks from their separate results.

    Every metric is a mean over samples, so its value on the union is the mean of the
    per-benchmark values weighted by `num_samples` (GroundedRef-Video = ReVOS + Ref-YT-VOS).
    Entries whose name starts with `num_` are counts and are summed.
    """
    if not results:
        raise ValueError("No benchmark to merge")
    num_samples = sum(result["num_samples"] for result in results)
    merged: Dict[str, float] = {}
    for name in results[0]:
        if name.startswith("num_"):
            merged[name] = sum(result[name] for result in results)
        elif num_samples:
            merged[name] = sum(result["num_samples"] * result[name] for result in results) / num_samples
        else:
            merged[name] = float("nan")
    return merged


__all__ = [
    "ACTION_METRICS",
    "OBJECT_METRICS",
    "action_correspondence_metrics",
    "average_metrics",
    "correspondence_metrics",
    "correspondence_metrics_from_iou",
    "f1_score",
    "hungarian_match",
    "merge_benchmarks",
]
