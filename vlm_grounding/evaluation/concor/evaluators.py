# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Evaluators of object correspondences in images and videos and of action correspondences.

    evaluator = ImageEvaluator()
    for sample in benchmark:
        predictions = image_correspondences(...)           # vlm_grounding.models.shared.hf.processing_concor
        evaluator.update(predictions, image_ground_truth(sample, image_size))
    results = evaluator.compute()                           # six metrics + sample counts

Every sample with ground truth is scored on its own (see `vlm_grounding.evaluation.concor.metrics`) and
the metrics are averaged over these samples. Samples without ground truth are counted but
not scored. The ground-truth records are described in `vlm_grounding.evaluation.concor.ground_truth`.
"""

from __future__ import annotations

from typing import Dict, Hashable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from vlm_grounding.evaluation.concor.ground_truth import decode_mask
from vlm_grounding.evaluation.concor.metrics import (
    ACTION_METRICS,
    OBJECT_METRICS,
    average_metrics,
    correspondence_metrics_from_iou,
)
from vlm_grounding.models.shared.hf.processing_concor import (
    iou_from_intersections,
    mask_areas,
    mask_intersections,
    mask_iou_matrix,
    span_iou_matrix,
    trim_text_spans,
)

# Dense boolean mask values held at once, per side, while the masks of a sample are compared.
_MAX_CHUNK_VALUES = 1 << 30


class CorrespondenceEvaluator:
    """Accumulates the per-sample metrics of one benchmark.

    Args:
        iou_threshold: lowest IoU of a correct correspondence (the paper uses 0.5).
        device: device on which mask intersections are counted. Default: the device of the
            predicted masks (the CPU for arrays). The metrics do not depend on it.
    """

    metric_names: Tuple[str, ...] = OBJECT_METRICS

    def __init__(self, iou_threshold: float = 0.5, device: Optional[Union[str, torch.device]] = None):
        self.iou_threshold = iou_threshold
        self.device = None if device is None else torch.device(device)
        self.num_samples_without_ground_truth = 0
        self._sample_metrics: List[Dict[str, float]] = []
        self._sample_ids: List[Optional[Hashable]] = []

    @property
    def num_samples(self) -> int:
        """Number of scored samples."""
        return len(self._sample_metrics)

    def update_from_iou(
        self, span_iou: np.ndarray, mask_iou: np.ndarray, sample_id: Optional[Hashable] = None
    ) -> Dict[str, float]:
        """Score one sample from its `(num_ground_truths, num_predictions)` IoU matrices.

        Returns the metrics of the sample.
        """
        metrics = correspondence_metrics_from_iou(span_iou, mask_iou, self.iou_threshold, self.metric_names)
        self._sample_metrics.append(metrics)
        self._sample_ids.append(sample_id)
        return metrics

    def merge(self, other: "CorrespondenceEvaluator") -> None:
        """Add the samples of another evaluator of the same benchmark (e.g. of another process)."""
        self._sample_metrics.extend(other._sample_metrics)
        self._sample_ids.extend(other._sample_ids)
        self.num_samples_without_ground_truth += other.num_samples_without_ground_truth

    def compute(self) -> Dict[str, float]:
        """Metrics averaged over the scored samples, with the sample counts.

        The samples are summed in the order of their `sample_id` when every sample has
        one, otherwise in the order they were added, so that the result does not depend on
        how the samples were distributed over processes.
        """
        metrics = self._sample_metrics
        if metrics and all(sample_id is not None for sample_id in self._sample_ids):
            order = sorted(range(len(metrics)), key=lambda index: self._sample_ids[index])
            metrics = [metrics[index] for index in order]
        results = average_metrics(metrics)
        for name in self.metric_names:
            results.setdefault(name, float("nan"))
        results["num_samples_without_ground_truth"] = self.num_samples_without_ground_truth
        return results

    def _count_overlaps(
        self, ground_truth_masks: "_GroundTruthMasks", predicted_masks: Sequence
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact pixel counts of the masks of one sample, decoded and compared in chunks.

        Returns:
            `(intersections, ground_truth_areas, predicted_areas)`, int64 arrays of shapes
            `(num_ground_truths, num_predictions)`, `(num_ground_truths,)`, `(num_predictions,)`.
        """
        num_ground_truths, num_predictions = len(ground_truth_masks), len(predicted_masks)
        intersections = np.zeros((num_ground_truths, num_predictions), dtype=np.int64)
        ground_truth_areas = np.zeros(num_ground_truths, dtype=np.int64)
        predicted_areas = np.zeros(num_predictions, dtype=np.int64)
        device = self.device
        if device is None:
            on_device = num_predictions > 0 and torch.is_tensor(predicted_masks[0])
            device = predicted_masks[0].device if on_device else torch.device("cpu")
        step = max(1, _MAX_CHUNK_VALUES // max(ground_truth_masks.num_values, 1))
        for first, masks in ground_truth_masks.chunks(step):
            masks = torch.from_numpy(masks).to(device)
            rows = slice(first, first + masks.shape[0])
            ground_truth_areas[rows] = mask_areas(masks)
            for start in range(0, num_predictions, step):
                columns = slice(start, start + step)
                predicted = _stack_masks(predicted_masks[columns], device)
                intersections[rows, columns] = mask_intersections(masks, predicted)
                if first == 0:
                    predicted_areas[columns] = mask_areas(predicted)
        return intersections, ground_truth_areas, predicted_areas


class ImageEvaluator(CorrespondenceEvaluator):
    """Object correspondences in images: `JointF1`, `MaskF1`, `TextF1`, `mJS`, `mMaskIoU`, `mSpanIoU`."""

    def update(
        self, predictions: Sequence[Mapping], ground_truth: Mapping, sample_id: Optional[Hashable] = None
    ) -> Optional[Dict[str, float]]:
        """Score the predicted correspondences of one image.

        Args:
            predictions: output of `image_correspondences`: dicts with `text_spans` and
                `mask` (bool `(height, width)` at the original size, array or tensor).
            ground_truth: object ground truth of the image (`image_ground_truth`).
            sample_id: sortable identifier of the sample, e.g. its dataset index.

        Returns:
            The metrics of the image, or None when it has no ground truth (not scored).
        """
        objects = ground_truth["objects"]
        if not objects:
            self.num_samples_without_ground_truth += 1
            return None
        text = ground_truth["text"]
        size = (int(ground_truth["size"][0]), int(ground_truth["size"][1]))
        predictions = _in_bridge_order(predictions)
        span_iou = span_iou_matrix(
            [trim_text_spans(correspondence["text_spans"], text) for correspondence in objects],
            [trim_text_spans(prediction["text_spans"], text) for prediction in predictions],
        )
        mask_iou = np.zeros(span_iou.shape, dtype=np.float64)
        if predictions:
            predicted_masks = [prediction["mask"] for prediction in predictions]
            _check_mask_shape(predicted_masks, size)
            masks = _GroundTruthMasks([[correspondence["mask"]] for correspondence in objects], size)
            mask_iou = iou_from_intersections(*self._count_overlaps(masks, predicted_masks))
        return self.update_from_iou(span_iou, mask_iou, sample_id)


class VideoEvaluator(CorrespondenceEvaluator):
    """Object correspondences in videos: the metrics of `ImageEvaluator` with mask tubes.

    The mask IoU of two correspondences is the IoU of their masks over all evaluated frames.
    """

    def update(
        self, predictions: Sequence[Mapping], ground_truth: Mapping, sample_id: Optional[Hashable] = None
    ) -> Optional[Dict[str, float]]:
        """Score the predicted correspondences of one video.

        Ground-truth objects without any pixel on the evaluated frames are left out; a
        video without any other ground truth is not scored.

        Args:
            predictions: output of `video_correspondences`: dicts with `text_spans` and
                `mask` (bool `(T, height, width)` over the evaluated frames, original size).
            ground_truth: object ground truth of the video (`video_ground_truth`).
            sample_id: sortable identifier of the sample, e.g. its dataset index.

        Returns:
            The metrics of the video, or None when it is not scored.
        """
        text = ground_truth["text"]
        size = (int(ground_truth["size"][0]), int(ground_truth["size"][1]))
        num_frames = len(ground_truth["frame_indices"])
        objects = ground_truth["objects"]
        if any(len(correspondence["masks"]) != num_frames for correspondence in objects):
            raise ValueError(f"Every ground-truth object needs one mask per evaluated frame ({num_frames})")
        predictions = _in_bridge_order(predictions)
        predicted_masks = [prediction["mask"] for prediction in predictions]
        _check_mask_shape(predicted_masks, (num_frames, *size))
        masks = _GroundTruthMasks([correspondence["masks"] for correspondence in objects], size, resize=True)
        intersections, areas, predicted_areas = self._count_overlaps(masks, predicted_masks)
        visible = np.flatnonzero(areas > 0)
        if len(visible) == 0:
            self.num_samples_without_ground_truth += 1
            return None
        span_iou = span_iou_matrix(
            [trim_text_spans(objects[index]["text_spans"], text) for index in visible.tolist()],
            [trim_text_spans(prediction["text_spans"], text) for prediction in predictions],
        )
        mask_iou = iou_from_intersections(intersections[visible], areas[visible], predicted_areas)
        return self.update_from_iou(span_iou, mask_iou, sample_id)


class ActionEvaluator(CorrespondenceEvaluator):
    """Action correspondences: `JointF1`, `TemporalF1`, `TextF1`, `mJS`, `mTemporalIoU`, `mSpanIoU`.

    The temporal IoU is the IoU of the temporal masks over the evaluated frames.
    """

    metric_names = ACTION_METRICS

    def update(
        self, predictions: Sequence[Mapping], ground_truth: Optional[Mapping], sample_id: Optional[Hashable] = None
    ) -> Optional[Dict[str, float]]:
        """Score the predicted actions of one video.

        Ground-truth actions without any evaluated frame are left out; a video without any
        other ground-truth action is not scored.

        Args:
            predictions: output of `action_correspondences`: dicts with `text_spans` and
                `frames` (bool `(T,)` over the evaluated frames).
            ground_truth: action ground truth of the video (`action_ground_truth`); None
                for a video without action annotation, which is ignored.
            sample_id: sortable identifier of the sample, e.g. its dataset index.

        Returns:
            The metrics of the video, or None when it is not scored.
        """
        if ground_truth is None:
            return None
        text = ground_truth["text"]
        actions = [action for action in ground_truth["actions"] if np.any(action["frames"])]
        if not actions:
            self.num_samples_without_ground_truth += 1
            return None
        span_iou = span_iou_matrix(
            [trim_text_spans(action["text_spans"], text) for action in actions],
            [trim_text_spans(prediction["text_spans"], text) for prediction in predictions],
        )
        temporal_iou = np.zeros(span_iou.shape, dtype=np.float64)
        if len(predictions):
            temporal_iou = mask_iou_matrix(
                np.stack([np.asarray(action["frames"], dtype=bool) for action in actions]),
                np.stack([np.asarray(prediction["frames"], dtype=bool) for prediction in predictions]),
            )
        return self.update_from_iou(span_iou, temporal_iou, sample_id)


class _GroundTruthMasks:
    """Ground-truth masks of one sample, decoded while they are compared.

    Args:
        segmentations: per object, the list of its masks: one for an image, one per
            evaluated frame for a video (None = no mask on that frame).
        size: `(height, width)` of the decoded masks.
        resize: resize masks stored at another size instead of raising an error.
    """

    def __init__(self, segmentations: Sequence[Sequence], size: Tuple[int, int], resize: bool = False):
        self.segmentations = list(segmentations)
        self.size = size
        self.resize = resize

    def __len__(self) -> int:
        return len(self.segmentations)

    @property
    def num_values(self) -> int:
        """Number of mask values of one object."""
        num_masks = len(self.segmentations[0]) if self.segmentations else 0
        return num_masks * self.size[0] * self.size[1]

    def chunks(self, step: int) -> Iterator[Tuple[int, np.ndarray]]:
        """`(first object, boolean masks (n, num_masks, height, width))` for consecutive groups of objects."""
        for first in range(0, len(self), step):
            yield (
                first,
                np.stack(
                    [
                        np.stack([decode_mask(mask, self.size, self.resize) for mask in masks])
                        for masks in self.segmentations[first : first + step]
                    ]
                ),
            )


def _stack_masks(masks: Sequence, device: torch.device) -> torch.Tensor:
    """Boolean tensor `(n, ...)` on `device` of `n` masks given as arrays or tensors."""
    if torch.is_tensor(masks[0]):
        return torch.stack([mask.to(device) for mask in masks])
    return torch.from_numpy(np.stack([np.asarray(mask, dtype=bool) for mask in masks])).to(device)


def _check_mask_shape(masks: Sequence, shape: Tuple[int, ...]) -> None:
    for mask in masks:
        if tuple(mask.shape) != tuple(shape):
            raise ValueError(f"Predicted mask of shape {tuple(mask.shape)}, expected {tuple(shape)}")


def _in_bridge_order(predictions: Sequence[Mapping]) -> List[Mapping]:
    """Predictions by increasing bridge index (the order in which they are matched)."""
    predictions = list(predictions)
    if all("bridge_index" in prediction for prediction in predictions):
        predictions.sort(key=lambda prediction: prediction["bridge_index"])
    return predictions


__all__ = ["ActionEvaluator", "CorrespondenceEvaluator", "ImageEvaluator", "VideoEvaluator"]
