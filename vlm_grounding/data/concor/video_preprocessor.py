# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training examples of video samples: model inputs and labels.

The model inputs come from the video input processor of the checkpoint's processor
(`vlm_grounding.models.shared.hf.processing_concor.VideoInputProcessor`), which samples the frames of the clip. All
labels live on the sampled frames: an instance has one mask per sampled frame, and an action
has one temporal label per sampled frame.

`VideoPreprocessor` produces the example described in `vlm_grounding.data.concor.image_preprocessor`.
An instance that is visible on no sampled frame is dropped. For a model with action bridge
tokens the example has, for `n_a` action units (`vlm_grounding.data.concor.actions`) and `T` frames:

    num_actions               n_a
    action_assignment         (n_a,) int64 action token of every unit
    action_text_mask_labels   (n_a, N_text) float32 of 0 / 1
    action_temporal_labels    (n_a, T) float32 of 0 / 1

`has_actions` tells whether the sample is annotated with actions at all. A sample without
action annotation (`sample["actions"] is None`) has no unit and must not train the action
tokens, whereas an annotated sample without any action is a negative for all of them. A
sample with more units than action tokens keeps the units that the assignment matched.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from vlm_grounding.data.concor.actions import ActionUnits, action_token_intervals, build_action_units
from vlm_grounding.data.concor.assignment import (
    ACTION_ASSIGNMENT_MODES,
    PRESENCE_IOU_CANDIDATE_THRESHOLD,
    compute_chronological_assignment,
    compute_multiscale_grid_assignment,
    compute_temporal_multiscale_assignment,
    keep_assigned_instances,
    order_level_copies,
)
from vlm_grounding.data.concor.frames import compose_masklet_frames
from vlm_grounding.data.concor.image_preprocessor import ImagePreprocessor, check_bridge_grid
from vlm_grounding.data.concor.masks import cell_occupancy, decode_masklet_frames, reading_order, resize_frame_masks
from vlm_grounding.data.concor.text_masks import build_text_mask_labels
from vlm_grounding.models.shared.hf.processing_concor import VideoInputProcessor


def _first_span_starts(text_spans: Sequence[Sequence[Sequence[int]]]) -> List[float]:
    """First character of the text spans of every action unit (infinity without spans)."""
    return [min((start for start, _ in spans), default=np.inf) for spans in text_spans]


class VideoPreprocessor:
    """Turns a video sample into a training example.

    Args:
        inputs: the video input processor of the model, which samples the frames,
            tokenizes the text, resizes the frames and lays out the sequence.
        bridge_grid_levels: multi-scale grid of the object bridge tokens.
        action_temporal_levels, action_level_copies: temporal layout of the action tokens
            (`ConCorConfig`); `action_level_copies=None` is one token per position.
        action_token_unit: `"action"` or `"segment"` (`vlm_grounding.data.concor.actions`).
        action_assignment: `"temporal_multiscale"` or `"chronological"`
            (`vlm_grounding.data.concor.assignment`).
        presence_iou_candidates: also emit `presence_iou_candidates`, the IoU candidate
            tokens that the `presence_iou` head trains on.
    """

    def __init__(
        self,
        inputs: VideoInputProcessor,
        bridge_grid_levels: Sequence[int],
        action_temporal_levels: Optional[Sequence[int]] = None,
        action_level_copies: Optional[Sequence[int]] = None,
        action_token_unit: str = "action",
        action_assignment: str = "temporal_multiscale",
        presence_iou_candidates: bool = False,
    ):
        self.inputs = inputs
        self.bridge_grid_levels = [int(level) for level in bridge_grid_levels]
        self.num_bridge_tokens = len(inputs.bridge_token_ids)
        check_bridge_grid(self.bridge_grid_levels, self.num_bridge_tokens)

        self.action_token_ids = inputs.action_token_ids
        self.action_temporal_levels = list(action_temporal_levels) if action_temporal_levels else None
        self.action_level_copies = list(action_level_copies) if action_level_copies else None
        self.action_token_unit = action_token_unit
        if action_assignment not in ACTION_ASSIGNMENT_MODES:
            raise ValueError(f"action_assignment must be one of {ACTION_ASSIGNMENT_MODES}, got {action_assignment!r}")
        self.action_assignment = action_assignment
        if self.action_token_ids is not None:
            if self.action_temporal_levels is None:
                raise ValueError("action_token_ids requires action_temporal_levels")
            num_tokens = len(action_token_intervals(self.action_temporal_levels, self.action_level_copies))
            if num_tokens != len(self.action_token_ids):
                raise ValueError(
                    f"{len(self.action_token_ids)} action token ids were given, but action_temporal_levels="
                    f"{self.action_temporal_levels} with action_level_copies={self.action_level_copies} "
                    f"define {num_tokens} action tokens."
                )
        self.presence_iou_candidates = bool(presence_iou_candidates)

    def __call__(self, sample: dict, rng: Optional[np.random.RandomState] = None) -> dict:
        """Preprocess one video sample.

        Args:
            sample: `{"video": {...}, "text": str, "instances": [{"segmentations": [...]}],
                "text_spans": [...], "actions": None or [{"text_spans", "frame_spans"}]}`. The
                `video` dict gives `num_frames`, `fps`, `height`, `width` and the frame source
                (`vlm_grounding.models.shared.hf.processing_concor.load_frames`, `vlm_grounding.data.concor.frames`).
            rng: random state of the sample (random temporal window).

        Returns:
            The example described in the module docstring.
        """
        video = sample["video"]
        instances = sample.get("instances", [])
        text_spans = sample.get("text_spans", [])
        example = self.inputs(video, sample.get("text", ""), rng)

        patch_size, merge_size = self.inputs.patch_size, self.inputs.merge_size
        frame_positions = example["sampled_frame_indices"]
        num_sampled_frames = len(frame_positions)
        height, width = example["original_size"]
        grid_height, grid_width = int(example["video_grid_thw"][1]), int(example["video_grid_thw"][2])
        token_grid_height = grid_height // merge_size
        token_grid_width = grid_width // merge_size
        resized_height = grid_height * patch_size
        resized_width = grid_width * patch_size

        # Masks of the sampled frames at the processed resolution, in reading order. An
        # instance that is visible on no sampled frame is dropped.
        composite = video.get("composite")
        if composite is not None:
            frame_masks = compose_masklet_frames(composite, instances, frame_positions, resized_height, resized_width)
        else:
            frame_masks = decode_masklet_frames(instances, frame_positions, height, width)
        resized_masks = resize_frame_masks(frame_masks, resized_height, resized_width)
        occupancy = cell_occupancy(resized_masks, patch_size * merge_size)
        instance_indices = reading_order(occupancy)
        occupancy = occupancy[instance_indices]
        visible = occupancy.sum(axis=1) > 1e-8
        occupancy = occupancy[visible]
        instance_indices = instance_indices[visible]
        gt_masks = resized_masks[instance_indices]
        num_instances = occupancy.shape[0]

        bridge_assignment, candidates = compute_multiscale_grid_assignment(
            occupancy,
            self.bridge_grid_levels,
            token_grid_height,
            token_grid_width,
            num_frames=num_sampled_frames,
            candidate_iou_threshold=PRESENCE_IOU_CANDIDATE_THRESHOLD if self.presence_iou_candidates else None,
        )
        if num_instances > self.num_bridge_tokens:
            kept, bridge_assignment, candidates = keep_assigned_instances(bridge_assignment, candidates)
            instance_indices = instance_indices[kept]
            gt_masks = gt_masks[kept]
            num_instances = len(kept)

        text_token_char_offsets = example["text_token_char_offsets"]
        num_text_tokens = len(text_token_char_offsets)
        if num_text_tokens and text_spans:
            text_mask_labels = build_text_mask_labels(text_token_char_offsets, text_spans, instance_indices)
        else:
            text_mask_labels = np.zeros((0, num_text_tokens), dtype=np.float32)

        actions = sample.get("actions")
        example.update(
            num_instances=num_instances,
            instance_indices=instance_indices,
            gt_masks=gt_masks,
            mask_size=(resized_height, resized_width),
            bridge_assignment=bridge_assignment,
            text_mask_labels=text_mask_labels,
            has_actions=actions is not None,
        )
        if candidates is not None:
            example["presence_iou_candidates"] = candidates

        if self.action_token_ids is not None:
            units, action_assignment, action_text_mask_labels = self._build_action_labels(
                actions or [], frame_positions, text_token_char_offsets
            )
            example.update(
                num_actions=len(action_assignment),
                action_assignment=action_assignment,
                action_text_mask_labels=action_text_mask_labels,
                action_temporal_labels=units.temporal_labels,
            )
        return example

    def _build_action_labels(
        self,
        actions: Sequence[dict],
        frame_positions: np.ndarray,
        text_token_char_offsets: Sequence[Tuple[int, int]],
    ) -> Tuple[ActionUnits, np.ndarray, np.ndarray]:
        """Action units of a sample, their action tokens and their text-mask labels.

        A sample with more units than action tokens keeps the units that received a token.

        Returns:
            `(units, action_assignment (n_a,) int64, action_text_mask_labels (n_a, N_text) float32)`.
        """
        num_tokens = len(self.action_token_ids)
        chronological = self.action_assignment == "chronological"
        units = build_action_units(actions, frame_positions, self.action_token_unit)
        num_units = len(units.action_indices)

        if chronological:
            action_assignment = np.zeros(num_units, dtype=np.int64)
            if num_units > num_tokens:
                # Over capacity the latest units are the ones left out.
                sort_keys = np.stack(
                    [units.first_frames, _first_span_starts(units.text_spans), np.arange(num_units)], axis=1
                )
                action_assignment = compute_chronological_assignment(sort_keys, num_tokens)
        else:
            action_assignment = compute_temporal_multiscale_assignment(
                units.temporal_labels, self.action_temporal_levels, self.action_level_copies
            )
        if num_units > num_tokens:
            kept = np.where(action_assignment >= 0)[0]
            units = units.select(kept)
            action_assignment = action_assignment[kept]
            num_units = len(kept)

        # Every unit grounds the text spans of its action.
        action_text_mask_labels = build_text_mask_labels(
            text_token_char_offsets, units.text_spans, np.arange(num_units)
        )

        if num_units > 0:
            # Order of the units that share a position (or of all units, for the chronological
            # assignment): first positive sampled frame, then first text token, then first
            # character of the text spans, then unit order.
            positive = action_text_mask_labels > 0
            if positive.shape[1]:
                first_text_tokens = np.where(positive.any(axis=1), positive.argmax(axis=1), np.inf)
            else:
                first_text_tokens = np.full(num_units, np.inf)
            sort_keys = np.stack(
                [units.first_frames, first_text_tokens, _first_span_starts(units.text_spans), np.arange(num_units)],
                axis=1,
            )
            if chronological:
                action_assignment = compute_chronological_assignment(sort_keys, num_tokens)
            else:
                action_assignment = order_level_copies(
                    action_assignment, self.action_temporal_levels, self.action_level_copies, sort_keys
                )
        return units, action_assignment.astype(np.int64), action_text_mask_labels


class ImageVideoPreprocessor:
    """Preprocesses image samples with one preprocessor and video samples with another.

    A sample is a video sample iff it has a `video` entry. `video_preprocessor` is `None`
    for an image-only checkpoint, which stores no video processor.
    """

    def __init__(self, image_preprocessor: ImagePreprocessor, video_preprocessor: Optional[VideoPreprocessor]):
        self.image_preprocessor = image_preprocessor
        self.video_preprocessor = video_preprocessor

    def __call__(self, sample: dict, rng: Optional[np.random.RandomState] = None) -> dict:
        if sample.get("video") is None:
            return self.image_preprocessor(sample, rng=rng)
        if self.video_preprocessor is None:
            raise ValueError("This checkpoint stores no video processor: it takes images only.")
        return self.video_preprocessor(sample, rng=rng)


__all__ = ["ImageVideoPreprocessor", "VideoPreprocessor"]
