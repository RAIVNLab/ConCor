# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training examples of image samples: model inputs and labels.

The image and video preprocessors turn a dataset sample into a training *example*. The
model inputs come from the input processors of the checkpoint's processor
(`vlm_grounding.models.shared.hf.processing_concor`), which inference and evaluation use on their own; the
preprocessors add the labels. With `n` instances, `Q` object bridge tokens, `T` frames (1
for an image) and `N_text` text tokens:

    model inputs and metadata             see `vlm_grounding.models.shared.hf.processing_concor.ImageInputProcessor`
    object labels
        num_instances                          n
        instance_indices                       (n,) int64 entry of `sample["instances"]` behind every row
        gt_masks                               (n, T, H, W) uint8 masks at the processed resolution
        mask_size                              (H, W)
        bridge_assignment                      (n,) int64 bridge token of every instance, -1 = none
        text_mask_labels                       (n, N_text) float32 of 0 / 1
        presence_iou_candidates                (Q,) int16; only with `presence_iou_candidates=True`
    action labels
        has_actions                            whether the sample is annotated with actions
        num_actions, action_assignment,
        action_text_mask_labels,
        action_temporal_labels                 models with action bridge tokens, see
                                               `vlm_grounding.data.concor.video_preprocessor`

Instance rows are in reading order, by the first visual token that an instance occupies. A
sample with more instances than bridge tokens keeps the instances that the assignment
matched. An image instance whose mask is empty at the resolution of the visual tokens keeps
its row without a bridge token (`bridge_assignment == -1`). A sample that gives no text
spans at all has no row in `text_mask_labels`.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from vlm_grounding.data.concor.assignment import (
    PRESENCE_IOU_CANDIDATE_THRESHOLD,
    compute_multiscale_grid_assignment,
    keep_assigned_instances,
)
from vlm_grounding.data.concor.masks import cell_occupancy, reading_order, resize_instance_masks
from vlm_grounding.data.concor.text_masks import build_text_mask_labels
from vlm_grounding.models.shared.hf.processing_concor import ImageInputProcessor


def check_bridge_grid(bridge_grid_levels: Sequence[int], num_bridge_tokens: int) -> None:
    """The multi-scale grid must define exactly the bridge tokens of the model."""
    expected = sum(level * level for level in bridge_grid_levels)
    if expected != num_bridge_tokens:
        raise ValueError(
            f"bridge_grid_levels={list(bridge_grid_levels)} define {expected} bridge tokens, "
            f"but the model has {num_bridge_tokens}."
        )


class ImagePreprocessor:
    """Turns an image sample into a training example.

    Args:
        inputs: the image input processor of the model, which tokenizes the text, resizes
            the image and lays out the sequence.
        bridge_grid_levels: multi-scale grid of the object bridge tokens
            (`ConCorConfig.bridge_grid_levels`).
        presence_iou_candidates: also emit `presence_iou_candidates`, the IoU candidate
            tokens that the `presence_iou` head trains on.
    """

    def __init__(
        self,
        inputs: ImageInputProcessor,
        bridge_grid_levels: Sequence[int],
        presence_iou_candidates: bool = False,
    ):
        self.inputs = inputs
        self.bridge_grid_levels = [int(level) for level in bridge_grid_levels]
        self.num_bridge_tokens = len(inputs.bridge_token_ids)
        check_bridge_grid(self.bridge_grid_levels, self.num_bridge_tokens)
        self.presence_iou_candidates = bool(presence_iou_candidates)

    def __call__(self, sample: dict, rng: Optional[np.random.RandomState] = None) -> dict:
        """Preprocess one image sample.

        Args:
            sample: `{"image": path or PIL image, "text": str, "instances": [{"segmentation": ...}],
                "text_spans": [[(start, end), ...] per instance]}`.
            rng: unused; image preprocessing is deterministic.

        Returns:
            The example described in the module docstring.
        """
        instances = sample.get("instances", [])
        text_spans = sample.get("text_spans", [])
        example = self.inputs(sample["image"], sample.get("text", ""))

        patch_size, merge_size = self.inputs.patch_size, self.inputs.merge_size
        original_height, original_width = example["original_size"]
        grid_height, grid_width = int(example["image_grid_thw"][1]), int(example["image_grid_thw"][2])
        token_grid_height = grid_height // merge_size
        token_grid_width = grid_width // merge_size
        resized_height = grid_height * patch_size
        resized_width = grid_width * patch_size

        # Masks at the processed resolution, in reading order.
        resized_masks = resize_instance_masks(instances, original_height, original_width, resized_height, resized_width)
        if resized_masks is None:
            occupancy = np.zeros((0, token_grid_height * token_grid_width), dtype=np.float32)
            instance_indices = np.array([], dtype=np.int64)
            gt_masks = np.zeros((0, 1, resized_height, resized_width), dtype=np.uint8)
        else:
            occupancy = cell_occupancy(resized_masks[:, None], patch_size * merge_size)
            instance_indices = reading_order(occupancy)
            occupancy = occupancy[instance_indices]
            gt_masks = resized_masks[instance_indices][:, None]
        num_instances = occupancy.shape[0]

        bridge_assignment, candidates = compute_multiscale_grid_assignment(
            occupancy,
            self.bridge_grid_levels,
            token_grid_height,
            token_grid_width,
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

        example.update(
            num_instances=num_instances,
            instance_indices=instance_indices,
            gt_masks=gt_masks,
            mask_size=(resized_height, resized_width),
            bridge_assignment=bridge_assignment,
            text_mask_labels=text_mask_labels,
            has_actions=False,
        )
        if candidates is not None:
            example["presence_iou_candidates"] = candidates
        if self.inputs.action_token_ids is not None:
            example.update(
                num_actions=0,
                action_assignment=np.zeros((0,), dtype=np.int64),
                action_text_mask_labels=np.zeros((0, num_text_tokens), dtype=np.float32),
                action_temporal_labels=np.zeros((0, 1), dtype=np.float32),
            )
        return example


__all__ = ["ImagePreprocessor", "check_bridge_grid"]
