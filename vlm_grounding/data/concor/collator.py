# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Collation of training examples into a padded batch.

`PaddedCollator` extends the collation of the model inputs
(`vlm_grounding.models.shared.hf.processing_concor.InputCollator`) with the labels. A batch has two kinds of
entries:

* *sequence tensors* with one row per example, padded to the longest sequence
  (`input_ids`, `attention_mask` and the token-type masks);
* *per-sample entries* with leading dimension `N` (the number of examples): the labels,
  the pixel patches with their grids, and metadata lists.

`vlm_grounding.data.concor.packing.PackedCollator` reuses the per-sample entries and lays the sequences
end to end in one row instead.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from vlm_grounding.models.shared.hf.processing_concor import ACTION_TOKEN_MASK_KEY, TOKEN_MASK_KEYS, InputCollator

# Example entries that are copied to the batch as plain lists (one item per example).
METADATA_KEYS: Tuple[str, ...] = ("text", "original_size", "sampled_frame_indices", "dataset_name", "stream_index")

# Padding value of label tensors; the losses skip it.
IGNORE_LABEL = -100.0


class PaddedCollator(InputCollator):
    """Pads training examples into one batch.

    Args:
        pad_token_id: id that pads `input_ids`.
        action_tokens: whether the model has action bridge tokens. The examples then carry
            `action_token_mask` and the action labels, and the batch gets the action entries.
        metadata_keys: example entries copied to the batch as lists.

    Besides the entries of `InputCollator`, the batch has (`N` examples, `Q` bridge tokens,
    `I` = most instances of an example or 1, `A` = most actions or 1, `T` = most frames):

        num_instances                          (N,) int64
        bridge_assignment                      (N, I) int64 bridge token of every instance, -1 = padding
        presence_loss_mask                     (N, Q) float32, 0 for examples without object annotation
        object_loss_mask                       (N,) float32, 0 for examples without object annotation
        text_mask_labels                       (N, I, N_text) float16, -100 = padding
        gt_masks                               list of N uint8 tensors: the (n, T, H, W) masks of an example,
                                               (0, 1, 1, 1) for an example without instances
        mask_sizes                             (N, 2) int64 height and width of the masks
        presence_iou_candidates                (N, Q) int16, only if an example carries it
        num_actions                            (N,) int64
        action_assignment                      (N, A) int64 action token of every action, -1 = padding
        action_loss_mask                       (N,) float32, 1 for examples with action annotation
        action_text_mask_labels                (N, A, N_text) float16, -100 = padding
        action_temporal_labels                 (N, A, T) float32, -100 = padding

    Pixel patches stay uint8 and are normalized on the device (`vlm_grounding.data.concor.pixel_normalization`).
    """

    def __init__(self, pad_token_id: int, action_tokens: bool = False, metadata_keys: Sequence[str] = METADATA_KEYS):
        super().__init__(pad_token_id, action_tokens=action_tokens, metadata_keys=metadata_keys)

    def collate_samples(self, examples: Sequence[dict]) -> dict:
        """Labels, pixel patches, grids and metadata, with leading dimension `N`."""
        batch_size = len(examples)
        max_instances = max(max(int(example["num_instances"]) for example in examples), 1)
        num_bridge_tokens = int(examples[0]["bridge_token_mask"].sum())
        max_text_tokens = max(example["text_mask_labels"].shape[1] for example in examples)

        num_instances = np.zeros(batch_size, dtype=np.int64)
        bridge_assignment = np.full((batch_size, max_instances), -1, dtype=np.int64)
        text_mask_labels = np.full((batch_size, max_instances, max_text_tokens), IGNORE_LABEL, dtype=np.float16)
        mask_sizes = np.zeros((batch_size, 2), dtype=np.int64)
        gt_masks: List[torch.Tensor] = []

        for index, example in enumerate(examples):
            num_instances[index] = example["num_instances"]
            assignment = example["bridge_assignment"]
            bridge_assignment[index, : len(assignment)] = assignment
            labels = example["text_mask_labels"]
            text_mask_labels[index, : labels.shape[0], : labels.shape[1]] = labels

            mask_sizes[index] = example["mask_size"]
            masks = example["gt_masks"]
            if masks.shape[0] > 0:
                gt_masks.append(torch.from_numpy(np.ascontiguousarray(masks, dtype=np.uint8)))
            else:
                # No instance: an empty tensor; the losses read no mask of this example.
                gt_masks.append(torch.zeros((0, 1, 1, 1), dtype=torch.uint8))

        # An example of a set without object annotation gets no presence loss at all.
        object_loss_mask = np.array(
            [1.0 if example.get("has_objects", True) else 0.0 for example in examples], dtype=np.float32
        )
        presence_loss_mask = np.ones((batch_size, num_bridge_tokens), dtype=np.float32)
        presence_loss_mask *= object_loss_mask[:, None]

        batch = super().collate_samples(examples)
        batch.update(
            num_instances=torch.from_numpy(num_instances),
            bridge_assignment=torch.from_numpy(bridge_assignment),
            presence_loss_mask=torch.from_numpy(presence_loss_mask),
            object_loss_mask=torch.from_numpy(object_loss_mask),
            text_mask_labels=torch.from_numpy(text_mask_labels),
            gt_masks=gt_masks,
            mask_sizes=torch.from_numpy(mask_sizes),
        )
        candidates = [example.get("presence_iou_candidates") for example in examples]
        if any(value is not None for value in candidates):
            batch["presence_iou_candidates"] = self._collate_presence_iou_candidates(candidates, num_bridge_tokens)
        if self.action_tokens:
            batch.update(self._collate_action_labels(examples))
        return batch

    @staticmethod
    def _collate_presence_iou_candidates(
        candidates: List[Optional[np.ndarray]], num_bridge_tokens: int
    ) -> torch.Tensor:
        """`(N, Q)` int16: per bridge token the instance it is an IoU candidate of, -1 = none."""
        collated = np.full((len(candidates), num_bridge_tokens), -1, dtype=np.int16)
        for index, value in enumerate(candidates):
            if value is None:
                continue
            if len(value) != num_bridge_tokens:
                raise ValueError(
                    f"presence_iou_candidates has {len(value)} entries for {num_bridge_tokens} bridge tokens."
                )
            collated[index] = value
        return torch.from_numpy(collated)

    @staticmethod
    def _collate_action_labels(examples: Sequence[dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(examples)
        max_actions = max([1] + [int(example["num_actions"]) for example in examples])
        max_text_tokens = max([1] + [example["action_text_mask_labels"].shape[1] for example in examples])
        max_frames = max([1] + [example["action_temporal_labels"].shape[1] for example in examples])

        num_actions = np.zeros(batch_size, dtype=np.int64)
        action_assignment = np.full((batch_size, max_actions), -1, dtype=np.int64)
        action_loss_mask = np.zeros(batch_size, dtype=np.float32)
        text_labels = np.full((batch_size, max_actions, max_text_tokens), IGNORE_LABEL, dtype=np.float16)
        temporal_labels = np.full((batch_size, max_actions, max_frames), IGNORE_LABEL, dtype=np.float32)

        for index, example in enumerate(examples):
            count = int(example["num_actions"])
            num_actions[index] = count
            action_loss_mask[index] = 1.0 if example.get("has_actions", False) else 0.0
            if count == 0:
                continue
            labels = example["action_temporal_labels"]
            temporal_labels[index, :count, : labels.shape[1]] = labels[:count]
            labels = example["action_text_mask_labels"]
            text_labels[index, :count, : labels.shape[1]] = labels[:count]
            action_assignment[index, :count] = example["action_assignment"][:count]

        return {
            "num_actions": torch.from_numpy(num_actions),
            "action_assignment": torch.from_numpy(action_assignment),
            "action_loss_mask": torch.from_numpy(action_loss_mask),
            "action_text_mask_labels": torch.from_numpy(text_labels),
            "action_temporal_labels": torch.from_numpy(temporal_labels),
        }


__all__ = ["ACTION_TOKEN_MASK_KEY", "IGNORE_LABEL", "METADATA_KEYS", "PaddedCollator", "TOKEN_MASK_KEYS"]
