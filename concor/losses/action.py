# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Losses of the action bridge tokens: presence and temporal mask.

A sample contributes to these losses only if its dataset annotates actions
(`action_loss_mask`); such a sample may still contain no action, in which case all of its
action tokens are absent. The text mask loss of the action tokens is
`concor.losses.text.text_mask_loss`.

Both action token units share these losses. With unit `action` the temporal labels of a
token cover all segments of its action; with unit `segment` they cover one contiguous
segment.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from concor.losses.reduction import per_sample_mean_sum
from concor.losses.targets import gather_assigned


def action_presence_loss(
    presence_logits: torch.Tensor,
    presence_labels: torch.Tensor,
    action_loss_mask: torch.Tensor,
    per_sample: bool,
) -> torch.Tensor:
    """Binary cross-entropy of the presence logits of the action bridge tokens.

    Args:
        presence_logits: `(B, A)`.
        presence_labels: `(B, A)` float32, 1 for the tokens that own an action.
        action_loss_mask: `(B,)` 1 for the samples with action annotation.
        per_sample: if True, the sum over the annotated samples of the mean over each
            sample's tokens; if False, the mean over all tokens of the annotated samples.
    """
    num_tokens = presence_logits.shape[1]
    bce = F.binary_cross_entropy_with_logits(presence_logits.to(torch.float32), presence_labels, reduction="none")
    sample_weights = action_loss_mask.to(torch.float32).unsqueeze(1)
    if per_sample:
        return (bce.mean(dim=1, keepdim=True) * sample_weights).sum()
    return (bce * sample_weights).sum() / (sample_weights.sum() * num_tokens).clamp(min=1.0)


def action_temporal_mask_loss(
    temporal_logits: torch.Tensor,
    temporal_labels: torch.Tensor,
    owner: torch.Tensor,
    frame_mask: torch.Tensor,
    action_loss_mask: torch.Tensor,
    per_sample: bool,
) -> torch.Tensor:
    """Per-frame binary cross-entropy between predicted and ground-truth temporal masks.

    Only the action tokens that own an action are supervised. The loss of a token is the
    mean over the real frames of its sample.

    Args:
        temporal_logits: `(B, A, T)`.
        temporal_labels: `(B, max_actions, T_labels)`: 1 on the frames of the action, 0
            elsewhere, -100 = ignore.
        owner: `(B, A)` action of every action token (`bridge_owners`).
        frame_mask: `(B, T)` True at the real frames of every sample.
        action_loss_mask: `(B,)` 1 for the samples with action annotation.
        per_sample: if True, the sum over the annotated samples of the mean over each
            sample's owning tokens; if False, the mean over all owning tokens of the
            annotated samples.
    """
    logits, labels, sample_index = gather_assigned(temporal_logits, temporal_labels, owner)
    if logits.shape[0] == 0:
        return temporal_logits.sum() * 0.0
    labelled = (labels >= 0).to(torch.float32) * frame_mask[sample_index].to(torch.float32)
    bce = F.binary_cross_entropy_with_logits(
        logits.to(torch.float32), labels.clamp(min=0.0, max=1.0).to(torch.float32), reduction="none"
    )
    per_token = (bce * labelled).sum(dim=1) / labelled.sum(dim=1).clamp(min=1.0)
    if per_sample:
        return per_sample_mean_sum(
            per_token, sample_index, temporal_logits.shape[0], sample_weights=action_loss_mask.to(torch.float32)
        )
    token_weights = action_loss_mask[sample_index].to(torch.float32)
    return (per_token * token_weights).sum() / token_weights.sum().clamp(min=1.0)


__all__ = ["action_presence_loss", "action_temporal_mask_loss"]
