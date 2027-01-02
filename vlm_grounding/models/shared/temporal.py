# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Gather assigned targets and reduce temporal supervision per token or per sample."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F

IGNORE_LABEL = -100.0


def match_label_width(labels: torch.Tensor, width: int) -> torch.Tensor:
    """Truncate the last dimension of `(B, max_units, N)` labels to `width`, or pad it with -100.

    Labels are padded to the widest sample of the batch, logits to the widest sample of
    the head group; the positions that differ are padding on both sides.
    """
    label_width = labels.shape[2]
    if label_width > width:
        return labels[:, :, :width]
    if label_width < width:
        padding = torch.full(
            (labels.shape[0], labels.shape[1], width - label_width),
            IGNORE_LABEL,
            device=labels.device,
            dtype=labels.dtype,
        )
        return torch.cat([labels, padding], dim=2)
    return labels


def gather_assigned(
    logits: torch.Tensor, labels: torch.Tensor, owner: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits of the bridge tokens that own a ground-truth row, with the labels of their rows.

    Args:
        logits: `(B, Q, N)`.
        labels: `(B, max_units, N_labels)`, -100 = ignore.
        owner: `(B, Q)` from `bridge_owners`.

    Returns:
        `(logits (M, N), labels (M, N), sample_index (M,))` for the `M` owning tokens, in
        sample order and, within a sample, in token order.
    """
    labels = match_label_width(labels, logits.shape[2])
    sample_index, token_index = (owner >= 0).nonzero(as_tuple=True)
    label_rows = owner[sample_index, token_index]
    return logits[sample_index, token_index], labels[sample_index, label_rows], sample_index


def per_sample_mean_sum(
    values: torch.Tensor,
    sample_index: torch.Tensor,
    num_samples: int,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum over the samples of the mean of each sample's values.

    Args:
        values: `(M,)` float32 losses.
        sample_index: `(M,)` sample that every value belongs to.
        num_samples: number of samples `B`.
        sample_weights: `(B,)` weight of every sample's mean (default 1).

    Samples without values contribute 0.
    """
    if values.numel() == 0:
        return values.sum() * 0.0
    totals = torch.zeros(num_samples, device=values.device, dtype=values.dtype).index_add_(0, sample_index, values)
    counts = torch.zeros(num_samples, device=values.device, dtype=values.dtype).index_add_(
        0, sample_index, torch.ones_like(values)
    )
    means = totals / counts.clamp(min=1.0)
    if sample_weights is not None:
        means = means * sample_weights.to(means.dtype)
    return means.sum()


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
