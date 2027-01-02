# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Losses of the action bridge tokens: presence and temporal mask.

A sample contributes to these losses only if its dataset annotates actions
(`action_loss_mask`); such a sample may still contain no action, in which case all of its
action tokens are absent. The text mask loss of the action tokens is
`vlm_grounding.models.shared.concor.losses.text.text_mask_loss`.

Both action token units share these losses. With unit `action` the temporal labels of a
token cover all segments of its action; with unit `segment` they cover one contiguous
segment.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
