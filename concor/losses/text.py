# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Text mask loss: which text tokens does a bridge token correspond to?"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from concor.losses.reduction import per_sample_mean_sum
from concor.losses.targets import gather_assigned


def text_mask_loss(
    text_mask_logits: torch.Tensor,
    text_mask_labels: torch.Tensor,
    owner: torch.Tensor,
    per_sample: bool,
) -> torch.Tensor:
    """Binary cross-entropy between predicted and ground-truth text masks.

    Only the bridge tokens that own a ground-truth row are supervised. The loss of a token
    is the mean over its labelled text tokens. Used for the object bridge tokens and for
    the action bridge tokens.

    Args:
        text_mask_logits: `(B, Q, N_text)`.
        text_mask_labels: `(B, max_units, N_labels)`: 1 on the tokens of the row's text
            spans, 0 elsewhere, -100 = ignore.
        owner: `(B, Q)` ground-truth row of every bridge token (`bridge_owners`).
        per_sample: if True, the sum over samples of the mean over each sample's owning
            tokens; if False, the mean over all owning tokens of the batch.
    """
    logits, labels, sample_index = gather_assigned(text_mask_logits, text_mask_labels, owner)
    if logits.shape[0] == 0:
        return text_mask_logits.sum() * 0.0
    logits = logits.to(torch.float32)
    labels = labels.to(torch.float32)
    labelled = (labels >= 0).to(torch.float32)
    bce = F.binary_cross_entropy_with_logits(logits, labels.clamp(min=0.0, max=1.0), reduction="none")
    per_token = (bce * labelled).sum(dim=1) / labelled.sum(dim=1).clamp(min=1)
    if per_sample:
        return per_sample_mean_sum(per_token, sample_index, text_mask_logits.shape[0])
    return per_token.sum() / float(max(per_token.shape[0], 1))


__all__ = ["text_mask_loss"]
