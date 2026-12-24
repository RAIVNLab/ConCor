# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training targets of the bridge tokens.

The data pipeline assigns every ground-truth row (an instance, or an action) to one bridge
token: `bridge_assignment[b, i]` is the token of row `i` of sample `b`, -1 for a row
without a token. The losses need the inverse map, `bridge_owners`: the row that each
token supervises. A token that owns a row is *present* (presence label 1) and receives
the mask / text losses of that row; every other token receives the presence loss only.

`supervision_valid_masks` applies the same rule to the labels alone and tells, for every
loss term, which samples carry supervision for it.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

# Label value that the losses ignore.
IGNORE_LABEL = -100.0

# Loss terms, in the order of `ConCorCriterion.count_valid_samples`.
SUPERVISION_TERMS: Tuple[str, ...] = (
    "presence",
    "mask",
    "text",
    "action_presence",
    "action_text",
    "action_temporal",
)


def bridge_owners(num_tokens: int, num_units: torch.Tensor, assignment: torch.Tensor) -> torch.Tensor:
    """The ground-truth row that every bridge token supervises.

    Args:
        num_tokens: number of bridge tokens `Q` of a sample.
        num_units: `(B,)` ground-truth rows of every sample (instances or actions).
        assignment: `(B, max_units)` bridge token of every row; -1 for a row without a
            token and for padding.

    Returns:
        `(B, Q)` int64 on the device of `assignment`: the row index, or -1 for a token
        that owns no row. When several rows name the same token, the last row owns it.
    """
    batch_size = assignment.shape[0]
    device = assignment.device
    owner = torch.full((batch_size, num_tokens), -1, dtype=torch.long, device=device)
    width = min(num_tokens, assignment.shape[1])
    if width == 0:
        return owner
    counts = num_units.to(device=device).reshape(batch_size, 1)
    tokens = assignment[:, :width].to(dtype=torch.long)
    rows = torch.arange(width, device=device)
    valid = (rows < counts) & (tokens >= 0) & (tokens < num_tokens)
    # Rows without a token write -1, the initial value; the maximum keeps the last row.
    owner.scatter_reduce_(
        1, tokens.clamp(0, num_tokens - 1), torch.where(valid, rows, -1), reduce="amax", include_self=True
    )
    return owner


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


def _owned_rows(owner: torch.Tensor, num_rows: int) -> torch.Tensor:
    """`(B, num_rows)` bool: the ground-truth rows that own a bridge token."""
    owned = torch.zeros((owner.shape[0], num_rows + 1), dtype=torch.bool, device=owner.device)
    # Column 0 collects the tokens without a row.
    owned.scatter_(1, owner + 1, torch.ones_like(owner, dtype=torch.bool))
    return owned[:, 1:]


def _any_owned(owned_rows: torch.Tensor, row_is_labelled: torch.Tensor) -> torch.Tensor:
    """`(B,)` bool: does the sample have an owning row that is labelled?"""
    num_rows = min(owned_rows.shape[1], row_is_labelled.shape[1])
    return (owned_rows[:, :num_rows] & row_is_labelled[:, :num_rows]).any(dim=1)


def supervision_valid_masks(
    num_instances: torch.Tensor,
    bridge_assignment: torch.Tensor,
    presence_loss_mask: torch.Tensor,
    text_mask_labels: torch.Tensor,
    num_frames: Optional[torch.Tensor] = None,
    num_action_tokens: int = 0,
    num_actions: Optional[torch.Tensor] = None,
    action_assignment: Optional[torch.Tensor] = None,
    action_loss_mask: Optional[torch.Tensor] = None,
    action_text_mask_labels: Optional[torch.Tensor] = None,
    action_temporal_labels: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Which samples carry supervision for which loss term.

    Computed from the labels alone, with the rules of the losses, so that a sample is
    valid for a term exactly when its per-sample mean of that term exists:

    * `presence`: its row of `presence_loss_mask` is not all zero (the sample comes from a
      set with object annotation; it may have no instance).
    * `mask`: at least one bridge token owns an instance.
    * `text`: at least one such instance has a labelled text token.
    * `action_presence`: `action_loss_mask` is set (the sample comes from a set with action
      annotation; it may have no action).
    * `action_text`: at least one action token owns an action with a labelled text token.
    * `action_temporal`: `action_loss_mask` is set and at least one action token owns an
      action with a labelled frame among the sample's frames.

    Args:
        num_instances: `(B,)`.
        bridge_assignment: `(B, max_instances)`.
        presence_loss_mask: `(B, Q)`.
        text_mask_labels: `(B, max_instances, N_text)`, -100 = ignore.
        num_frames: `(B,)` frames of every sample (models with action tokens).
        num_action_tokens: number of action bridge tokens; 0 for a model without them.
        num_actions, action_assignment, action_loss_mask, action_text_mask_labels,
        action_temporal_labels: the action labels of the batch (models with action tokens).

    Returns:
        `{term: (B,) bool}` for every term of `SUPERVISION_TERMS`; the action terms are all
        False for a model without action tokens.
    """
    batch_size, num_bridge_tokens = presence_loss_mask.shape
    owner = bridge_owners(num_bridge_tokens, num_instances, bridge_assignment)
    owned_rows = _owned_rows(owner, bridge_assignment.shape[1])
    never = torch.zeros(batch_size, dtype=torch.bool, device=owned_rows.device)
    masks = {
        "presence": presence_loss_mask.sum(dim=1) > 0,
        "mask": owned_rows.any(dim=1),
        "text": _any_owned(owned_rows, (text_mask_labels >= 0).any(dim=2)),
        "action_presence": never,
        "action_text": never.clone(),
        "action_temporal": never.clone(),
    }
    if num_action_tokens > 0 and num_actions is not None:
        annotated = action_loss_mask > 0
        action_owner = bridge_owners(num_action_tokens, num_actions, action_assignment)
        owned_actions = _owned_rows(action_owner, action_assignment.shape[1])
        frame_index = torch.arange(action_temporal_labels.shape[2], device=action_temporal_labels.device)
        in_clip = frame_index[None, :] < num_frames.to(frame_index.device)[:, None]
        frame_is_labelled = (action_temporal_labels >= 0) & in_clip[:, None, :]
        masks["action_presence"] = annotated
        masks["action_text"] = _any_owned(owned_actions, (action_text_mask_labels >= 0).any(dim=2))
        masks["action_temporal"] = annotated & _any_owned(owned_actions, frame_is_labelled.any(dim=2))
    return masks


__all__ = [
    "IGNORE_LABEL",
    "SUPERVISION_TERMS",
    "bridge_owners",
    "gather_assigned",
    "match_label_width",
    "supervision_valid_masks",
]
