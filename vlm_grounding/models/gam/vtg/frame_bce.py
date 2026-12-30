"""Map GAM frame-v1 supervision to ConCor-2's temporal mask loss."""

import torch

from vlm_grounding.models.shared.temporal import action_temporal_mask_loss


def frame_losses(membership, start, end, assignments, matched_spans, valid_lengths):
    """Use GAM's slot -> GT mapping directly, including multiple slots per GT."""
    batch, slots, frames = membership.shape
    owner = membership.new_full((batch, slots), -1, dtype=torch.long)
    width = max(len(spans) for spans in matched_spans.values())
    labels = owner.new_zeros((batch, width, 2))
    for index, spans in matched_spans.items():
        positive, gt = assignments[index]
        owner[index, positive] = gt
        labels[index, : len(spans)] = spans

    t = torch.arange(frames, device=membership.device)
    valid = t < valid_lengths[:, None]
    lo, hi = labels.split(1, dim=-1)
    annotated = (owner >= 0).any(dim=1)

    def bce(logits, target):
        # ConCor returns a sum of sample means. GAM averages over matched samples.
        return action_temporal_mask_loss(
            logits, target.float(), owner, valid, annotated, per_sample=True
        ) / len(matched_spans)

    return bce(membership, (lo <= t) & (t <= hi)), bce(start, t == lo), bce(end, t == hi)
