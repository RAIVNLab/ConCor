# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Presence losses of the bridge tokens.

Every bridge token predicts a presence logit, trained with binary cross-entropy: 1 for a
token that owns a ground-truth instance (or action), 0 otherwise.

The `presence_alignment` and `presence_iou` heads predict *quality* logits on top. Their
targets are computed from the token's own predictions, without gradient: the IoU of its
predicted mask with the ground-truth mask (object tokens; over all frames of a video), or
of its predicted frames with the ground-truth frames (action tokens), and the IoU of its
predicted text mask with the ground-truth text mask. Predictions are binarized at the
thresholds below (0.45, the mask and text thresholds of object inference).

* `presence_alignment`: one alignment logit `c`, trained with the IoU-aware binary
  cross-entropy of Align-DETR as used by SAM 3. With `u = sqrt(IoU_mask * IoU_text)`, the
  target of a present token is `max(sigmoid(c)^alpha * u^(1 - alpha), floor)`, weighted
  `ALIGNMENT_POSITIVE_WEIGHT`; the target of every other token is 0.
* `presence_iou`: two logits that regress the two IoUs with a squared error, on the
  present tokens and on the unassigned tokens whose grid cell overlaps an instance
  (`presence_iou_candidates`).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from vlm_grounding.models.shared.concor.losses.reduction import masked_mean
from vlm_grounding.models.shared.temporal import match_label_width

# Binarization of a token's own predictions when its quality targets are computed. The
# action tokens use the same values, whatever thresholds action inference is run with.
QUALITY_MASK_THRESHOLD = 0.45
QUALITY_TEXT_THRESHOLD = 0.45
QUALITY_TEMPORAL_THRESHOLD = 0.45
# Bridge tokens (and, with few tokens, frames) whose masks are upsampled together.
QUALITY_CHUNK_SIZE = 16

# Alignment loss: target = max(sigmoid(c)^ALPHA * u^(1 - ALPHA), FLOOR) on present tokens.
ALIGNMENT_ALPHA = 0.25
ALIGNMENT_POSITIVE_WEIGHT = 10.0
ALIGNMENT_TARGET_FLOOR = 0.01


def presence_bce_loss(
    presence_logits: torch.Tensor,
    presence_labels: torch.Tensor,
    loss_mask: torch.Tensor,
    per_sample: bool,
) -> torch.Tensor:
    """Binary cross-entropy of the presence logits.

    Args:
        presence_logits: `(B, Q)`.
        presence_labels: `(B, Q)` float32, 1 for the tokens that own a ground-truth row.
        loss_mask: `(B, Q)` float32, 0 for the tokens of samples without object annotation.
        per_sample: see `vlm_grounding.models.shared.concor.losses.reduction`.
    """
    bce = F.binary_cross_entropy_with_logits(presence_logits.to(torch.float32), presence_labels, reduction="none")
    return masked_mean(bce, loss_mask, per_sample)


def quality_owners(owner: torch.Tensor, iou_candidates: Optional[torch.Tensor] = None) -> torch.Tensor:
    """The ground-truth row that the predictions of every bridge token are compared with.

    Args:
        owner: `(B, Q)` from `bridge_owners`.
        iou_candidates: `(B, Q)` instance row of the unassigned tokens that the
            `presence_iou` head also learns on, -1 elsewhere.

    Returns:
        `(B, Q)` int64, -1 for a token without a row.
    """
    if iou_candidates is None:
        return owner
    candidates = iou_candidates.to(owner.device).long()
    return torch.where(candidates >= 0, candidates, owner)


def _mask_iou(
    owner: torch.Tensor,
    mask_logits: torch.Tensor,
    prediction_shapes: torch.Tensor,
    gt_masks: Sequence[torch.Tensor],
    mask_sizes: torch.Tensor,
    num_frames: torch.Tensor,
) -> torch.Tensor:
    """`(B, Q)` IoU of every owning token's predicted mask with its instance, over all frames.

    The predicted mask is the sigmoid of the mask logits, bilinearly upsampled to the
    processed input size and thresholded at `QUALITY_MASK_THRESHOLD`.
    """
    batch_size, num_tokens, _ = mask_logits.shape
    device = mask_logits.device
    mask_iou = torch.zeros(batch_size, num_tokens, dtype=torch.float32, device=device)
    owned = owner >= 0
    # Owning tokens of all samples, sorted by sample and by token.
    token_index = owned.nonzero(as_tuple=True)[1]
    layout = torch.cat(
        (
            prediction_shapes.to(device),
            mask_sizes.to(device),
            num_frames.to(device)[:, None],
            owned.sum(1, keepdim=True),
        ),
        dim=1,
    )
    offset = 0
    for sample, (pred_h, pred_w, height, width, frames, count) in enumerate(layout.long().tolist()):
        sample_tokens = token_index[offset : offset + count]
        offset += count
        num_cells = pred_h * pred_w
        for start in range(0, count, QUALITY_CHUNK_SIZE):
            tokens = sample_tokens[start : start + QUALITY_CHUNK_SIZE]
            rows = owner[sample, tokens]
            intersection = torch.zeros(tokens.numel(), dtype=torch.float32, device=device)
            union = torch.zeros_like(intersection)
            # With few tokens, several frames are upsampled together.
            frames_per_step = max(1, QUALITY_CHUNK_SIZE // tokens.numel())
            for first in range(0, frames, frames_per_step):
                last = min(first + frames_per_step, frames)
                logits = mask_logits[sample, tokens, first * num_cells : last * num_cells]
                probabilities = logits.to(torch.float32).sigmoid().reshape(-1, 1, pred_h, pred_w)
                predicted = F.interpolate(probabilities, size=(height, width), mode="bilinear", align_corners=False)
                predicted = (predicted >= QUALITY_MASK_THRESHOLD).reshape(tokens.numel(), last - first, height, width)
                target = gt_masks[sample][rows, first:last, :height, :width].to(device).bool()
                if frames * height * width <= 2**24:
                    # Every pixel count is exactly representable in float32.
                    intersection += (predicted & target).sum(dim=(1, 2, 3), dtype=torch.int32).to(torch.float32)
                    union += (predicted | target).sum(dim=(1, 2, 3), dtype=torch.int32).to(torch.float32)
                else:
                    # Very large tubes: accumulate frame by frame in float32.
                    frame_intersections = (predicted & target).sum(dim=(2, 3)).to(torch.float32)
                    frame_unions = (predicted | target).sum(dim=(2, 3)).to(torch.float32)
                    for frame in range(last - first):
                        intersection += frame_intersections[:, frame]
                        union += frame_unions[:, frame]
            mask_iou[sample, tokens] = torch.where(
                union > 0, intersection / union.clamp(min=1.0), torch.zeros_like(union)
            )
    return mask_iou


def _temporal_iou(
    owner: torch.Tensor,
    temporal_logits: torch.Tensor,
    temporal_labels: torch.Tensor,
    frame_mask: torch.Tensor,
) -> torch.Tensor:
    """`(B, A)` IoU over the frames of every owning action token's predicted temporal mask with its action."""
    batch_size, num_tokens, max_frames = temporal_logits.shape
    device = temporal_logits.device
    temporal_iou = torch.zeros(batch_size, num_tokens, dtype=torch.float32, device=device)
    sample_index, token_index = (owner >= 0).nonzero(as_tuple=True)
    if sample_index.numel() > 0:
        labels = match_label_width(temporal_labels.to(device).to(torch.float32), max_frames)
        targets = labels[sample_index, owner[sample_index, token_index]]
        valid = (targets >= 0) & frame_mask.to(device)[sample_index]
        target_frames = (targets > 0.5) & valid
        probabilities = torch.sigmoid(temporal_logits[sample_index, token_index].to(torch.float32))
        predicted_frames = (probabilities >= QUALITY_TEMPORAL_THRESHOLD) & valid
        intersection = (predicted_frames & target_frames).sum(dim=1).to(torch.float32)
        union = (predicted_frames | target_frames).sum(dim=1).to(torch.float32)
        temporal_iou[sample_index, token_index] = torch.where(
            union > 0, intersection / union.clamp(min=1.0), torch.zeros_like(union)
        )
    return temporal_iou


def _text_iou(
    owner: torch.Tensor,
    text_mask_logits: torch.Tensor,
    text_mask_labels: torch.Tensor,
    text_token_char_offsets: Sequence[Sequence[Tuple[int, int]]],
) -> torch.Tensor:
    """`(B, Q)` IoU of every owning token's predicted text mask with its ground-truth text mask.

    Text tokens are weighted by their number of characters, so the IoU is the character
    IoU that the evaluation measures on spans.
    """
    batch_size, num_tokens, num_text_tokens = text_mask_logits.shape
    device = text_mask_logits.device
    char_weights = torch.zeros(batch_size, num_text_tokens, dtype=torch.float32)
    for sample, offsets in enumerate(text_token_char_offsets):
        count = min(len(offsets), num_text_tokens)
        char_weights[sample, :count] = torch.tensor(
            [max(int(end) - int(start), 0) for start, end in offsets[:count]], dtype=torch.float32
        )
    char_weights = char_weights.to(device)
    labels = match_label_width(text_mask_labels.to(device), num_text_tokens)

    text_iou = torch.zeros(batch_size, num_tokens, dtype=torch.float32, device=device)
    sample_index, token_index = (owner >= 0).nonzero(as_tuple=True)
    if sample_index.numel() > 0:
        targets = labels[sample_index, owner[sample_index, token_index]].to(torch.float32)
        valid = targets >= 0
        target_tokens = (targets > 0.5) & valid
        probabilities = torch.sigmoid(text_mask_logits[sample_index, token_index].to(torch.float32))
        predicted_tokens = (probabilities >= QUALITY_TEXT_THRESHOLD) & valid
        weights = char_weights[sample_index]
        intersection = ((predicted_tokens & target_tokens).to(torch.float32) * weights).sum(dim=1)
        union = ((predicted_tokens | target_tokens).to(torch.float32) * weights).sum(dim=1)
        text_iou[sample_index, token_index] = torch.where(
            union > 0, intersection / union.clamp(min=1e-6), torch.zeros_like(union)
        )
    return text_iou


@torch.no_grad()
def object_quality_targets(
    owner: torch.Tensor,
    mask_logits: torch.Tensor,
    prediction_shapes: torch.Tensor,
    gt_masks: Sequence[torch.Tensor],
    mask_sizes: torch.Tensor,
    num_frames: torch.Tensor,
    text_mask_logits: torch.Tensor,
    text_mask_labels: torch.Tensor,
    text_token_char_offsets: Sequence[Sequence[Tuple[int, int]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quality targets of the object bridge tokens, from their own predictions.

    Args:
        owner: `(B, Q)` row compared with every token (`quality_owners`), -1 = none.
        mask_logits: `(B, Q, N_cells)`; per sample, frame after frame.
        prediction_shapes: `(B, 2)` height and width in cells of one predicted frame.
        gt_masks: `B` uint8 tensors `(n_b, T_b, H_b, W_b)`.
        mask_sizes: `(B, 2)` height and width of the ground-truth masks.
        num_frames: `(B,)` frames of every sample.
        text_mask_logits: `(B, Q, N_text)`.
        text_mask_labels: `(B, max_instances, N_labels)`: 1 on the tokens of the instance's
            text spans, 0 elsewhere, -100 = ignore.
        text_token_char_offsets: per sample, the `(start, end)` characters of every text token.

    Returns:
        `(mask_iou, text_iou)`, each `(B, Q)` float32: 0 for tokens without a row and for
        an empty union.
    """
    mask_iou = _mask_iou(owner, mask_logits, prediction_shapes, gt_masks, mask_sizes, num_frames)
    text_iou = _text_iou(owner, text_mask_logits, text_mask_labels, text_token_char_offsets)
    return mask_iou, text_iou


@torch.no_grad()
def action_quality_targets(
    owner: torch.Tensor,
    temporal_logits: torch.Tensor,
    temporal_labels: torch.Tensor,
    frame_mask: torch.Tensor,
    text_mask_logits: torch.Tensor,
    text_mask_labels: torch.Tensor,
    text_token_char_offsets: Sequence[Sequence[Tuple[int, int]]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quality targets of the action bridge tokens, from their own predictions.

    Args:
        owner: `(B, A)` action compared with every token, -1 = none.
        temporal_logits: `(B, A, T)`.
        temporal_labels: `(B, max_actions, T_labels)`: 1 on the frames of the action, 0
            elsewhere, -100 = ignore.
        frame_mask: `(B, T)` True at the real frames of every sample.
        text_mask_logits: `(B, A, N_text)`.
        text_mask_labels: `(B, max_actions, N_labels)`.
        text_token_char_offsets: per sample, the `(start, end)` characters of every text token.

    Returns:
        `(temporal_iou, text_iou)`, each `(B, A)` float32.
    """
    temporal_iou = _temporal_iou(owner, temporal_logits, temporal_labels, frame_mask)
    text_iou = _text_iou(owner, text_mask_logits, text_mask_labels, text_token_char_offsets)
    return temporal_iou, text_iou


def presence_quality_loss(
    head_type: str,
    head_logits: torch.Tensor,
    presence_labels: torch.Tensor,
    loss_mask: torch.Tensor,
    owner: torch.Tensor,
    visual_iou: torch.Tensor,
    text_iou: torch.Tensor,
    per_sample: bool,
) -> torch.Tensor:
    """Loss of the quality logits of a presence head.

    Args:
        head_type: `presence_alignment` or `presence_iou`.
        head_logits: `(B, Q, K)` logits of the presence head; column 0 is the presence logit.
        presence_labels: `(B, Q)` float32 presence labels.
        loss_mask: `(B, Q)` float32 mask of the presence loss.
        owner: `(B, Q)` row compared with every token (`quality_owners`).
        visual_iou: `(B, Q)` mask IoU (object tokens) or temporal IoU (action tokens).
        text_iou: `(B, Q)` text IoU.
        per_sample: see `vlm_grounding.models.shared.concor.losses.reduction`.

    Returns:
        `presence_alignment`: the alignment loss, averaged over the tokens of `loss_mask`.
        `presence_iou`: the two squared errors, each averaged over the tokens with a row.
    """
    logits = head_logits.to(torch.float32)
    if head_type == "presence_iou":
        compared = (owner >= 0).to(torch.float32)
        mask_error = masked_mean((torch.sigmoid(logits[..., 1]) - visual_iou) ** 2, compared, per_sample)
        text_error = masked_mean((torch.sigmoid(logits[..., 2]) - text_iou) ** 2, compared, per_sample)
        return mask_error + text_error
    if head_type == "presence_alignment":
        alignment_logits = logits[..., 1]
        probabilities = torch.sigmoid(alignment_logits)
        with torch.no_grad():
            quality = torch.sqrt(visual_iou * text_iou)
            targets = torch.clamp(
                probabilities**ALIGNMENT_ALPHA * quality ** (1.0 - ALIGNMENT_ALPHA), min=ALIGNMENT_TARGET_FLOOR
            )
        positive = (
            F.binary_cross_entropy_with_logits(alignment_logits, targets, reduction="none")
            * presence_labels
            * ALIGNMENT_POSITIVE_WEIGHT
        )
        negative = F.binary_cross_entropy_with_logits(
            alignment_logits, torch.zeros_like(alignment_logits), reduction="none"
        ) * (1.0 - presence_labels)
        return masked_mean(positive + negative, loss_mask, per_sample)
    raise ValueError(f"The presence head {head_type!r} has no quality logits.")


__all__ = [
    "ALIGNMENT_ALPHA",
    "ALIGNMENT_POSITIVE_WEIGHT",
    "ALIGNMENT_TARGET_FLOOR",
    "QUALITY_MASK_THRESHOLD",
    "QUALITY_TEMPORAL_THRESHOLD",
    "QUALITY_TEXT_THRESHOLD",
    "action_quality_targets",
    "object_quality_targets",
    "presence_bce_loss",
    "presence_quality_loss",
    "quality_owners",
]
