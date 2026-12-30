# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Point-sampled mask loss: binary cross-entropy and Dice on sampled points.

The predicted mask logits and the ground-truth mask are compared at `NUM_POINTS` points
per mask instead of on a dense grid (PointRend, Mask2Former). Three times as many
candidate points are drawn uniformly; 75% of the final points are the candidates whose
logit is closest to zero (the most uncertain ones) and the remaining 25% are fresh uniform
points. The ground truth is sampled at the resolution of the processed input, so the
supervision is finer than the predicted mask.

For a video, every frame of an instance is one 2-D mask with its own points.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Sequence, Tuple

import torch
import torch.nn.functional as F

# Points per mask (112 x 112), candidates per kept point, share of uncertain points.
NUM_POINTS = 12544
OVERSAMPLE_RATIO = 3.0
IMPORTANCE_SAMPLE_RATIO = 0.75
# Masks of equal predicted shape that are sampled in one batch.
CHUNK_SIZE = 128


def point_sample(features: torch.Tensor, point_coords: torch.Tensor) -> torch.Tensor:
    """Bilinear samples of a feature map at continuous points.

    Args:
        features: `(M, C, H, W)`.
        point_coords: `(M, P, 2)` points as `(x, y)` in `[0, 1]`, where `(0, 0)` is the
            top-left corner of the top-left cell.

    Returns:
        `(M, C, P)`. Samples outside the map read zeros.
    """
    grid = 2.0 * point_coords.unsqueeze(2) - 1.0
    return F.grid_sample(features, grid, align_corners=False).squeeze(3)


@torch.no_grad()
def sample_uncertain_points(
    logits: torch.Tensor,
    num_points: int = NUM_POINTS,
    oversample_ratio: float = OVERSAMPLE_RATIO,
    importance_sample_ratio: float = IMPORTANCE_SAMPLE_RATIO,
) -> torch.Tensor:
    """Sample points with a preference for the uncertain regions of a predicted mask.

    Args:
        logits: `(M, 1, H, W)` mask logits.
        num_points: points per mask.
        oversample_ratio: `num_points * oversample_ratio` uniform candidates are drawn.
        importance_sample_ratio: share of the points taken from the most uncertain
            candidates (smallest absolute logit); the rest is drawn uniformly.

    Returns:
        `(M, num_points, 2)` points as `(x, y)` in `[0, 1]`: uncertain points first.
    """
    if logits.dim() != 4 or logits.shape[1] != 1:
        raise ValueError(f"logits must be (M, 1, H, W), got {tuple(logits.shape)}")
    if oversample_ratio < 1.0 or not 0.0 <= importance_sample_ratio <= 1.0:
        raise ValueError(
            f"Need oversample_ratio >= 1 and importance_sample_ratio in [0, 1], got "
            f"{oversample_ratio} and {importance_sample_ratio}"
        )
    num_masks = logits.shape[0]
    num_candidates = int(num_points * oversample_ratio)
    num_uncertain = int(num_points * importance_sample_ratio)
    num_random = num_points - num_uncertain

    candidates = torch.rand(num_masks, num_candidates, 2, device=logits.device)
    uncertainty = -torch.abs(point_sample(logits, candidates))
    if num_uncertain > 0:
        top = torch.topk(uncertainty[:, 0, :], k=num_uncertain, dim=1)[1]
        offset = num_candidates * torch.arange(num_masks, dtype=torch.long, device=logits.device)
        top = top + offset[:, None]
        point_coords = candidates.view(-1, 2)[top.view(-1)].view(num_masks, num_uncertain, 2)
    else:
        point_coords = candidates[:, :0]
    if num_random > 0:
        random_coords = torch.rand(num_masks, num_random, 2, device=logits.device)
        point_coords = torch.cat([point_coords, random_coords], dim=1)
    return point_coords


def rank_averaged_count(count: int, device: torch.device) -> float:
    """`count` (at least 1) averaged over the processes of a distributed run.

    Runs one all-reduce when `torch.distributed` is initialized, so every process has to
    call it the same number of times, also when its own count is zero.
    """
    total = torch.as_tensor([float(max(count, 1))], device=device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(total)
        total = torch.clamp(total / torch.distributed.get_world_size(), min=1.0)
    return float(total.item())


class _FrameMask(NamedTuple):
    """One 2-D mask to supervise: a frame of one row of the mask logits."""

    row: int
    frame: int
    height: int  # valid extent of the ground-truth mask
    width: int
    weight: float  # 1 / normalizer of this mask's loss


def point_mask_loss(
    mask_logits: torch.Tensor,
    prediction_shapes: torch.Tensor,
    gt_masks: Sequence[torch.Tensor],
    gt_sizes: torch.Tensor,
    num_frames: torch.Tensor,
    sample_index: torch.Tensor,
    per_sample: bool,
    bce_weight: float,
    dice_weight: float,
    num_points: int = NUM_POINTS,
    oversample_ratio: float = OVERSAMPLE_RATIO,
    importance_sample_ratio: float = IMPORTANCE_SAMPLE_RATIO,
    chunk_size: int = CHUNK_SIZE,
) -> torch.Tensor:
    """Point-sampled BCE + Dice between predicted and ground-truth instance masks.

    Row `i` holds the mask logits of one bridge token that owns an instance: `T_i` frames
    of `H_i^pred x W_i^pred` cells, frame after frame, each frame in row-major order.

    Args:
        mask_logits: `(M, N_cells)`, zero-padded on the right.
        prediction_shapes: `(M, 2)` height and width in cells of one predicted frame.
        gt_masks: `M` binary uint8 tensors `(T_i, H_i, W_i)`, the instance's mask on every
            frame at the processed input resolution.
        gt_sizes: `(M, 2)` height and width of the ground-truth masks.
        num_frames: `(M,)` frames `T_i`.
        sample_index: `(M,)` sample that every row belongs to.
        per_sample: if True, every 2-D mask is divided by the number of 2-D masks of its
            sample, so the result is the sum over samples of the per-sample mean. If
            False, by the number of 2-D masks of the micro-batch averaged over the
            processes of a distributed run (one all-reduce per call).
        bce_weight, dice_weight: weights of the two parts.
        num_points, oversample_ratio, importance_sample_ratio: see `sample_uncertain_points`.
        chunk_size: masks of equal predicted shape sampled in one batch.

    Returns:
        Scalar `bce_weight * BCE + dice_weight * Dice`. The BCE of a mask is the mean over
        its points; its Dice loss is `1 - (2 * sum(p * y) + 1) / (sum(p) + sum(y) + 1)`.
    """
    num_rows = mask_logits.shape[0]
    device = mask_logits.device
    sample_normalizers = None
    batch_normalizer = 1.0
    if per_sample:
        if num_rows > 0:
            masks_per_sample = torch.zeros(
                int(sample_index.max().item()) + 1, dtype=torch.long, device=device
            ).index_add_(0, sample_index, num_frames.long())
            sample_normalizers = masks_per_sample[sample_index].clamp(min=1).tolist()
    else:
        # The all-reduce has to run on every process, also without any mask.
        batch_normalizer = rank_averaged_count(int(num_frames.sum().item()) if num_rows > 0 else 0, device)
    if num_rows == 0:
        return mask_logits.sum() * 0.0

    # Group the 2-D masks by predicted shape: each group is sampled in batches.
    groups: Dict[Tuple[int, int], List[_FrameMask]] = {}
    logits_width = mask_logits.shape[1]
    for row, ((pred_h, pred_w), (gt_h, gt_w), frames) in enumerate(
        zip(prediction_shapes.tolist(), gt_sizes.tolist(), num_frames.tolist(), strict=True)
    ):
        pred_h, pred_w, gt_h, gt_w, frames = int(pred_h), int(pred_w), int(gt_h), int(gt_w), int(frames)
        if pred_h <= 0 or pred_w <= 0 or gt_h <= 0 or gt_w <= 0:
            continue
        if frames * pred_h * pred_w > logits_width:
            raise ValueError(
                f"{frames} frames of {pred_h} x {pred_w} cells exceed the {logits_width} mask logits of a token."
            )
        normalizer = float(sample_normalizers[row]) if sample_normalizers is not None else float(batch_normalizer)
        weight = 1.0 / max(normalizer, 1.0)
        group = groups.setdefault((pred_h, pred_w), [])
        for frame in range(frames):
            group.append(_FrameMask(row, frame, gt_h, gt_w, weight))

    bce_total = mask_logits.new_tensor(0.0)
    dice_total = mask_logits.new_tensor(0.0)
    cell_indices: Dict[int, torch.Tensor] = {}
    for (pred_h, pred_w), frame_masks in groups.items():
        num_cells = pred_h * pred_w
        if num_cells not in cell_indices:
            cell_indices[num_cells] = torch.arange(num_cells, device=device)
        for start in range(0, len(frame_masks), chunk_size):
            chunk = frame_masks[start : start + chunk_size]
            row_index = torch.tensor([item.row for item in chunk], device=device, dtype=torch.long)
            frame_index = torch.tensor([item.frame for item in chunk], device=device, dtype=torch.long)
            columns = frame_index[:, None] * num_cells + cell_indices[num_cells][None, :]
            prediction = mask_logits[row_index[:, None], columns].float().view(len(chunk), 1, pred_h, pred_w)

            # Ground truth zero-padded to the largest mask of the chunk. Scaling the points by
            # (width / max_width, height / max_height) samples the padded mask exactly where
            # the unpadded mask would be sampled.
            max_h = max(item.height for item in chunk)
            max_w = max(item.width for item in chunk)
            target = prediction.new_zeros((len(chunk), 1, max_h, max_w))
            for index, item in enumerate(chunk):
                target[index, 0, : item.height, : item.width] = gt_masks[item.row][
                    item.frame, : item.height, : item.width
                ].to(target.dtype)
            scale = torch.tensor(
                [[item.width / max_w, item.height / max_h] for item in chunk], device=device, dtype=prediction.dtype
            )

            with torch.no_grad():
                point_coords = sample_uncertain_points(
                    prediction, num_points, oversample_ratio, importance_sample_ratio
                )
                point_labels = point_sample(target, point_coords * scale[:, None, :]).squeeze(1)
            point_logits = point_sample(prediction, point_coords).squeeze(1)

            weights = torch.tensor([item.weight for item in chunk], device=device, dtype=point_logits.dtype)
            bce = F.binary_cross_entropy_with_logits(point_logits, point_labels, reduction="none").mean(1)
            bce_total = bce_total + (bce * weights).sum()
            probabilities = point_logits.sigmoid()
            dice = 1.0 - (2.0 * (probabilities * point_labels).sum(-1) + 1.0) / (
                probabilities.sum(-1) + point_labels.sum(-1) + 1.0
            )
            dice_total = dice_total + (dice * weights).sum()
    return bce_weight * bce_total + dice_weight * dice_total


__all__ = [
    "CHUNK_SIZE",
    "IMPORTANCE_SAMPLE_RATIO",
    "NUM_POINTS",
    "OVERSAMPLE_RATIO",
    "point_mask_loss",
    "point_sample",
    "rank_averaged_count",
    "sample_uncertain_points",
]
