from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from vlm_grounding.data.gam.frame_grid import (
    frame_iou,
    frame_iou_matrix_torch,
    frame_span_from_norm,
    frame_spans_from_norm_torch,
)

from .config import LossConfig


def pairwise_generalized_iou_1d(
    predicted: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Pairwise 1D GIoU for [start, end] intervals.

    Args:
        predicted: [K, 2]
        target: [M, 2]
    Returns:
        [K, M] pairwise GIoU.
    """

    predicted_start = predicted[:, None, 0]
    predicted_end = predicted[:, None, 1]
    target_start = target[None, :, 0]
    target_end = target[None, :, 1]

    intersection = (
        torch.minimum(predicted_end, target_end)
        - torch.maximum(predicted_start, target_start)
    ).clamp_min(0.0)
    predicted_length = (predicted_end - predicted_start).clamp_min(0.0)
    target_length = (target_end - target_start).clamp_min(0.0)
    union = predicted_length + target_length - intersection
    iou = intersection / union.clamp_min(eps)

    enclosing = (
        torch.maximum(predicted_end, target_end)
        - torch.minimum(predicted_start, target_start)
    ).clamp_min(eps)
    return iou - (enclosing - union) / enclosing


def pairwise_iou_1d(
    predicted: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Pairwise temporal IoU for ``[start, end]`` intervals."""

    if (
        predicted.ndim != 2
        or target.ndim != 2
        or predicted.shape[-1] != 2
        or target.shape[-1] != 2
    ):
        raise ValueError(
            "Expected predicted/target [N, 2] tensors, got "
            f"{predicted.shape} and {target.shape}"
        )
    predicted_start = predicted[:, None, 0]
    predicted_end = predicted[:, None, 1]
    target_start = target[None, :, 0]
    target_end = target[None, :, 1]
    intersection = (
        torch.minimum(predicted_end, target_end)
        - torch.maximum(predicted_start, target_start)
    ).clamp_min(0.0)
    predicted_length = (predicted_end - predicted_start).clamp_min(0.0)
    target_length = (target_end - target_start).clamp_min(0.0)
    union = predicted_length + target_length - intersection
    return intersection / union.clamp_min(eps)


@dataclass
class IntervalLossOutput:
    """Frame-version/v1 loss bundle.

    The optimization target is EXACTLY four losses in two groups::

        L_boundary  = w_start * start_loss + w_end * end_loss
        L_relevance = w_membership * membership_loss + lambda_presence * presence_loss
        loss = L_total = L_boundary + L_relevance

    ``boundary_loss`` / ``relevance_loss`` are the two group sub-totals, recorded
    for logging only -- they are NOT re-added to ``loss``.  The default weights
    are all 1.0, so the weighted contributions equal the raw losses.  Everything
    else on this dataclass is a diagnostic (no gradient contribution beyond the
    four terms above).
    """

    loss: torch.Tensor
    # --- The four raw losses. ---
    start_loss: torch.Tensor
    end_loss: torch.Tensor
    membership_loss: torch.Tensor
    presence_loss: torch.Tensor
    # --- Weighted contributions and the two group sub-totals (record only). ---
    start_contrib: torch.Tensor
    end_contrib: torch.Tensor
    membership_contrib: torch.Tensor
    presence_contrib: torch.Tensor
    boundary_loss: torch.Tensor
    relevance_loss: torch.Tensor
    # --- Diagnostics. ---
    presence_positive_loss: torch.Tensor
    presence_negative_loss: torch.Tensor
    mean_matched_frame_iou: torch.Tensor
    mean_positive_probability: torch.Tensor
    mean_negative_probability: torch.Tensor
    positive_slots: int
    negative_slots_supervised: int
    assignments: list[tuple[torch.Tensor, torch.Tensor]]
    presence_targets: torch.Tensor


class HungarianIntervalCriterion(nn.Module):
    def __init__(self, config: LossConfig) -> None:
        super().__init__()
        self.concor_bce = None
        if config.frame_bce_backend == "concor2":
            from .frame_bce import frame_losses
            self.concor_bce = frame_losses
        self.lambda_l1 = float(config.lambda_l1)
        self.lambda_giou = float(config.lambda_giou)
        self.lambda_presence = float(config.lambda_presence)
        self.presence_reduction = str(config.presence_reduction)
        self.presence_positive_weight = float(config.presence_positive_weight)
        self.presence_negative_weight = float(config.presence_negative_weight)
        self.matched_presence_target = str(config.matched_presence_target)
        self.matched_presence_floor = float(config.matched_presence_floor)
        self.presence_rank_weight = float(config.presence_rank_weight)
        self.presence_rank_topk = int(config.presence_rank_topk)
        self.presence_rank_margin = float(config.presence_rank_margin)
        self.count_consistency_weight = float(config.count_consistency_weight)
        self.assignment_strategy = str(config.assignment_strategy)
        self.anchor_pyramid_levels = tuple(config.anchor_pyramid_levels)
        self.anchor_center_tiebreak = float(config.anchor_center_tiebreak)
        self.assignment_presence_cost_weight = float(
            config.assignment_presence_cost_weight
        )
        self.presence_loss_type = str(config.presence_loss_type)
        self.quality_focal_beta = float(config.quality_focal_beta)
        self.quality_target_floor = float(config.quality_target_floor)
        self.anchor_positive_iou_threshold = float(
            config.anchor_positive_iou_threshold
        )
        self.anchor_negative_iou_threshold = float(
            config.anchor_negative_iou_threshold
        )
        self.anchor_force_match = bool(config.anchor_force_match)
        # --- v36 gated boundary/membership loss weights (default 0.0 => inert). ---
        self.v36_membership_weight = float(config.v36_membership_weight)
        self.v36_start_weight = float(config.v36_start_weight)
        self.v36_end_weight = float(config.v36_end_weight)
        self.v36_offset_weight = float(config.v36_offset_weight)
        self.v36_membership_pos_weight = float(config.v36_membership_pos_weight)
        # --- ab02: Start/End boundary supervision family. "cross_entropy" (baseline)
        # keeps per-frame softmax CE; "one_hot_bce" swaps ONLY Start/End to per-position
        # BCEWithLogits (one positive = GT boundary frame). Everything else is unchanged. ---
        self.boundary_loss_type = str(getattr(config, "boundary_loss_type", "cross_entropy"))
        # --- Qwen-HC2F aux/local loss weights ---
        self.set_decoder_aux_weights = [float(w) for w in getattr(config, "set_decoder_aux_weights", [0.25, 0.5, 1.0])]
        self.local_boundary_weight = float(getattr(config, "local_boundary_weight", 0.0))
        self.local_offset_weight = float(getattr(config, "local_offset_weight", 0.0))

    def build_temporal_anchors(
        self,
        num_slots: int,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build ConCor-style multi-scale temporal cells for bridge slots.

        Levels ``[1, 2, 4, 8, 16]`` provide 31 dyadic cells.  When K=32,
        the remaining bridge is a second full-video/global cell.  Repeating
        the global prior is intentional: it preserves the requested K=32 and
        gives global Hungarian matching a spare slot for multiple long events.
        """

        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        anchors: list[tuple[float, float]] = []
        for level in self.anchor_pyramid_levels:
            anchors.extend(
                (cell / level, (cell + 1) / level) for cell in range(level)
            )
        if len(anchors) > num_slots:
            raise ValueError(
                f"Anchor pyramid defines {len(anchors)} cells but K={num_slots}"
            )
        anchors.extend([(0.0, 1.0)] * (num_slots - len(anchors)))
        return torch.tensor(anchors, device=device, dtype=dtype)

    @torch.no_grad()
    def _match_with_ignore(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        presence_logits: torch.Tensor | None = None,
        valid_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if target.numel() == 0:
            empty = torch.empty(0, dtype=torch.long, device=predicted.device)
            return empty, empty, empty
        predicted_float = predicted.float()
        target_float = target.float()
        ignore_indices = torch.empty(
            0, dtype=torch.long, device=predicted.device
        )
        if self.assignment_strategy == "prediction_hungarian":
            l1_cost = torch.cdist(predicted_float, target_float, p=1)
            giou_cost = 1.0 - pairwise_generalized_iou_1d(
                predicted_float,
                target_float,
            )
            cost = self.lambda_l1 * l1_cost + self.lambda_giou * giou_cost
            if self.assignment_presence_cost_weight > 0.0:
                if presence_logits is None or presence_logits.shape != (predicted.shape[0],):
                    raise ValueError(
                        "prediction Hungarian presence cost requires [K] logits"
                    )
                # A high existence probability lowers the cost for every GT;
                # this only resolves which slot becomes the one-to-one match.
                presence_cost = -presence_logits.float().sigmoid()[:, None]
                cost = cost + self.assignment_presence_cost_weight * presence_cost
        elif self.assignment_strategy == "fixed_anchor_hungarian":
            anchors = self.build_temporal_anchors(
                predicted.shape[0],
                device=predicted.device,
            )
            anchor_iou = pairwise_iou_1d(anchors, target_float)
            anchor_centers = anchors.mean(dim=-1)
            target_centers = target_float.mean(dim=-1)
            center_distance = (
                anchor_centers[:, None] - target_centers[None, :]
            ).abs()
            cost = -anchor_iou + self.anchor_center_tiebreak * center_distance
        elif self.assignment_strategy == "fixed_anchor_one_to_many":
            anchors = self.build_temporal_anchors(
                predicted.shape[0],
                device=predicted.device,
            )
            # Frame-v1: overlap for matching is DISCRETE frame IoU -- both the
            # fixed anchor geometry and every GT are mapped onto the SAME per-
            # sample frame grid (valid_length = T) before IoU. Assignment
            # structure, thresholds and force-match are unchanged; the matcher
            # never touches the removed/zeroed L1/GIoU weights.
            if valid_length is None:
                raise ValueError(
                    "fixed_anchor_one_to_many (Frame-v1) requires valid_length"
                )
            a_start, a_end = frame_spans_from_norm_torch(
                anchors[:, 0], anchors[:, 1], int(valid_length)
            )
            g_start, g_end = frame_spans_from_norm_torch(
                target_float[:, 0], target_float[:, 1], int(valid_length)
            )
            anchor_iou = frame_iou_matrix_torch(
                torch.stack((a_start, a_end), dim=-1),
                torch.stack((g_start, g_end), dim=-1),
            )
            best_iou, best_target = anchor_iou.max(dim=1)
            positive_mask = best_iou >= self.anchor_positive_iou_threshold
            ignore_mask = (
                (best_iou >= self.anchor_negative_iou_threshold)
                & ~positive_mask
            )

            if self.anchor_force_match:
                # Unique force matches guarantee at least one positive anchor
                # per GT even when every IoU is below the positive threshold.
                force_rows, force_columns = linear_sum_assignment(
                    (-anchor_iou).detach().cpu().numpy().astype(np.float64, copy=False)
                )
                force_rows = torch.as_tensor(
                    force_rows, dtype=torch.long, device=predicted.device
                )
                force_columns = torch.as_tensor(
                    force_columns, dtype=torch.long, device=predicted.device
                )
                positive_mask[force_rows] = True
                ignore_mask[force_rows] = False
                best_target[force_rows] = force_columns

            prediction_indices = torch.nonzero(
                positive_mask, as_tuple=False
            ).squeeze(1)
            target_indices = best_target[prediction_indices]
            ignore_indices = torch.nonzero(
                ignore_mask, as_tuple=False
            ).squeeze(1)
            return prediction_indices, target_indices, ignore_indices
        else:  # Configuration validation should make this unreachable.
            raise ValueError(f"Unsupported assignment strategy: {self.assignment_strategy}")
        row_indices, column_indices = linear_sum_assignment(
            cost.detach().cpu().numpy().astype(np.float64, copy=False)
        )
        return (
            torch.as_tensor(row_indices, dtype=torch.long, device=predicted.device),
            torch.as_tensor(column_indices, dtype=torch.long, device=predicted.device),
            ignore_indices,
        )

    @torch.no_grad()
    def match(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        presence_logits: torch.Tensor | None = None,
        valid_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prediction_indices, target_indices, _ = self._match_with_ignore(
            predicted, target, presence_logits, valid_length
        )
        return prediction_indices, target_indices

    def forward(
        self,
        predicted_intervals: torch.Tensor,
        presence_logits: torch.Tensor,
        targets: list[torch.Tensor],
        annotation_scopes: list[str] | None = None,
        *,
        membership_logits: torch.Tensor | None = None,
        start_logits: torch.Tensor | None = None,
        end_logits: torch.Tensor | None = None,
        pred_start_idx: torch.Tensor | None = None,
        pred_end_idx: torch.Tensor | None = None,
        temporal_valid_lengths: torch.Tensor | None = None,
        temporal_mask: torch.Tensor | None = None,
    ) -> IntervalLossOutput:
        if predicted_intervals.ndim != 3 or predicted_intervals.shape[-1] != 2:
            raise ValueError(
                f"predicted_intervals must be [B, K, 2], got {predicted_intervals.shape}"
            )
        batch_size, num_slots, _ = predicted_intervals.shape
        if presence_logits.shape != (batch_size, num_slots):
            raise ValueError(
                f"presence_logits must be [B, K], got {presence_logits.shape}"
            )
        if membership_logits is None or start_logits is None or end_logits is None:
            raise ValueError(
                "Frame-v1 criterion requires membership_logits, start_logits and "
                "end_logits from the boundary/membership head"
            )
        if pred_start_idx is None or pred_end_idx is None:
            raise ValueError(
                "Frame-v1 criterion requires the decoded pred_start_idx / pred_end_idx"
            )
        if len(targets) != batch_size:
            raise ValueError(f"Expected {batch_size} target tensors, got {len(targets)}")
        if annotation_scopes is None:
            annotation_scopes = ["complete_set"] * batch_size
        if len(annotation_scopes) != batch_size:
            raise ValueError(
                f"Expected {batch_size} annotation scopes, got {len(annotation_scopes)}"
            )

        device = predicted_intervals.device
        num_frames = membership_logits.shape[-1]
        # Per-sample valid feature length T -- the number of selectable frames.
        # Padding is never supervised, decoded, pooled or scored.
        if temporal_valid_lengths is not None:
            valid_lengths = temporal_valid_lengths.to(device=device, dtype=torch.long).clamp(min=1)
        elif temporal_mask is not None:
            valid_lengths = temporal_mask.sum(dim=1).clamp(min=1).long()
        else:
            valid_lengths = torch.full((batch_size,), num_frames, device=device, dtype=torch.long)
        pos_weight = torch.tensor(
            self.v36_membership_pos_weight, device=device, dtype=torch.float32
        )

        per_sample_presence: list[torch.Tensor] = []
        per_sample_positive: list[torch.Tensor] = []
        per_sample_negative: list[torch.Tensor] = []
        per_sample_positive_probability: list[torch.Tensor] = []
        per_sample_negative_probability: list[torch.Tensor] = []
        mem_terms: list[torch.Tensor] = []
        start_terms: list[torch.Tensor] = []
        end_terms: list[torch.Tensor] = []
        matched_frame_iou_terms: list[torch.Tensor] = []
        total_matched_intervals = 0
        total_negative_slots_supervised = 0
        assignments: list[tuple[torch.Tensor, torch.Tensor]] = []
        presence_targets = torch.zeros_like(presence_logits, dtype=torch.float32)

        matched_spans = {}
        for batch_index, target in enumerate(targets):
            annotation_scope = annotation_scopes[batch_index]
            if annotation_scope not in {
                "complete_set",
                "complete_single",
                "positive_only",
            }:
                raise ValueError(
                    f"Unsupported annotation scope at batch index {batch_index}: "
                    f"{annotation_scope!r}"
                )
            target = target.to(device=device, dtype=torch.float32)
            if target.ndim != 2 or target.shape[-1] != 2:
                raise ValueError(f"Target {batch_index} must be [M, 2], got {target.shape}")
            if target.shape[0] > num_slots:
                raise ValueError(
                    f"Target {batch_index} has {target.shape[0]} intervals but K={num_slots}"
                )
            valid_length = int(valid_lengths[batch_index].item())

            # Anchor<->GT matching on the SAME discrete frame grid.
            prediction_indices, target_indices, ignore_indices = self._match_with_ignore(
                predicted_intervals[batch_index],
                target,
                presence_logits[batch_index],
                valid_length=valid_length,
            )
            assignments.append((prediction_indices, target_indices))
            zero = presence_logits[batch_index].float().sum() * 0.0

            num_matched = prediction_indices.numel()
            total_matched_intervals += num_matched
            if num_matched and self.concor_bce is not None:
                # Match the scalar frame-v1 mapping (FP32 inputs, FP64 arithmetic).
                gt = frame_spans_from_norm_torch(target[:, 0].double(), target[:, 1].double(), valid_length)
                spans = torch.stack(gt, dim=-1)
                matched_spans[batch_index] = spans
                pred = torch.stack((pred_start_idx[batch_index], pred_end_idx[batch_index]), dim=-1)
                frame_iou_tensor = frame_iou_matrix_torch(pred, spans)[prediction_indices, target_indices]
            elif num_matched:
                frame_index = torch.arange(valid_length, device=device)
                sample_mem: list[torch.Tensor] = []
                sample_start: list[torch.Tensor] = []
                sample_end: list[torch.Tensor] = []
                frame_ious: list[float] = []
                for slot, gt_index in zip(
                    prediction_indices.tolist(), target_indices.tolist()
                ):
                    # Unified discrete label mapping for this matched GT.
                    gt_s, gt_e = frame_span_from_norm(
                        float(target[gt_index, 0].item()),
                        float(target[gt_index, 1].item()),
                        valid_length,
                    )
                    # Start / End boundary supervision on the SAME FP32 raw logits,
                    # sliced to the valid frames. gt_s / gt_e come from the shared
                    # frame_span_from_norm mapping (unchanged for both settings).
                    start_slot = start_logits[batch_index, slot, :valid_length].float()
                    end_slot = end_logits[batch_index, slot, :valid_length].float()
                    if self.boundary_loss_type == "one_hot_bce":
                        # ab02: independent per-position 0/1 supervision. Exactly one
                        # positive per branch -- the GT start (resp. end) frame -- and
                        # T_valid-1 negatives; a single-frame event legally has start and
                        # end positive at the same index. reduction="mean" gives
                        # (1 / T_valid) * sum_t BCEWithLogits directly on the raw logits
                        # (no pre-sigmoid, no temporal softmax, no pos_weight/focal).
                        start_target = (frame_index == gt_s).float()
                        end_target = (frame_index == gt_e).float()
                        sample_start.append(
                            F.binary_cross_entropy_with_logits(
                                start_slot, start_target, reduction="mean",
                            )
                        )
                        sample_end.append(
                            F.binary_cross_entropy_with_logits(
                                end_slot, end_target, reduction="mean",
                            )
                        )
                    else:  # "cross_entropy" (baseline): per-frame softmax classification CE.
                        sample_start.append(
                            F.cross_entropy(
                                start_slot.unsqueeze(0),
                                torch.tensor([gt_s], device=device),
                            )
                        )
                        sample_end.append(
                            F.cross_entropy(
                                end_slot.unsqueeze(0),
                                torch.tensor([gt_e], device=device),
                            )
                        )
                    # Membership: BCE over valid frames; target = 1 on the closed
                    # GT frame span [gt_s, gt_e] (from THIS matched GT, not a union).
                    membership_target = (
                        (frame_index >= gt_s) & (frame_index <= gt_e)
                    ).float()
                    membership_slot = membership_logits[
                        batch_index, slot, :valid_length
                    ].float()
                    sample_mem.append(
                        F.binary_cross_entropy_with_logits(
                            membership_slot,
                            membership_target,
                            pos_weight=pos_weight,
                            reduction="mean",
                        )
                    )
                    # Presence quality target = frame IoU(predicted span, GT span),
                    # discrete and detached (integer indices carry no gradient).
                    ps = int(pred_start_idx[batch_index, slot].item())
                    pe = int(pred_end_idx[batch_index, slot].item())
                    frame_ious.append(frame_iou(ps, pe, gt_s, gt_e))

                mem_terms.append(torch.stack(sample_mem).mean())
                start_terms.append(torch.stack(sample_start).mean())
                end_terms.append(torch.stack(sample_end).mean())

                frame_iou_tensor = torch.tensor(
                    frame_ious, device=device, dtype=torch.float32
                )

            if num_matched:
                matched_frame_iou_terms.append(frame_iou_tensor.sum())
                if self.presence_loss_type == "quality_focal":
                    matched_presence_targets = (
                        self.quality_target_floor
                        + (1.0 - self.quality_target_floor) * frame_iou_tensor
                    )
                elif self.matched_presence_target == "hard":
                    matched_presence_targets = torch.ones_like(frame_iou_tensor)
                else:
                    matched_presence_targets = (
                        self.matched_presence_floor
                        + (1.0 - self.matched_presence_floor) * frame_iou_tensor
                    )
                presence_targets[batch_index, prediction_indices] = matched_presence_targets

            positive_mask = torch.zeros(
                num_slots, dtype=torch.bool, device=presence_logits.device
            )
            positive_mask[prediction_indices] = True
            ignore_mask = torch.zeros_like(positive_mask)
            ignore_mask[ignore_indices] = True
            negative_mask = ~positive_mask & ~ignore_mask

            logits_float = presence_logits[batch_index].float()
            targets_float = presence_targets[batch_index].clone()
            if self.presence_loss_type == "quality_focal":
                probabilities = logits_float.sigmoid()
                elementwise_presence = F.binary_cross_entropy_with_logits(
                    logits_float, targets_float, reduction="none"
                ) * (targets_float - probabilities).abs().pow(self.quality_focal_beta)
            elif self.presence_loss_type == "bce":
                probabilities = logits_float.sigmoid()
                elementwise_presence = F.binary_cross_entropy_with_logits(
                    logits_float, targets_float, reduction="none"
                )
            else:  # Configuration validation should make this unreachable.
                raise ValueError(
                    f"Unsupported presence loss type: {self.presence_loss_type}"
                )

            if positive_mask.any():
                positive_loss = elementwise_presence[positive_mask].mean()
                positive_probability = probabilities[positive_mask].mean()
            else:
                positive_loss = zero
                positive_probability = zero

            if annotation_scope == "positive_only":
                # Incomplete annotation: never treat unmatched slots as negatives.
                negative_loss = zero
                presence_loss = positive_loss
            else:
                if negative_mask.any():
                    total_negative_slots_supervised += int(negative_mask.sum())
                    negative_loss = elementwise_presence[negative_mask].mean()
                    negative_probability = probabilities[negative_mask].mean()
                else:
                    negative_loss = zero
                    negative_probability = zero
                if self.presence_loss_type == "quality_focal":
                    supervised_mask = positive_mask | negative_mask
                    presence_loss = elementwise_presence[supervised_mask].sum() / max(
                        int(positive_mask.sum()), 1
                    )
                elif self.presence_reduction == "all_slots_mean":
                    presence_loss = F.binary_cross_entropy_with_logits(
                        presence_logits[batch_index].float(),
                        presence_targets[batch_index].clone(),
                        reduction="mean",
                    )
                elif self.presence_reduction == "balanced_groups":
                    presence_loss = (
                        self.presence_positive_weight * positive_loss
                        + self.presence_negative_weight * negative_loss
                    )
                else:  # Configuration validation should make this unreachable.
                    raise ValueError(
                        f"Unsupported presence reduction: {self.presence_reduction}"
                    )

            per_sample_presence.append(presence_loss)
            per_sample_positive.append(positive_loss)
            per_sample_negative.append(negative_loss)
            per_sample_positive_probability.append(positive_probability)
            per_sample_negative_probability.append(
                negative_probability if annotation_scope != "positive_only" else zero
            )

        auxiliary_zero = presence_logits.float().sum() * 0.0
        presence_loss = torch.stack(per_sample_presence).mean()
        presence_positive_loss = torch.stack(per_sample_positive).mean()
        presence_negative_loss = torch.stack(per_sample_negative).mean()
        mean_positive_probability = torch.stack(per_sample_positive_probability).mean()
        mean_negative_probability = torch.stack(per_sample_negative_probability).mean()
        if matched_spans:
            membership_loss, start_loss, end_loss = self.concor_bce(
                membership_logits, start_logits, end_logits, assignments, matched_spans, valid_lengths
            )
        else:
            membership_loss = torch.stack(mem_terms).mean() if mem_terms else auxiliary_zero
            start_loss = torch.stack(start_terms).mean() if start_terms else auxiliary_zero
            end_loss = torch.stack(end_terms).mean() if end_terms else auxiliary_zero
        if matched_frame_iou_terms:
            mean_matched_frame_iou = torch.stack(matched_frame_iou_terms).sum() / max(
                total_matched_intervals, 1
            )
        else:
            mean_matched_frame_iou = auxiliary_zero

        # --- The four losses, in two groups. Interval (L1/GIoU) and Offset are
        # gone entirely; nothing else enters the total. Weights default to 1.0. ---
        start_contrib = self.v36_start_weight * start_loss
        end_contrib = self.v36_end_weight * end_loss
        membership_contrib = self.v36_membership_weight * membership_loss
        presence_contrib = self.lambda_presence * presence_loss
        boundary_loss = start_contrib + end_contrib          # L_boundary (record only)
        relevance_loss = membership_contrib + presence_contrib  # L_relevance (record only)
        total = boundary_loss + relevance_loss                # L_total

        return IntervalLossOutput(
            loss=total,
            start_loss=start_loss,
            end_loss=end_loss,
            membership_loss=membership_loss,
            presence_loss=presence_loss,
            start_contrib=start_contrib,
            end_contrib=end_contrib,
            membership_contrib=membership_contrib,
            presence_contrib=presence_contrib,
            boundary_loss=boundary_loss,
            relevance_loss=relevance_loss,
            presence_positive_loss=presence_positive_loss,
            presence_negative_loss=presence_negative_loss,
            mean_matched_frame_iou=mean_matched_frame_iou,
            mean_positive_probability=mean_positive_probability,
            mean_negative_probability=mean_negative_probability,
            positive_slots=total_matched_intervals,
            negative_slots_supervised=total_negative_slots_supervised,
            assignments=assignments,
            presence_targets=presence_targets,
        )
