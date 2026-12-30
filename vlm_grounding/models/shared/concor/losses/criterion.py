# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""The training objective of ConCor-1 and ConCor-2.

`ConCorCriterion` turns the outputs of `ConCorModel` and the labels of a batch into the
loss terms

    presence          presence (and quality) logits of the object bridge tokens
    mask              point-sampled BCE + Dice of the instance masks
    text              BCE of the text masks of the object bridge tokens
    action_presence   presence (and alignment) logits of the action bridge tokens
    action_text       BCE of the text masks of the action bridge tokens
    action_temporal   per-frame BCE of the temporal masks

and combines them under one of two normalizations:

* `sample` (ConCor-2): every term is a mean over *samples*. A sample's term is the mean
  over its own bridge tokens (or 2-D masks), and the step objective divides the sum of
  these per-sample means by the number of samples of the whole optimizer step (all
  micro-batches of the accumulation window, all processes) that carry the term. Samples
  with many instances therefore weigh as much as samples with few, and a term that only
  few samples carry (the action terms) is not diluted by the other samples.
* `instance` (ConCor-1): every term is a mean over the bridge tokens (or 2-D masks) of the
  micro-batch, and the step objective is the mean over the micro-batches of the
  accumulation window. The number of 2-D masks that normalizes the `mask` term is averaged
  over the processes of a distributed run.

A training step looks like this (one process shown):

    counts = sum(criterion.count_valid_samples(batch) for batch in micro_batches)
    counts = <sum of `counts` over all processes>
    for batch in micro_batches:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(...)
        loss = criterion(output, batch)                     # padded batch
        # packed row: sum(criterion(group, criterion.select_group_labels(batch, index))
        #                 for group, index in zip(output.groups, batch["head_groups"]))
        criterion.step_objective(loss, counts, world_size, grad_accum_steps).backward()
    optimizer.step()

The criterion is called outside `torch.autocast`: it casts the logits it gathers to float32
and computes every loss in float32. The point sampler of the mask loss draws from the
default random generator of the logits' device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch

from vlm_grounding.models.shared.concor.losses.action import action_presence_loss
from vlm_grounding.models.shared.concor.losses.point_mask import point_mask_loss
from vlm_grounding.models.shared.concor.losses.presence import (
    action_quality_targets,
    object_quality_targets,
    presence_bce_loss,
    presence_quality_loss,
    quality_owners,
)
from vlm_grounding.models.shared.concor.losses.targets import SUPERVISION_TERMS, bridge_owners, supervision_valid_masks
from vlm_grounding.models.shared.concor.losses.text import text_mask_loss
from vlm_grounding.models.shared.hf.configuration_concor import ConCorConfig
from vlm_grounding.models.shared.temporal import action_temporal_mask_loss

if TYPE_CHECKING:
    from vlm_grounding.models.shared.hf.modeling_concor import ConCorOutput

LOSS_NORMALIZATIONS: Tuple[str, ...] = ("sample", "instance")

# Batch entries with one item per sample that the losses read.
GROUP_LABEL_KEYS: Tuple[str, ...] = (
    "num_instances",
    "bridge_assignment",
    "presence_loss_mask",
    "object_loss_mask",
    "text_mask_labels",
    "gt_masks",
    "mask_sizes",
    "visual_grid_thw",
    "text_token_char_offsets",
    "presence_iou_candidates",
    "num_actions",
    "action_assignment",
    "action_loss_mask",
    "action_text_mask_labels",
    "action_temporal_labels",
)


@dataclass(frozen=True)
class LossWeights:
    """Weights of the loss terms (defaults: ConCor-2; ConCor-1 uses `text=1.0`).

    `mask_bce` and `mask_dice` weigh the two parts of the `mask` term.
    """

    presence: float = 2.0
    mask_bce: float = 2.0
    mask_dice: float = 0.5
    text: float = 2.0
    action_presence: float = 2.0
    action_text: float = 2.0
    action_temporal: float = 2.0

    def __post_init__(self) -> None:
        for name, value in self.__dict__.items():
            if not value >= 0.0:
                raise ValueError(f"Loss weight {name} must be non-negative, got {value}")


@dataclass
class LossOutput:
    """Losses of one padded batch, one head group of a packed row, or a sum of head groups.

    Attributes:
        terms: the weighted loss terms. Under `sample` normalization every term is the sum
            of per-sample means over the samples at hand; under `instance` normalization
            it is the mean over the micro-batch.
        participation: a zero-valued function of every model output, which keeps all
            parameters in the autograd graph when a term has no supervision (needed by
            `DistributedDataParallel`).
        total: sum of the terms and of `participation`. Under `instance` normalization
            this is the loss of the micro-batch; under `sample` normalization it is not
            normalized. Use `ConCorCriterion.step_objective` for the value to backpropagate.
        diagnostics: detached scalars for logging, all additive over head groups,
            micro-batches and processes. For the quality presence heads: the number of
            bridge tokens that are compared with a ground-truth row and the sums of their
            quality targets (`summarize_diagnostics` turns them into means).

    Two outputs can be added, which adds every field: the loss of a packed row is the sum
    of the losses of its head groups.
    """

    terms: Dict[str, torch.Tensor]
    participation: torch.Tensor
    total: torch.Tensor
    diagnostics: Dict[str, torch.Tensor] = field(default_factory=dict)

    def __add__(self, other: "LossOutput") -> "LossOutput":
        if not isinstance(other, LossOutput):
            return NotImplemented
        terms = dict(self.terms)
        for name, value in other.terms.items():
            terms[name] = terms[name] + value if name in terms else value
        diagnostics = dict(self.diagnostics)
        for name, value in other.diagnostics.items():
            diagnostics[name] = diagnostics[name] + value if name in diagnostics else value
        return LossOutput(
            terms=terms,
            participation=self.participation + other.participation,
            total=self.total + other.total,
            diagnostics=diagnostics,
        )

    def __radd__(self, other: Any) -> "LossOutput":
        # Lets `sum(...)` start from 0.
        if isinstance(other, (int, float)) and other == 0:
            return self
        return NotImplemented


def summarize_diagnostics(diagnostics: Mapping[str, Union[torch.Tensor, float]]) -> Dict[str, float]:
    """Mean quality targets from (accumulated) `LossOutput.diagnostics`.

    Returns `mask_iou` and `text_iou` (object bridge tokens) and `action_temporal_iou` and
    `action_text_iou` (action bridge tokens): the mean IoU between the predictions of the
    bridge tokens that are compared with a ground-truth row and that row. Only the entries
    whose sums are present are returned.
    """
    means = {}
    for count_name, names in (
        ("num_compared_bridge_tokens", ("mask_iou", "text_iou")),
        ("num_compared_action_tokens", ("action_temporal_iou", "action_text_iou")),
    ):
        if count_name not in diagnostics:
            continue
        count = max(float(diagnostics[count_name]), 1.0)
        for name in names:
            means[name] = float(diagnostics[f"{name}_sum"]) / count
    return means


class ConCorCriterion:
    """Training losses of a ConCor model.

    Args:
        config: configuration of the model that is trained. The criterion reads the
            presence head types, whether the model has action bridge tokens, and the size
            of a mask cell.
        weights: weights of the loss terms.
        normalization: `sample` or `instance`, see the module documentation.

    `instance` normalization is defined on padded batches only. It averages the number of
    masks over the processes with one all-reduce per call, which every process has to
    issue equally often; the number of head groups of a packed row differs between
    processes. Train with `sample` normalization when sequence packing is on.
    """

    def __init__(
        self,
        config: ConCorConfig,
        weights: Optional[LossWeights] = None,
        normalization: str = "sample",
    ):
        if normalization not in LOSS_NORMALIZATIONS:
            raise ValueError(f"normalization must be one of {LOSS_NORMALIZATIONS}, got {normalization!r}")
        if config.patch_size % config.mask_cell_size != 0:
            raise ValueError(
                f"The mask cell size {config.mask_cell_size} does not divide the patch size {config.patch_size}."
            )
        self.weights = LossWeights() if weights is None else weights
        self.normalization = normalization
        self.presence_head_type = config.presence_head_type
        self.has_action_tokens = config.has_action_tokens
        self.action_presence_head_type = config.action_presence_head_type if config.has_action_tokens else None
        self.num_action_tokens = config.num_action_tokens
        self.patch_size = config.patch_size
        self.mask_cell_size = config.mask_cell_size

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(normalization={self.normalization!r}, weights={self.weights}, "
            f"presence_head_type={self.presence_head_type!r}, "
            f"action_presence_head_type={self.action_presence_head_type!r})"
        )

    # ── losses of one batch ──────────────────────────────────────────────────

    def __call__(self, output: ConCorOutput, labels: Mapping[str, Any]) -> LossOutput:
        """Loss terms of one padded batch or of one head group of a packed row.

        Args:
            output: model outputs for `B` samples.
            labels: the per-sample labels of the same `B` samples: a padded batch, or the
                result of `select_group_labels` for a head group. Tensors may be on any
                device.

        Entries of `labels` (`Q` object bridge tokens, `A` action bridge tokens):

            num_instances             (B,)
            bridge_assignment         (B, max_instances) bridge token of every instance, -1 = none
            presence_loss_mask        (B, Q) 0 for samples without object annotation
            text_mask_labels          (B, max_instances, N_text), -100 = ignore
            gt_masks                  list of B uint8 tensors (n_b, T_b, H_b, W_b)
            mask_sizes                (B, 2) height and width of the ground-truth masks
            visual_grid_thw           (B, 3) frames and patch-grid height / width
            text_token_char_offsets   list of B lists of (start, end); quality heads only
            presence_iou_candidates   (B, Q); `presence_iou` head only
            num_actions               (B,)
            action_assignment         (B, max_actions)
            action_loss_mask          (B,) 1 for samples with action annotation
            action_text_mask_labels   (B, max_actions, N_text)
            action_temporal_labels    (B, max_actions, T)

        The action entries are read for models with action bridge tokens only.
        """
        per_sample = self.normalization == "sample"
        if not per_sample and output.sample_index is not None:
            raise ValueError(
                "`instance` normalization is defined on padded batches only; "
                "use normalization='sample' with sequence packing."
            )
        weights = self.weights
        device = output.mask_logits.device

        def on_device(key: str) -> torch.Tensor:
            return labels[key].to(device, non_blocking=True)

        # The mask loss and the quality targets read the same ground-truth masks.
        gt_masks = [masks.to(device, non_blocking=True) for masks in labels["gt_masks"]]
        mask_sizes = on_device("mask_sizes")
        visual_grid_thw = on_device("visual_grid_thw")
        num_frames = visual_grid_thw[:, 0]
        prediction_shapes = (visual_grid_thw[:, 1:3].long() * self.patch_size) // self.mask_cell_size

        num_instances = on_device("num_instances")
        bridge_assignment = on_device("bridge_assignment")
        presence_loss_mask = on_device("presence_loss_mask").to(torch.float32)
        text_mask_labels = on_device("text_mask_labels")

        # ── object bridge tokens ──
        owner = bridge_owners(output.mask_logits.shape[1], num_instances, bridge_assignment)
        presence_labels = (owner >= 0).to(torch.float32)
        presence = weights.presence * presence_bce_loss(
            output.presence_head_logits[..., 0], presence_labels, presence_loss_mask, per_sample
        )

        sample_index, bridge_index = presence_labels.nonzero(as_tuple=True)
        label_rows = owner[sample_index, bridge_index]
        mask = point_mask_loss(
            mask_logits=output.mask_logits[sample_index, bridge_index],
            prediction_shapes=prediction_shapes[sample_index],
            gt_masks=[
                gt_masks[sample][row] for sample, row in zip(sample_index.tolist(), label_rows.tolist(), strict=True)
            ],
            gt_sizes=mask_sizes[sample_index],
            num_frames=num_frames[sample_index],
            sample_index=sample_index,
            per_sample=per_sample,
            bce_weight=weights.mask_bce,
            dice_weight=weights.mask_dice,
        )
        total = presence + mask

        text = weights.text * text_mask_loss(output.text_mask_logits, text_mask_labels, owner, per_sample)
        total = total + text

        diagnostics: Dict[str, torch.Tensor] = {}
        if self.presence_head_type != "presence":
            candidates = on_device("presence_iou_candidates") if self.presence_head_type == "presence_iou" else None
            compared = quality_owners(owner, candidates)
            mask_iou, text_iou = object_quality_targets(
                compared,
                output.mask_logits,
                prediction_shapes,
                gt_masks,
                mask_sizes,
                num_frames,
                output.text_mask_logits,
                text_mask_labels,
                labels["text_token_char_offsets"],
            )
            quality = weights.presence * presence_quality_loss(
                self.presence_head_type,
                output.presence_head_logits,
                presence_labels,
                presence_loss_mask,
                compared,
                mask_iou,
                text_iou,
                per_sample,
            )
            total = total + quality
            presence = presence + quality
            is_compared = compared >= 0
            diagnostics["num_compared_bridge_tokens"] = is_compared.sum()
            diagnostics["mask_iou_sum"] = (mask_iou * is_compared).sum()
            diagnostics["text_iou_sum"] = (text_iou * is_compared).sum()

        terms = {"presence": presence, "mask": mask, "text": text}

        # ── action bridge tokens ──
        if self.has_action_tokens:
            num_actions = on_device("num_actions")
            action_assignment = on_device("action_assignment")
            action_loss_mask = on_device("action_loss_mask")
            action_text_mask_labels = on_device("action_text_mask_labels")
            action_temporal_labels = on_device("action_temporal_labels")

            batch_size, num_action_tokens = output.action_presence_head_logits.shape[:2]
            action_owner = bridge_owners(num_action_tokens, num_actions, action_assignment)
            action_labels = (action_owner >= 0).to(torch.float32)
            action_presence = action_presence_loss(
                output.action_presence_head_logits[..., 0], action_labels, action_loss_mask, per_sample
            )
            if self.action_presence_head_type == "presence_alignment":
                temporal_iou, action_text_iou = action_quality_targets(
                    action_owner,
                    output.action_temporal_mask_logits,
                    action_temporal_labels,
                    output.frame_mask,
                    output.action_text_mask_logits,
                    action_text_mask_labels,
                    labels["text_token_char_offsets"],
                )
                action_presence = action_presence + presence_quality_loss(
                    "presence_alignment",
                    output.action_presence_head_logits,
                    action_labels,
                    action_loss_mask.to(torch.float32).unsqueeze(1).expand(batch_size, num_action_tokens),
                    action_owner,
                    temporal_iou,
                    action_text_iou,
                    per_sample,
                )
                is_compared = action_owner >= 0
                diagnostics["num_compared_action_tokens"] = is_compared.sum()
                diagnostics["action_temporal_iou_sum"] = (temporal_iou * is_compared).sum()
                diagnostics["action_text_iou_sum"] = (action_text_iou * is_compared).sum()
            action_text = text_mask_loss(
                output.action_text_mask_logits, action_text_mask_labels, action_owner, per_sample
            )
            action_temporal = weights.action_temporal * action_temporal_mask_loss(
                output.action_temporal_mask_logits,
                action_temporal_labels,
                action_owner,
                output.frame_mask,
                action_loss_mask,
                per_sample,
            )
            total = (
                total + weights.action_presence * action_presence + weights.action_text * action_text + action_temporal
            )
            terms["action_presence"] = weights.action_presence * action_presence
            terms["action_text"] = weights.action_text * action_text
            terms["action_temporal"] = action_temporal

        participation = self._participation(output)
        total = total + participation
        return LossOutput(terms=terms, participation=participation, total=total, diagnostics=diagnostics)

    @staticmethod
    def _participation(output: ConCorOutput) -> torch.Tensor:
        """Zero times the sum of every output: all head parameters stay in the autograd graph."""
        participation = 0.0 * output.presence_logits.sum()
        participation = participation + 0.0 * output.mask_logits.sum()
        participation = participation + 0.0 * output.text_mask_logits.sum()
        for tensor in (
            output.frame_features,
            output.action_presence_logits,
            output.action_presence_head_logits,
            output.action_text_mask_logits,
            output.action_temporal_mask_logits,
        ):
            if tensor is not None:
                participation = participation + 0.0 * tensor.sum()
        return participation

    # ── normalization over the optimizer step ────────────────────────────────

    def count_valid_samples(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """How many samples of a batch (padded batch or packed row) carry each loss term.

        Reads labels only, so it can run before the forward pass. Returns a
        `(len(SUPERVISION_TERMS),)` int64 tensor in the order of `SUPERVISION_TERMS`.
        Under `sample` normalization, sum it over the micro-batches of the optimizer step
        and over all processes and pass the result to `step_objective`.
        """
        masks = supervision_valid_masks(
            num_instances=batch["num_instances"],
            bridge_assignment=batch["bridge_assignment"],
            presence_loss_mask=batch["presence_loss_mask"],
            text_mask_labels=batch["text_mask_labels"],
            num_frames=batch["visual_grid_thw"][:, 0],
            num_action_tokens=self.num_action_tokens,
            num_actions=batch.get("num_actions"),
            action_assignment=batch.get("action_assignment"),
            action_loss_mask=batch.get("action_loss_mask"),
            action_text_mask_labels=batch.get("action_text_mask_labels"),
            action_temporal_labels=batch.get("action_temporal_labels"),
        )
        return torch.stack([masks[term].sum() for term in SUPERVISION_TERMS]).to(device="cpu", dtype=torch.long)

    def step_objective(
        self,
        loss: LossOutput,
        step_valid_counts: Optional[Union[torch.Tensor, Sequence[int], Mapping[str, int]]] = None,
        world_size: int = 1,
        grad_accum_steps: int = 1,
    ) -> torch.Tensor:
        """The value to backpropagate for one micro-batch (a padded batch or a packed row).

        `sample` normalization: term `k` is divided by `N_k`, the number of samples of the
        whole optimizer step that carry it (`step_valid_counts`: `count_valid_samples`
        summed over the micro-batches of the step and over all processes, as a vector in
        the order of `SUPERVISION_TERMS` or as a mapping from term to count), and
        multiplied by `world_size`, because `DistributedDataParallel` averages the
        gradients of the processes. The accumulated gradient of the step is then

            sum_k 1 / N_k * sum_{samples i that carry k} grad(weight_k * loss_ik).

        A term that no sample of the step carries is exactly zero in every micro-batch.
        `grad_accum_steps` is not used.

        `instance` normalization: `loss.total / grad_accum_steps`; the gradient of the step
        is the mean over its micro-batches and processes. `step_valid_counts` and
        `world_size` are not used.
        """
        if self.normalization == "instance":
            return loss.total / grad_accum_steps
        if step_valid_counts is None:
            raise ValueError("`sample` normalization needs the valid-sample counts of the optimizer step.")
        if isinstance(step_valid_counts, Mapping):
            counts = {name: int(step_valid_counts[name]) for name in SUPERVISION_TERMS}
        else:
            counts = dict(zip(SUPERVISION_TERMS, (int(count) for count in step_valid_counts), strict=True))
        objective = loss.participation
        for name, value in loss.terms.items():
            objective = objective + value * (float(world_size) / float(max(counts[name], 1)))
        return objective

    # ── packed rows ──────────────────────────────────────────────────────────

    @staticmethod
    def select_group_labels(
        batch: Mapping[str, Any], sample_index: Union[torch.Tensor, Sequence[int]]
    ) -> Dict[str, Any]:
        """The labels of the samples of one head group of a packed row.

        Args:
            batch: a packed row.
            sample_index: positions of the group's samples in the row: an entry of
                `batch["head_groups"]`, or `ConCorOutput.sample_index`.

        Returns:
            The per-sample label entries of `batch`, restricted to these samples in this
            order. Sequence tensors (token ids, token masks, pixel values) are left out.
        """
        index = torch.as_tensor(sample_index, dtype=torch.long, device="cpu")
        positions = index.tolist()
        # A group with all samples in order needs no copy.
        whole_row = positions == list(range(batch["num_instances"].shape[0]))
        labels: Dict[str, Any] = {}
        for key in GROUP_LABEL_KEYS:
            value = batch.get(key)
            if torch.is_tensor(value):
                labels[key] = value if whole_row else value[index]
            elif isinstance(value, (list, tuple)):
                labels[key] = [value[position] for position in positions]
        return labels


__all__ = [
    "ConCorCriterion",
    "GROUP_LABEL_KEYS",
    "LOSS_NORMALIZATIONS",
    "LossOutput",
    "LossWeights",
    "summarize_diagnostics",
]
