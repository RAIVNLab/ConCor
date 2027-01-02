"""Distributed synchronization, optimizer, loss and resume state for online GAM workers."""

from __future__ import annotations

import json
import math
import os
import random
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vlm_grounding.evaluation.gam.predictions import move_model_inputs


def wait_for_last_microbatch(group, device, timeout_seconds=7200):
    """Finish uneven local accumulation before entering synchronized backward."""
    if dist.get_backend(group) != "gloo":
        raise ValueError("Epoch-tail coordination must use a CPU Gloo group")
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    dist.monitored_barrier(group=group, timeout=timedelta(seconds=timeout_seconds), wait_all_ranks=True)


def make_optimizer(model, config):
    groups: dict[tuple[str, bool], list[torch.nn.Parameter]] = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("backbone."):
            family = "backbone"
        elif name.startswith("spatial_pooler."):
            # Third family so the pooler gets its own configured rate (training.pooler_lr)
            # instead of silently inheriting head_lr, and so the rate is visible in the logs.
            family = "pooler"
        else:
            family = "head"
        no_decay = (
            parameter.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            # The learned spatial queries are token-like parameters, exactly like
            # moment_tokens, which the reference recipe also excludes from weight decay.
            or name == "moment_tokens"
            or name == "spatial_pooler.queries"
        )
        groups.setdefault((family, no_decay), []).append(parameter)

    family_lr = {
        "backbone": config.training.backbone_lr,
        "head": config.training.head_lr,
        "pooler": getattr(config.training, "pooler_lr", config.training.head_lr),
    }
    optimizer_groups = []
    for (family, no_decay), parameters in groups.items():
        optimizer_groups.append(
            {
                "params": parameters,
                "lr": family_lr[family],
                "weight_decay": 0.0 if no_decay else config.training.weight_decay,
                "group_name": f"{family}_{'no_decay' if no_decay else 'decay'}",
            }
        )
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(
        optimizer_groups,
        betas=(0.9, 0.999),
        eps=1e-8,
        fused=fused,
    )


def make_scheduler(optimizer, total_steps: int, training_config):
    default_warmup_steps = int(round(total_steps * training_config.warmup_ratio))

    def learning_rate_multiplier(step: int, warmup_steps: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    lambdas = []
    configured_by_family = {
        "backbone": training_config.backbone_warmup_steps,
        "head": training_config.head_warmup_steps,
        "pooler": getattr(training_config, "pooler_warmup_steps", None),
    }
    for group in optimizer.param_groups:
        family = str(group["group_name"]).split("_", 1)[0]
        configured = configured_by_family.get(family, training_config.head_warmup_steps)
        warmup_steps = default_warmup_steps if configured is None else configured
        lambdas.append(lambda step, warmup_steps=warmup_steps: learning_rate_multiplier(step, warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambdas)


def criterion_output(model, criterion, batch, device):
    out = model(**move_model_inputs(batch, device))
    return criterion(
        out.intervals,
        out.presence_logits,
        [t.to(device, non_blocking=True) for t in batch["targets"]],
        annotation_scopes=batch["annotation_scope"],
        membership_logits=out.membership_logits,
        start_logits=out.start_logits,
        end_logits=out.end_logits,
        pred_start_idx=out.pred_start_idx,
        pred_end_idx=out.pred_end_idx,
        temporal_valid_lengths=out.temporal_valid_lengths,
        temporal_mask=out.temporal_mask,
    )


def weighted_loss(loss, batch, logical_samples, logical_positives):
    # V9 averages localization over positive samples and presence over all samples.
    # Separate denominators preserve that objective when splitting a logical batch.
    positive = sum(int(t.numel() > 0) for t in batch["targets"])
    return (loss.start_contrib + loss.end_contrib + loss.membership_contrib) * positive / max(
        logical_positives, 1
    ) + loss.presence_contrib * len(batch["targets"]) / max(logical_samples, 1)


class TrainingObjective(torch.nn.Module):
    def __init__(self, model, criterion):
        super().__init__()
        self.model = model
        self.criterion = criterion

    def forward(self, batch, logical_samples, logical_positives, scale):
        loss = criterion_output(self.model, self.criterion, batch, next(self.model.parameters()).device)
        total = weighted_loss(loss, batch, logical_samples, logical_positives) * scale
        # Diagnostics use exactly the same positive/all-sample denominators as
        # the objective. Detaching makes logging unable to change gradients.
        positive = sum(int(t.numel() > 0) for t in batch["targets"])
        factors = [positive / max(logical_positives, 1)] * 3 + [len(batch["targets"]) / max(logical_samples, 1)]
        raw = [loss.start_loss, loss.end_loss, loss.membership_loss, loss.presence_loss]
        weighted = [loss.start_contrib, loss.end_contrib, loss.membership_contrib, loss.presence_contrib]
        values = torch.stack(
            [v.detach().double() * f * scale for values in (raw, weighted) for v, f in zip(values, factors)]
        )
        return total, values


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def local_rng(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"], device)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic_torch_save(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _tensors_to_cpu(value: Any) -> Any:
    """Copy tensors in a checkpoint tree to CPU while preserving its containers."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        converted = value.__class__()
        for key, item in value.items():
            converted[key] = _tensors_to_cpu(item)
        if hasattr(value, "_metadata"):
            converted._metadata = _tensors_to_cpu(value._metadata)
        return converted
    if isinstance(value, list):
        return [_tensors_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        converted_items = tuple(_tensors_to_cpu(item) for item in value)
        if hasattr(value, "_fields"):
            return value.__class__(*converted_items)
        return converted_items
    return value
