# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Optimizer and learning-rate schedule.

AdamW with three learning rates: the segmentation heads, the presence heads and the
backbone. Every group follows the same schedule, a linear warmup from zero followed by a
cosine decay to `final_ratio` times its peak.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List

import torch

ADAMW_BETAS = (0.9, 0.95)
ADAMW_EPS = 1e-6

# Parameter-name prefixes of the presence heads; every other non-backbone parameter is a head.
_PRESENCE_PREFIXES = ("presence_head.", "action_presence_head.")
_BACKBONE_PREFIX = "backbone."


@dataclass
class LearningRates:
    """Peak learning rates of the three parameter groups."""

    heads: float = 4e-4
    presence_heads: float = 4e-4
    backbone: float = 5e-5


def parameter_group_name(parameter_name: str) -> str:
    """Parameter group (`heads`, `presence_heads` or `backbone`) of a model parameter."""
    if parameter_name.startswith(_BACKBONE_PREFIX):
        return "backbone"
    if parameter_name.startswith(_PRESENCE_PREFIXES):
        return "presence_heads"
    return "heads"


def build_optimizer(model: torch.nn.Module, learning_rates: LearningRates, fused: bool = False) -> torch.optim.AdamW:
    """AdamW over the trainable parameters of `model`, without weight decay.

    `fused=True` updates the parameters in place with one kernel per group. It avoids the
    temporaries of the default implementation, which matters for the 2B and 4B backbones,
    and is not bit-identical to it.
    """
    grouped: Dict[str, List[torch.nn.Parameter]] = {"heads": [], "presence_heads": [], "backbone": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            grouped[parameter_group_name(name)].append(parameter)

    peak = {
        "heads": learning_rates.heads,
        "presence_heads": learning_rates.presence_heads,
        "backbone": learning_rates.backbone,
    }
    param_groups = [
        {
            "name": name,
            "params": parameters,
            "lr": peak[name],
            "peak_lr": peak[name],
            "betas": ADAMW_BETAS,
            "eps": ADAMW_EPS,
            "weight_decay": 0.0,
        }
        for name, parameters in grouped.items()
        if parameters
    ]
    if fused:
        return torch.optim.AdamW(param_groups, fused=True)
    return torch.optim.AdamW(param_groups)


def cosine_with_warmup(peak_lr: float, step: int, max_steps: int, warmup_steps: int, final_ratio: float) -> float:
    """Learning rate at optimizer step `step`.

    Linear from 0 to `peak_lr` over `warmup_steps`, then a cosine from `peak_lr` to
    `final_ratio * peak_lr` at `max_steps`.
    """
    final_lr = peak_lr * final_ratio
    if step < warmup_steps:
        return peak_lr * min(step, warmup_steps) / max(warmup_steps, 1)
    if step >= max_steps:
        return final_lr
    decay_step = step - warmup_steps
    decay_steps = max(max_steps - warmup_steps, 1)
    return final_lr + (peak_lr - final_lr) * (1 + math.cos(math.pi * decay_step / decay_steps)) / 2


def set_learning_rates(
    optimizer: torch.optim.Optimizer, step: int, max_steps: int, warmup_steps: int, final_ratio: float
) -> None:
    """Set the learning rate of every parameter group for optimizer step `step`."""
    for group in optimizer.param_groups:
        group["lr"] = cosine_with_warmup(group["peak_lr"], step, max_steps, warmup_steps, final_ratio)


__all__ = ["LearningRates", "build_optimizer", "cosine_with_warmup", "parameter_group_name", "set_learning_rates"]
