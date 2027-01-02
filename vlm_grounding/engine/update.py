"""Shared DDP accumulation and optimizer boundary for logical updates."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Iterable

import torch


def accumulation_context(ddp, *, last: bool):
    """Wrap both forward and backward. Each rank synchronizes only its final chunk."""
    return nullcontext() if last or ddp is None else ddp.no_sync()


@dataclass(frozen=True)
class UpdateResult:
    grad_norm: torch.Tensor
    skipped: bool


def finish_update(
    parameters: Iterable[torch.nn.Parameter],
    optimizer: torch.optim.Optimizer,
    max_grad_norm: float,
    *,
    before_step: Callable[[], None] | None = None,
    after_step: Callable[[], None] | None = None,
    optimizer_step: Callable[[], None] | None = None,
) -> UpdateResult:
    """Commit all accumulated gradients once, after the synchronized backward.

    Schedules count attempted updates including skips. A task may set the current
    LR before AdamW or advance its scheduler afterwards.
    A skipped update must leave the optimizer moments unchanged.
    """
    norm = torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
    skipped = not bool(torch.isfinite(norm))
    if before_step is not None:
        before_step()
    if not skipped:
        (optimizer_step or optimizer.step)()
    if after_step is not None:
        after_step()
    optimizer.zero_grad(set_to_none=True)
    return UpdateResult(norm, skipped)
