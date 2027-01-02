# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""One optimizer loop. A task supplies the objective and the work for each logical step."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import torch

from vlm_grounding.engine.update import UpdateResult, accumulation_context, finish_update

logger = logging.getLogger(__name__)
Hook = Callable[[], None]


@dataclass(frozen=True)
class StepEnd:
    """A checkpoint must finish before acknowledging a stop or ownership transfer."""

    save: Hook | None = None
    complete: Hook | None = None
    stop: bool = False


@dataclass(frozen=True)
class Step:
    """Rank-local work, including the objective scaled for the logical batch."""

    microbatches: int
    compute_loss: Callable[[int], torch.Tensor]
    report: Callable[[UpdateResult], StepEnd]
    after_backward: Callable[[int], None] | None = None
    before_step: Hook | None = None
    after_step: Hook | None = None


@dataclass(frozen=True)
class TrainingTask:
    """A restored model, optimizer and data stream. first_step counts completed updates."""

    name: str
    module: torch.nn.Module
    optimizer: torch.optim.Optimizer
    ddp: torch.nn.parallel.DistributedDataParallel | None
    max_grad_norm: float
    first_step: int
    last_step: int
    prepare: Callable[[int], Step]
    optimizer_step: Hook | None = None
    close: Hook | None = None


@dataclass(frozen=True)
class TrainResult:
    step: int
    stopped: bool


class Trainer:
    """Run any prepared task. Model selection and checkpoint formats belong to its adapter."""

    def __init__(self, task: TrainingTask):
        self.task = task

    def train(self) -> TrainResult:
        task = self.task
        try:
            if not 0 <= task.first_step <= task.last_step:
                raise ValueError(f"Invalid training range {task.first_step}..{task.last_step}")
            logger.info("Training task=%s steps=%d..%d", task.name, task.first_step, task.last_step)
            task.optimizer.zero_grad(set_to_none=True)
            for step in range(task.first_step + 1, task.last_step + 1):
                try:
                    plan = task.prepare(step)
                except StopIteration as exc:
                    raise RuntimeError(f"{task.name} data exhausted before step {step}") from exc
                if plan.microbatches < 1:
                    raise ValueError("Each rank needs at least one microbatch for the synchronized backward")
                for index in range(plan.microbatches):
                    with accumulation_context(task.ddp, last=index + 1 == plan.microbatches):
                        # Even a non-finite objective must reach the reduction on every rank.
                        plan.compute_loss(index).backward()
                    if plan.after_backward is not None:
                        plan.after_backward(index)

                result = finish_update(
                    task.module.parameters(),
                    task.optimizer,
                    task.max_grad_norm,
                    before_step=plan.before_step,
                    after_step=plan.after_step,
                    optimizer_step=task.optimizer_step,
                )
                end = plan.report(result)
                if end.save is not None:
                    end.save()
                if end.complete is not None:
                    end.complete()
                if end.stop:
                    return TrainResult(step, stopped=True)
                # Release video tensors before asking the loader for its next batch.
                del plan, result, end
            return TrainResult(task.last_step, stopped=False)
        finally:
            if task.close is not None:
                task.close()
