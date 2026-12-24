# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Small helpers for single-node and multi-node DistributedDataParallel training."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class DistributedContext:
    """Rank layout of the current process, read from the `torchrun` environment."""

    local_rank: int
    rank: int
    world_size: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def device(self) -> torch.device:
        return torch.device(f"cuda:{self.local_rank}")


def init_distributed(timeout_minutes: int = 60) -> DistributedContext:
    """Initialize the process group when launched with more than one process."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    context = DistributedContext(
        local_rank=local_rank,
        rank=int(os.environ.get("RANK", local_rank)),
        world_size=int(os.environ.get("WORLD_SIZE", 1)),
    )
    if context.is_distributed:
        dist.init_process_group("nccl", timeout=timedelta(minutes=timeout_minutes))
        torch.cuda.set_device(local_rank)
    return context


def shutdown_distributed(context: DistributedContext) -> None:
    """Close the process group at the end of a run."""
    if context.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_sum(values: torch.Tensor, context: DistributedContext) -> torch.Tensor:
    """Sum a CPU tensor over all ranks. Must be called by every rank."""
    if not context.is_distributed:
        return values.clone()
    reduced = values.to(context.device)
    dist.all_reduce(reduced)
    return reduced.cpu()


def barrier(context: DistributedContext) -> None:
    if context.is_distributed:
        dist.barrier(device_ids=[context.local_rank])


__all__ = ["DistributedContext", "all_reduce_sum", "barrier", "init_distributed", "shutdown_distributed"]
