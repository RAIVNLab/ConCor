# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Small helpers for single-node and multi-node DistributedDataParallel training."""

from __future__ import annotations

import logging
import os
import sys
from contextlib import contextmanager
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


def init_distributed(timeout_minutes: int = 60, *, backend: str = "nccl") -> DistributedContext:
    """Initialize the process group when launched with more than one process."""
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    context = DistributedContext(
        local_rank=local_rank,
        rank=int(os.environ.get("RANK", local_rank)),
        world_size=int(os.environ.get("WORLD_SIZE", 1)),
    )
    if context.is_distributed:
        dist.init_process_group(backend, timeout=timedelta(minutes=timeout_minutes))
        if backend == "nccl" or torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    return context


def shutdown_distributed(context: DistributedContext | None = None) -> None:
    """Close a launcher-owned group, or one explicitly created by a standalone worker."""
    if (context is not None and not context.is_distributed) or not dist.is_initialized():
        return
    # A peer can be waiting in a CPU barrier while this rank unwinds a failed microbatch.
    # A graceful NCCL shutdown would wait for that peer and hide the original exception.
    if sys.exc_info()[0] is not None and dist.get_backend() == "nccl" and dist.get_world_size() > 1:
        try:
            dist.group.WORLD.abort()
        except RuntimeError:
            logging.exception("Failed to abort NCCL during error cleanup")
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
        if dist.get_backend() == "nccl":
            dist.barrier(device_ids=[context.local_rank])
        else:
            dist.barrier()


@contextmanager
def distributed_session():
    """Initialize each rank once and close the group even if task setup or execution fails."""
    context = init_distributed()
    try:
        logging.basicConfig(
            level=logging.INFO if context.is_main else logging.WARNING,
            format="%(asctime)s [%(levelname)s] %(message)s",
        )
        yield context
    finally:
        shutdown_distributed(context)


__all__ = [
    "DistributedContext",
    "all_reduce_sum",
    "barrier",
    "distributed_session",
    "init_distributed",
    "shutdown_distributed",
]
