# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Inference, distributed result collection and reporting for arbitrary benchmarks."""

from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence

import torch

from vlm_grounding.engine.distributed import DistributedContext, barrier

logger = logging.getLogger(__name__)

Metrics = dict[str, Any]
Results = dict[str, dict[str, Metrics]]


class EvaluationDataset(Protocol):
    """One benchmark. The engine iterates its shards, then combines all ranks in order.

    Choose units=None for one per rank or a fixed number of logical shards
    independent of world size. Every rank participates, even if it has no examples.
    save_rank may retain local state for a single process. merge_rank and compute
    are only called on the main process.
    """

    name: str
    units: int | None

    def batches(self, unit: int) -> Iterable[dict]: ...
    def update(self, batch: dict, output: Any) -> None: ...
    def save_rank(self) -> None: ...
    def merge_rank(self, rank: int) -> None: ...
    def compute(self) -> dict[str, Metrics]: ...


@dataclass(frozen=True)
class EvaluationTask:
    """Inference policy and task-specific decoding, metrics and output formats."""

    model: torch.nn.Module
    inputs: Callable[[dict, torch.device], dict]
    datasets: Callable[[Sequence[str] | None], Iterable[EvaluationDataset]]
    finish: Callable[[Results], None]
    groups: tuple[str, ...] = ()
    record: Callable[[str, str, Metrics], None] | None = None
    autocast_dtype: torch.dtype | None = None
    inference_mode: bool = True


def rank_units(context: DistributedContext, units: int | None) -> range:
    """Assign contiguous logical units exactly once. Native loaders stride by rank."""
    rank, world = context.rank, context.world_size
    count = world if units is None else units
    if count < 1 or not 0 <= rank < world:
        raise ValueError(f"Invalid evaluation layout: rank={rank}, world_size={world}, units={count}")
    return range(count * rank // world, count * (rank + 1) // world)


class Evaluation:
    """Evaluate one model on the requested benchmarks and report on the main rank."""

    def __init__(self, context: DistributedContext, task: EvaluationTask):
        self.context = context
        self.device = context.device
        self.task = task
        self.model = task.model

    def evaluate_dataset(self, dataset: EvaluationDataset) -> dict[str, Metrics]:
        task, context = self.task, self.context
        units = rank_units(context, dataset.units)
        started = time.monotonic()
        self.model.eval()
        with torch.inference_mode() if task.inference_mode else torch.no_grad():
            for unit in units:
                batches = dataset.batches(unit)
                for step, batch in enumerate(batches, 1):
                    autocast = (
                        torch.autocast(device_type=self.device.type, dtype=task.autocast_dtype)
                        if task.autocast_dtype is not None
                        else nullcontext()
                    )
                    with autocast:
                        output = self.model(**task.inputs(batch, self.device))
                    dataset.update(batch, output)
                    # Free outputs before decoding the next batch of potentially long videos.
                    del output, batch
                    if context.is_main and step % 50 == 0:
                        logger.info(
                            "%s: shard %d, %d batches (%.2f s per batch)",
                            dataset.name,
                            unit,
                            step,
                            (time.monotonic() - started) / step,
                        )
                del batches
                started = time.monotonic()
            dataset.save_rank()
            barrier(context)
            results = {}
            if context.is_main:
                for rank in range(context.world_size):
                    dataset.merge_rank(rank)
                results = dataset.compute()
            # Do not let a worker reuse a shard path before the main process has read it.
            barrier(context)
        return results

    def run(self, only: Sequence[str] | None = None) -> Results:
        """Run one forward per batch, including benchmarks with more than one metric group."""
        results: Results = {name: {} for name in self.task.groups}
        for dataset in self.task.datasets(only):
            for group, metrics in self.evaluate_dataset(dataset).items():
                results.setdefault(group, {})[dataset.name] = metrics
                if self.task.record is not None:
                    self.task.record(group, dataset.name, metrics)
            del dataset
        if self.context.is_main:
            self.task.finish(results)
        return results


def write_summary(
    output_dir: str | Path,
    checkpoint: str,
    tables: Results,
    *,
    digits: int = 1,
) -> None:
    """Write one Markdown table per group, with metric fractions displayed as percentages.

    Each benchmark has the same metrics within a table. Counts are omitted for macro rows.
    """
    lines = [f"# Evaluation of `{checkpoint}`", ""]
    for title, benchmarks in tables.items():
        if not benchmarks:
            continue
        names = [key for key in next(iter(benchmarks.values())) if not key.startswith("num_")]
        lines += [
            f"## {title}",
            "",
            "| Benchmark | Samples | " + " | ".join(names) + " |",
            "|---|---|" + "---|" * len(names),
        ]
        for dataset, metrics in benchmarks.items():
            values = " | ".join(f"{100 * metrics[name]:.{digits}f}" for name in names)
            count = int(metrics["num_samples"]) if "num_samples" in metrics else ""
            lines.append(f"| {dataset} | {count} | {values} |")
        lines.append("")
    path = Path(output_dir) / "summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote %s", path)


__all__ = ["Evaluation", "EvaluationDataset", "EvaluationTask", "rank_units", "write_summary"]
