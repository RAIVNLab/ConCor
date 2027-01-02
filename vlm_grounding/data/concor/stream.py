# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Deterministic loading of examples: per dataset, for evaluation, and as a training stream.

`SampleLoader` turns row `index` of one dataset into a preprocessed, validated example.
Every random choice of the example is drawn from a generator that is a function of
`(seed, index, epoch, attempt)` only.

`MixtureStream` is the infinite training stream over a mixture of datasets. Conceptually
there is one global stream: example `i` comes from a dataset drawn with the mixture
probabilities, and every dataset is read in an order that is reshuffled at each of its
epochs. Every rank and every loader worker walks this stream and keeps its own share, so
the examples a run trains on depend only on the seed, the mixture and the number of ranks
and workers, and a run can be resumed exactly:

* without packing, the stream yields examples and the `DataLoader` forms batches; a run
  resumes at `start_index`, the number of examples consumed by all ranks;
* with packing, every `(rank, worker)` feeds its share to its own
  `vlm_grounding.data.concor.packing.SequencePacker` and yields packed rows; a run resumes from the
  packer state that every row carries.

Evaluation reads one dataset in order instead (`vlm_grounding.data.concor.pipeline.EvaluationExamples`).

Usage:

    loaders, probabilities = build_mixture_loaders(groups, get_source, preprocessor, validate, seed)
    stream = MixtureStream(loaders, probabilities, seed, global_batch_size=batch_size * world_size)
    DataLoader(stream, batch_size=batch_size, collate_fn=PaddedCollator(...), drop_last=True)

    stream = MixtureStream(loaders, probabilities, seed, packer_factory=lambda: SequencePacker(...))
    DataLoader(stream, batch_size=None, collate_fn=PackedCollator(...))
"""

from __future__ import annotations

import logging
from typing import Callable, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch.distributed as dist
from torch.utils.data import IterableDataset, get_worker_info

from vlm_grounding.data.concor.mixture import MixtureGroup, sampling_probabilities
from vlm_grounding.data.concor.packing import PackerState, SequencePacker

logger = logging.getLogger(__name__)

# The mixture draws dataset indices in blocks of this size.
_DRAW_BLOCK = 1024


def make_random_state(*values: int) -> np.random.RandomState:
    """A `RandomState` that is a deterministic function of several integers."""
    sequence = np.random.SeedSequence([int(value) & 0xFFFFFFFF for value in values])
    seed = int(sequence.generate_state(1, dtype=np.uint32)[0])
    return np.random.RandomState(seed)


# ══════════════════════════════════════════════════════════════════════════════
# One dataset
# ══════════════════════════════════════════════════════════════════════════════


class SampleLoader:
    """Loads, preprocesses and validates the examples of one dataset, deterministically.

    `get(index, epoch)` reads row `index` with a generator seeded by
    `(seed, index, epoch, attempt)`, preprocesses the sample and checks the example. An
    example is rejected when loading or preprocessing raises, when `validate` reports an
    error, or when it has no instance and the dataset does not allow that.

    In training (`allow_replacement=True`) a rejected example is replaced by another row,
    chosen by a generator that is again a function of `(seed, index, epoch)`, for up to
    `MAX_ATTEMPTS` attempts, so that a broken row never stops a run. In evaluation
    (`allow_replacement=False`) nothing is substituted: predictions are keyed by row
    index, and another row would be scored against the wrong ground truth, so `get` raises.

    Args:
        dataset: the dataset (`vlm_grounding.data.concor.source_dataset.SourceDataset`).
        preprocessor: `preprocessor(sample, rng) -> example`.
        validate: `validate(example)` returns `None` or the reason the example is unusable.
        seed: seed shared by all generators.
        allow_replacement: replace rejected examples (training) or raise (evaluation).
        allow_zero_instances: accept examples without any instance; `None` takes the
            setting of the dataset. Evaluation passes `True`: a clip in which no annotated
            object is visible is a valid evaluation sample.
    """

    MAX_ATTEMPTS = 50

    def __init__(
        self,
        dataset,
        preprocessor: Callable[[dict, np.random.RandomState], dict],
        validate: Callable[[dict], Optional[str]],
        seed: int = 42,
        allow_replacement: bool = True,
        allow_zero_instances: Optional[bool] = None,
    ):
        self.dataset = dataset
        self.preprocessor = preprocessor
        self.validate = validate
        self.seed = seed
        self.allow_replacement = allow_replacement
        if allow_zero_instances is None:
            allow_zero_instances = dataset.allow_zero_instances
        self.allow_zero_instances = bool(allow_zero_instances)

    def __len__(self) -> int:
        return len(self.dataset)

    @property
    def name(self) -> str:
        return self.dataset.name

    def _check(self, example: dict) -> Optional[str]:
        error = self.validate(example)
        if error is None and not self.allow_zero_instances and int(example["num_instances"]) == 0:
            error = "no instances"
        return error

    def get(self, index: int, epoch: int = 0) -> dict:
        """The example of row `index` in dataset epoch `epoch`.

        The example also gets `has_objects`, `has_actions` (unless the preprocessor set
        it) and `dataset_name`.
        """
        replacement_rng = make_random_state(self.seed, index, epoch, 0)
        num_attempts = self.MAX_ATTEMPTS if self.allow_replacement else 1
        error = None
        for attempt in range(num_attempts):
            row = index if attempt == 0 else int(replacement_rng.randint(0, len(self.dataset)))
            rng = make_random_state(self.seed, row, epoch, attempt + 1)
            try:
                sample = self.dataset.get(row, rng)
                example = self.preprocessor(sample, rng)
                error = self._check(example)
                if error is None:
                    example["has_objects"] = bool(self.dataset.has_objects)
                    example.setdefault("has_actions", bool(sample.get("actions") is not None))
                    example["dataset_name"] = self.name
                    return example
                logger.warning(
                    "Skipping row %d of %s: %s (text=%r, %d instances)",
                    row,
                    self.name,
                    error,
                    sample.get("text", ""),
                    len(sample.get("instances", [])),
                )
            except Exception as exception:  # a broken row must not stop training
                error = repr(exception)
                logger.warning("Error on row %d of %s: %s", row, self.name, exception)

        if not self.allow_replacement:
            raise RuntimeError(
                f"Row {index} of {self.name} is invalid ({error}) and evaluation does not replace rows: "
                f"another row would be scored against the ground truth of row {index}. "
                "Fix or exclude this row."
            )
        raise RuntimeError(
            f"No valid example after {self.MAX_ATTEMPTS} attempts (dataset={self.name}, index={index}, epoch={epoch})."
        )


def build_mixture_loaders(
    groups: Sequence[MixtureGroup],
    get_source: Callable[[str], object],
    preprocessor: Callable[[dict, np.random.RandomState], dict],
    validate: Callable[[dict], Optional[str]],
    seed: int = 42,
) -> Tuple[List[SampleLoader], List[float]]:
    """The sample loaders of a mixture and the probability of drawing each of them.

    Args:
        groups: the mixture (`vlm_grounding.data.concor.mixture.load_mixture`).
        get_source: `name -> dataset`, called once per dataset entry in file order. Pass a
            function that builds the dataset, or `datasets.__getitem__` for datasets that
            were built before (`vlm_grounding.data.concor.shared_tables.load_shared_datasets`).
        preprocessor, validate, seed: arguments of every `SampleLoader`.

    Returns:
        `(loaders, probabilities)` in file order, without the groups that have no weight.
        `max_examples` of an entry is applied to the `data` of its dataset.
    """
    loaders, sizes, group_names = [], [], []
    used, capped = set(), set()  # ids of the dataset objects seen so far / cut to `max_examples`
    for group in groups:
        for entry in group.datasets:
            source = get_source(entry.name)
            size = len(source)
            cap = entry.max_examples is not None and entry.max_examples < size
            if id(source) in capped or (cap and id(source) in used):
                raise ValueError(
                    f"Dataset {entry.name!r} is listed more than once and capped with max_examples, "
                    "but its entries share one dataset object: build one object per entry."
                )
            used.add(id(source))
            if cap:
                source.data = source.data[: entry.max_examples]
                size = entry.max_examples
                capped.add(id(source))
            loaders.append(SampleLoader(source, preprocessor, validate, seed=seed))
            sizes.append(size)
            group_names.append(group.name)

    kept = []
    for loader, group_name, probability in zip(loaders, group_names, sampling_probabilities(groups, sizes)):
        if probability is None:
            continue
        kept.append((loader, probability))
        logger.info(
            "mixture: [%s] %s: %d examples, probability %.6f", group_name, loader.name, len(loader), probability
        )
    return [loader for loader, _ in kept], [probability for _, probability in kept]


# ══════════════════════════════════════════════════════════════════════════════
# Training stream
# ══════════════════════════════════════════════════════════════════════════════


class MixtureStream(IterableDataset):
    """Infinite, deterministic stream of training examples over a mixture of datasets.

    Without `packer_factory` the stream yields examples. Whole global batches (the
    `global_batch_size` examples that all ranks consume in one micro-batch) are assigned
    to the loader workers in turn, and the examples of a global batch to the ranks in
    turn. Use `DataLoader(batch_size=global_batch_size // world_size, drop_last=True)`.

    With `packer_factory` the examples are assigned in turn to the `world_size *
    num_workers` pairs of a rank and a worker. Every pair packs its share and yields rows
    `{"examples": [...], "example_ids": [...], "packer_state": {...}}`. Use
    `DataLoader(batch_size=None)` with a `vlm_grounding.data.concor.packing.PackedCollator`.

    Every yielded example carries `stream_index`, its position in the global stream.

    Resuming. A `DataLoader` reads its workers in turn starting from worker 0, also after
    a restart. `worker_pointer` is the worker that an uninterrupted run would read next:
    worker `w` of the resumed run continues the work of worker `(w + worker_pointer) %
    num_workers`.

    * Packed rows: every row carries the state of its packer after the row,
      `packer_state = {"worker", "num_workers", "world_size", "rank", "last_example_id",
      "buffered_ids", "num_rows", "num_skipped"}`. Keep the newest state per `worker`,
      and resume with `resume_state = {worker: packer_state}` and `worker_pointer =
      (rows consumed by this rank) % num_workers`. A worker without a state starts at the
      beginning of the stream. The states are only valid for the same number of ranks and
      workers and the same packer settings.
    * Examples: resume with `start_index = (micro-batches consumed) * global_batch_size`
      and `worker_pointer = (micro-batches consumed) % num_workers`.

    Args:
        loaders: one `SampleLoader` per dataset.
        probabilities: probability of drawing each dataset (normalized here).
        seed: seed of the dataset draws and of the per-epoch dataset orders.
        global_batch_size: examples per micro-batch over all ranks (required without packing).
        start_index: number of stream examples to skip (without packing).
        packer_factory: builds the `SequencePacker` of a worker; enables packing.
        resume_state: packer states to resume from, by worker (with packing).
        worker_pointer: see above.
        rank, world_size: position of this process among the training processes. By
            default they are read from `torch.distributed`.
    """

    def __init__(
        self,
        loaders: Sequence[SampleLoader],
        probabilities: Sequence[float],
        seed: int = 42,
        *,
        global_batch_size: Optional[int] = None,
        start_index: int = 0,
        packer_factory: Optional[Callable[[], SequencePacker]] = None,
        resume_state: Optional[Mapping[int, Mapping]] = None,
        worker_pointer: int = 0,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
    ):
        super().__init__()
        self.loaders = list(loaders)
        self.probabilities = np.asarray(probabilities, dtype=np.float64)
        self.probabilities = self.probabilities / self.probabilities.sum()
        self.seed = int(seed)
        self.start_index = int(start_index)
        self.packer_factory = packer_factory
        self.resume_state = None
        if resume_state:
            self.resume_state = {int(worker): dict(state) for worker, state in resume_state.items()}
        self.worker_pointer = int(worker_pointer)

        if rank is None or world_size is None:
            distributed = dist.is_available() and dist.is_initialized()
            rank = dist.get_rank() if distributed else 0
            world_size = dist.get_world_size() if distributed else 1
        self.rank = int(rank)
        self.world_size = int(world_size)

        self.global_batch_size = None if global_batch_size is None else int(global_batch_size)
        if not self.packing:
            if self.global_batch_size is None:
                raise ValueError("global_batch_size is required without packing.")
            if self.global_batch_size % self.world_size != 0:
                raise ValueError(
                    f"global_batch_size ({self.global_batch_size}) must be divisible by world_size ({self.world_size})"
                )

    @property
    def packing(self) -> bool:
        return self.packer_factory is not None

    def __iter__(self) -> Iterator[dict]:
        worker_info = get_worker_info()
        if worker_info is None:
            return self.iterate(0, 1)
        return self.iterate(worker_info.id, worker_info.num_workers)

    def iterate(self, worker_id: int, num_workers: int) -> Iterator[dict]:
        """The share of the stream that loader worker `worker_id` of `num_workers` yields."""
        worker = (worker_id + self.worker_pointer) % num_workers
        if self.packing:
            return self._iterate_rows(worker, num_workers)
        return self._iterate_examples(worker, num_workers)

    # ── the global stream ────────────────────────────────────────────────────

    def _draw_datasets(self, rng: np.random.RandomState) -> Iterator[int]:
        """Dataset index of every stream example, in order."""
        if len(self.loaders) == 1:
            while True:
                yield 0
        while True:
            yield from map(int, rng.choice(len(self.loaders), size=_DRAW_BLOCK, p=self.probabilities))

    def _fast_forward(self, rng: np.random.RandomState, counts: np.ndarray, num_examples: int) -> None:
        """Advance `rng` and the per-dataset `counts` past the first `num_examples` draws.

        `RandomState.choice` with probabilities takes one uniform sample per draw and
        inverts the cumulative distribution; doing the same for all skipped draws at once
        leaves the generator in the state of an uninterrupted stream.
        """
        if num_examples <= 0:
            return
        if len(self.loaders) > 1:
            cdf = np.cumsum(self.probabilities)
            cdf /= cdf[-1]
            draws = cdf.searchsorted(rng.random_sample(num_examples), side="right")
            counts += np.bincount(draws, minlength=len(self.loaders))
        else:
            counts[0] += num_examples

    def _load(self, dataset_index: int, count: int, orders: list, stream_index: int) -> dict:
        """Example number `count` of a dataset: its epoch is `count // len(dataset)`."""
        loader = self.loaders[dataset_index]
        size = len(loader)
        epoch = count // size
        cached_epoch, order = orders[dataset_index]
        if cached_epoch != epoch:
            order = np.arange(size, dtype=np.int64)
            make_random_state(self.seed, dataset_index, epoch, 1).shuffle(order)
            orders[dataset_index] = (epoch, order)
        example = loader.get(int(order[count % size]), epoch=epoch)
        example["stream_index"] = int(stream_index)
        return example

    def _new_stream(self) -> Tuple[np.random.RandomState, np.ndarray, list]:
        rng = np.random.RandomState(self.seed)
        counts = np.zeros(len(self.loaders), dtype=np.int64)
        orders = [(-1, None) for _ in self.loaders]
        return rng, counts, orders

    # ── examples ─────────────────────────────────────────────────────────────

    def _iterate_examples(self, worker: int, num_workers: int) -> Iterator[dict]:
        rng, counts, orders = self._new_stream()
        self._fast_forward(rng, counts, self.start_index)
        stream_index = self.start_index - 1
        for dataset_index in self._draw_datasets(rng):
            count = int(counts[dataset_index])
            counts[dataset_index] += 1
            stream_index += 1
            # Whole global batches go to the workers in turn ...
            if (stream_index // self.global_batch_size) % num_workers != worker:
                continue
            # ... and the examples of a global batch to the ranks in turn.
            if (stream_index % self.global_batch_size) % self.world_size != self.rank:
                continue
            yield self._load(dataset_index, count, orders, stream_index)

    # ── packed rows ──────────────────────────────────────────────────────────

    def _iterate_rows(self, worker: int, num_workers: int) -> Iterator[dict]:
        num_shares = self.world_size * num_workers
        share = worker * self.world_size + self.rank
        packer = self.packer_factory()
        rng, counts, orders = self._new_stream()

        buffered_ids = set()
        resumed_id = -1
        stream_index = -1
        if self.resume_state is not None and worker in self.resume_state:
            saved = self.resume_state[worker]
            saved_layout = (saved.get("num_workers"), saved.get("world_size"), saved.get("rank"))
            if saved_layout != (num_workers, self.world_size, self.rank):
                raise ValueError(
                    f"The packer state of worker {worker} was saved with (num_workers, world_size, rank) = "
                    f"{saved_layout}, not {(num_workers, self.world_size, self.rank)}: it cannot be resumed."
                )
            state = PackerState.from_dict(saved)
            packer.restore(state)
            buffered_ids = set(state.buffered_ids)
            resumed_id = state.last_example_id
            # Nothing before the oldest buffered example has to be loaded again.
            first_needed = min(buffered_ids) if buffered_ids else resumed_id + 1
            self._fast_forward(rng, counts, first_needed)
            stream_index = first_needed - 1
            logger.info(
                "rank %d worker %d: resuming after example %d, reloading %d buffered examples",
                self.rank,
                worker,
                resumed_id,
                len(buffered_ids),
            )

        for dataset_index in self._draw_datasets(rng):
            count = int(counts[dataset_index])
            counts[dataset_index] += 1
            stream_index += 1
            if stream_index % num_shares != share:
                continue
            if stream_index <= resumed_id and stream_index not in buffered_ids:
                continue  # left the packer before the interruption

            row = packer.add(stream_index, self._load(dataset_index, count, orders, stream_index))
            if row is None:
                continue
            yield {
                "examples": [example for _, example in row],
                "example_ids": [example_id for example_id, _ in row],
                "packer_state": {
                    "worker": int(worker),
                    "num_workers": int(num_workers),
                    "world_size": self.world_size,
                    "rank": self.rank,
                    **packer.state().to_dict(),
                },
            }


__all__ = ["MixtureStream", "SampleLoader", "build_mixture_loaders", "make_random_state"]
