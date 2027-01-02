# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Annotation tables shared by all training processes of a node.

A training run starts one process per GPU, and every process forks loader workers. When
each process builds the annotation tables of its datasets itself, a node holds one copy
per GPU of what can be tens of gigabytes of Python objects, and the workers share the copy
of their parent only until a garbage collection or a reference count writes into its pages.

`load_shared_datasets` avoids both. The first process of a node builds the datasets in a
short-lived child process. The child stores every row table as one buffer of pickled rows
in a node-local file and exits, which returns its memory to the system. Every training
process then loads the small dataset objects and maps the row buffers read-only, so the
node holds one copy in its page cache. Tables with identical content are stored once.

`CompactRows` is the list-like view of such a table. Reading a row unpickles it, so
readers never write into the shared pages. `freeze_heap` keeps the remaining objects of a
process shared with its workers.

The loader workers must be forked (the default start method on Linux): a memory-mapped
table cannot be pickled into a spawned worker.
"""

from __future__ import annotations

import ctypes
import gc
import hashlib
import logging
import mmap
import multiprocessing
import operator
import os
import pickle
import struct
import tempfile
import time
from collections.abc import Sequence
from typing import Callable, Dict, Iterable, List, Tuple

import numpy as np
import torch.distributed as dist

logger = logging.getLogger(__name__)


class CompactRows(Sequence):
    """Read-only table of rows in one buffer; `rows[i]` is a freshly unpickled row.

    Args:
        buffer: the pickled rows, one after the other (`bytes` or a `memoryview`).
        offsets: `(num_rows + 1,)` int64; row `i` is `buffer[offsets[i]:offsets[i + 1]]`.
    """

    __slots__ = ("_buffer", "_offsets")

    def __init__(self, buffer, offsets: np.ndarray):
        self._buffer = buffer
        self._offsets = offsets

    @classmethod
    def from_rows(cls, rows: Iterable) -> "CompactRows":
        """Pickle `rows` into one buffer."""
        parts = [pickle.dumps(row, protocol=5) for row in rows]
        offsets = np.zeros(len(parts) + 1, dtype=np.int64)
        np.cumsum(np.array([len(part) for part in parts], dtype=np.int64), out=offsets[1:])
        return cls(b"".join(parts), offsets)

    @property
    def nbytes(self) -> int:
        return len(self._buffer) + self._offsets.nbytes

    def fingerprint(self) -> str:
        """Digest of the content; equal tables have equal fingerprints."""
        digest = hashlib.blake2b(self._buffer, digest_size=16)
        digest.update(self._offsets.tobytes())
        return digest.hexdigest()

    def __len__(self) -> int:
        return len(self._offsets) - 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step == 1:
                stop = max(stop, start)
                return CompactRows(self._buffer, self._offsets[start : stop + 1])
            return [self[position] for position in range(start, stop, step)]
        index = operator.index(index)
        num_rows = len(self)
        if index < 0:
            index += num_rows
        if not 0 <= index < num_rows:
            raise IndexError(f"row {index} out of range ({num_rows} rows)")
        return pickle.loads(memoryview(self._buffer)[self._offsets[index] : self._offsets[index + 1]])

    def __iter__(self):
        for index in range(len(self)):
            yield self[index]


class _TableReference:
    """Stands for the row table of a dataset while the dataset object is pickled."""

    def __init__(self, table: int):
        self.table = table


def _build_and_write(names: List[str], factory: Callable[[str], object], path: str) -> None:
    """Build the datasets and write their row tables and the dataset objects to `path`."""
    datasets: Dict[str, object] = {}
    tables: List[CompactRows] = []
    table_of_fingerprint: Dict[str, int] = {}
    for name in names:
        if name in datasets:
            continue
        dataset = factory(name)
        rows = CompactRows.from_rows(dataset.data)
        fingerprint = rows.fingerprint()
        if fingerprint not in table_of_fingerprint:
            table_of_fingerprint[fingerprint] = len(tables)
            tables.append(rows)
        dataset.data = _TableReference(table_of_fingerprint[fingerprint])
        datasets[name] = dataset

    temporary = f"{path}.tmp{os.getpid()}"
    layout = []
    with open(temporary, "wb") as handle:
        for rows in tables:
            handle.write(b"\0" * ((-handle.tell()) % 8))  # the int64 offsets start at a multiple of 8
            offsets_start = handle.tell()
            handle.write(rows._offsets.tobytes())
            buffer_start = handle.tell()
            handle.write(rows._buffer)
            layout.append((offsets_start, len(rows._offsets), buffer_start, len(rows._buffer)))
        index = pickle.dumps({"datasets": datasets, "layout": layout}, protocol=5)
        index_start = handle.tell()
        handle.write(index)
        handle.write(struct.pack("<QQ", index_start, len(index)))
    os.replace(temporary, path)


def _map_tables(path: str) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Load the dataset objects of `path` and attach their memory-mapped row tables."""
    with open(path, "rb") as handle:
        mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
    index_start, index_length = struct.unpack("<QQ", mapping[-16:])
    index = pickle.loads(mapping[index_start : index_start + index_length])
    # The views below keep the mapping alive for as long as a table is in use.
    view = memoryview(mapping)
    tables = [
        CompactRows(
            view[buffer_start : buffer_start + buffer_length],
            np.frombuffer(mapping, dtype=np.int64, count=num_offsets, offset=offsets_start),
        )
        for offsets_start, num_offsets, buffer_start, buffer_length in index["layout"]
    ]
    datasets = index["datasets"]
    for dataset in datasets.values():
        dataset.data = tables[dataset.data.table]
    stats = {
        "num_datasets": len(datasets),
        "num_tables": len(tables),
        "num_rows": sum(len(dataset.data) for dataset in datasets.values()),
        "num_bytes": sum(table.nbytes for table in tables),
    }
    return datasets, stats


def load_shared_datasets(
    names: Iterable[str],
    factory: Callable[[str], object],
    local_rank: int = 0,
    world_size: int = 1,
) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Build datasets once per node and share their row tables between the training processes.

    Every training process must call this function with the same `names` (with more than
    one process it synchronizes through `torch.distributed.barrier`). The process with
    `local_rank == 0` builds the datasets in a forked child; all processes of the node then
    map the same file, which is removed as soon as every process has mapped it. The
    processes of a node must have the same parent process, as under `torchrun`.

    Args:
        names: dataset names; a repeated name is built once.
        factory: `name -> dataset`. The dataset has a list-like `data` attribute of
            picklable rows and can itself be pickled once `data` is replaced.
        local_rank: index of this process among the training processes of its node.
        world_size: number of training processes on all nodes.

    Returns:
        `(datasets, stats)`: `{name: dataset}` whose `data` is a `CompactRows`, and
        `{"num_datasets", "num_tables", "num_rows", "num_bytes", "seconds"}`.
    """
    run = f"{os.getppid()}_{os.environ.get('MASTER_PORT', '0')}"
    path = os.path.join(tempfile.gettempdir(), f"concor_dataset_tables_{run}.bin")
    start = time.time()
    if local_rank == 0:
        child = multiprocessing.get_context("fork").Process(target=_build_and_write, args=(list(names), factory, path))
        child.start()
        child.join()
        if child.exitcode != 0:
            raise RuntimeError(f"Building the shared dataset tables failed (exit code {child.exitcode}).")
    if world_size > 1:
        dist.barrier()
    datasets, stats = _map_tables(path)
    if world_size > 1:
        dist.barrier()  # every process has mapped the file
    stats["seconds"] = time.time() - start
    if local_rank == 0:
        os.unlink(path)  # the mappings keep the tables alive
        logger.info(
            "shared dataset tables: %d rows of %d datasets (%d distinct tables, %.2f GiB), built in %.0f s",
            stats["num_rows"],
            stats["num_datasets"],
            stats["num_tables"],
            stats["num_bytes"] / 2**30,
            stats["seconds"],
        )
    return datasets, stats


def freeze_heap() -> None:
    """Keep the objects of this process shared with the loader workers it is about to fork.

    Returns freed memory to the system, then moves every live object (dataset objects,
    indexes, the model) to the permanent generation of the garbage collector. Collections
    in this process and in its workers then no longer visit these objects, and so never
    write into their pages. Call once, right before the loader workers are created.
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    gc.freeze()


__all__ = ["CompactRows", "freeze_heap", "load_shared_datasets"]
