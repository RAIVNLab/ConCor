"""Bounded, byte-budgeted microbatch prefetch for the raw ``[T, S, 1024]`` BF16 cache.

Why not just ``DataLoader(num_workers=N)``
-----------------------------------------
Three measured properties of this data path make the stock multiprocess loader the wrong tool
on a 16-CPU / 256 GiB-cgroup node:

1. ``safetensors.safe_open(...).get_tensor()`` returns an **mmap-backed** tensor.  Sending one
   through DataLoader worker -> main IPC forces PyTorch to copy it into ``/dev/shm`` shared
   memory, so every prefetched byte is paid for **twice** (once as file cache, once as shmem)
   and the shmem half is *not* reclaimable.  ``num_workers=0`` removes that copy entirely.
2. ``prefetch_factor`` is denominated in **batches, not bytes**.  With per-object sizes spanning
   18 MiB .. 1281 MiB (p50 80, p99 557), "2 batches ahead" is somewhere between 0.3 GiB and
   20 GiB of in-flight raw tensors.  A bound that cannot see bytes cannot bound memory.
3. The work is I/O-bound, not CPU-bound: page-faulting an mmap'd object releases the GIL, so a
   *thread* pool inside one process reaches the same read throughput as separate processes
   (measured 0.85 GB/s at 1 thread -> 4.2-5.0 GB/s at 16-48 threads) with none of the IPC cost.

So: one process, ``num_workers=0``, and this class supplies the lookahead with a **joint** bound
on in-flight batches *and* in-flight raw bytes.

Admission happens before the read
---------------------------------
The byte cost of a batch is known exactly from the mapping metadata (``T * S * 1024 * 2`` per
distinct object) *before* any read starts, so the queue blocks at admission.  Discovering an
overrun after the bytes are already resident would be useless, which is why the budget is
charged at reservation time and released only after the consumer has finished with the batch.

Where the bytes actually land
-----------------------------
The reader **materialises** each object into an anonymous bfloat16 tensor on a reader thread
(see ``UnpooledSpatialCacheCollator``/``BF16UnpooledObjectReader``).  That is deliberate: the
page-fault cost is the dominant term and it is the part that parallelises, whereas a host->device
copy taken straight off an mmap runs at only ~1.0-1.3 GB/s because the faults serialise on the
copying thread.  Materialising ahead on N threads and then copying host->device from resident
memory measured 8.5-9.4 GB/s on the critical path.

Ordering guarantee
------------------
Batches are yielded in exactly the order the ``batch_sampler`` produced them, so sample
composition, ordering and epoch coverage are bit-identical to running the same sampler
synchronously.  Only *when* the bytes are fetched changes.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Iterable, Iterator

GIB = 1024 ** 3


class _ByteSemaphore:
    """Counting semaphore over bytes with a batch-count bound, and a starvation escape hatch.

    A single object can be 1281 MiB and a whole microbatch several GiB; if a batch's own cost
    exceeds the entire budget it must still be admitted when the pipeline is otherwise empty,
    or the loader would deadlock on a sample it is required to train on (we never skip or
    truncate a sample to fit).  Those admissions are counted and reported rather than hidden.
    """

    def __init__(self, max_bytes: int, max_items: int) -> None:
        self.max_bytes = int(max_bytes)
        self.max_items = int(max_items)
        self._condition = threading.Condition()
        self.bytes_in_flight = 0
        self.items_in_flight = 0
        self.peak_bytes_in_flight = 0
        self.peak_items_in_flight = 0
        self.oversize_admissions = 0
        self.blocked_seconds = 0.0
        self.block_events = 0

    def acquire(self, nbytes: int, stop: threading.Event) -> bool:
        nbytes = int(nbytes)
        start = time.time()
        blocked = False
        with self._condition:
            while not stop.is_set():
                fits_bytes = (self.bytes_in_flight + nbytes) <= self.max_bytes
                fits_items = self.items_in_flight < self.max_items
                # Escape hatch: nothing in flight and the item alone exceeds the budget.
                alone = self.items_in_flight == 0
                if fits_items and (fits_bytes or alone):
                    if not fits_bytes:
                        self.oversize_admissions += 1
                    self.bytes_in_flight += nbytes
                    self.items_in_flight += 1
                    self.peak_bytes_in_flight = max(
                        self.peak_bytes_in_flight, self.bytes_in_flight
                    )
                    self.peak_items_in_flight = max(
                        self.peak_items_in_flight, self.items_in_flight
                    )
                    if blocked:
                        self.blocked_seconds += time.time() - start
                    return True
                blocked = True
                self.block_events += 1
                self._condition.wait(0.25)
            return False

    def release(self, nbytes: int) -> None:
        with self._condition:
            self.bytes_in_flight -= int(nbytes)
            self.items_in_flight -= 1
            if self.bytes_in_flight < 0:
                self.bytes_in_flight = 0
            if self.items_in_flight < 0:
                self.items_in_flight = 0
            self._condition.notify_all()

    def wake(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def stats(self) -> dict[str, Any]:
        with self._condition:
            return {
                "max_bytes": self.max_bytes,
                "max_gib": self.max_bytes / GIB,
                "max_items": self.max_items,
                "bytes_in_flight": self.bytes_in_flight,
                "gib_in_flight": self.bytes_in_flight / GIB,
                "items_in_flight": self.items_in_flight,
                "peak_gib_in_flight": self.peak_bytes_in_flight / GIB,
                "peak_items_in_flight": self.peak_items_in_flight,
                "oversize_admissions": self.oversize_admissions,
                "producer_blocked_seconds": round(self.blocked_seconds, 3),
                "producer_block_events": self.block_events,
            }


class BoundedBytePrefetcher:
    """Byte-budgeted, order-preserving lookahead over a batch sampler.

    Args:
        batch_source: iterable of batches of sample indices (an ``EpochBatchSampler``).  Iterated
            once per :meth:`__iter__`, so the caller's ``set_epoch`` semantics are untouched.
        build_batch: ``list[int] -> batch dict``.  Runs on a worker thread; does the tokenisation
            and the object reads.
        cost_of: ``list[int] -> int``, the exact raw byte cost of a batch, from cache metadata.
            Called on the producer thread *before* admission.
        max_inflight_bytes / max_inflight_batches: the joint bound.
        build_threads: how many batches may be *under construction* at once.
        expected_batches: when known, a mismatch at the end is a hard error rather than a
            silently short epoch.
    """

    def __init__(
        self,
        batch_source: Iterable[list[int]],
        build_batch: Callable[[list[int]], Any],
        cost_of: Callable[[list[int]], int],
        max_inflight_bytes: int,
        max_inflight_batches: int = 3,
        build_threads: int = 3,
        expected_batches: int | None = None,
        name: str = "prefetch",
    ) -> None:
        if max_inflight_batches < 1:
            raise ValueError("max_inflight_batches must be >= 1")
        if max_inflight_bytes < 1:
            raise ValueError("max_inflight_bytes must be >= 1")
        self.batch_source = batch_source
        self.build_batch = build_batch
        self.cost_of = cost_of
        self.max_inflight_batches = int(max_inflight_batches)
        self.build_threads = max(1, int(build_threads))
        self.expected_batches = expected_batches
        self.name = name
        self.gate = _ByteSemaphore(max_inflight_bytes, self.max_inflight_batches)
        self._stop = threading.Event()
        self.batches_yielded = 0
        self.consumer_wait_seconds = 0.0
        self.build_seconds = 0.0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = {
                "name": self.name,
                "batches_yielded": self.batches_yielded,
                "consumer_wait_seconds": round(self.consumer_wait_seconds, 3),
                "build_seconds": round(self.build_seconds, 3),
                "build_threads": self.build_threads,
            }
        row.update(self.gate.stats())
        return row

    def close(self) -> None:
        self._stop.set()
        self.gate.wake()

    # --------------------------------------------------------------------- iteration
    def __iter__(self) -> Iterator[Any]:
        stop = threading.Event()
        queue: list[tuple[Future, int]] = []
        queue_condition = threading.Condition()
        producer_error: list[BaseException] = []
        finished = threading.Event()

        executor = ThreadPoolExecutor(
            max_workers=self.build_threads, thread_name_prefix=f"{self.name}-build"
        )

        def build(indices: list[int]) -> Any:
            start = time.time()
            try:
                return self.build_batch(indices)
            finally:
                with self._lock:
                    self.build_seconds += time.time() - start

        def produce() -> None:
            try:
                for indices in self.batch_source:
                    if stop.is_set() or self._stop.is_set():
                        break
                    indices = list(indices)
                    nbytes = int(self.cost_of(indices))
                    if not self.gate.acquire(nbytes, stop):
                        break
                    future = executor.submit(build, indices)
                    with queue_condition:
                        queue.append((future, nbytes))
                        queue_condition.notify()
            except BaseException as error:  # surfaced on the consumer thread
                producer_error.append(error)
            finally:
                finished.set()
                with queue_condition:
                    queue_condition.notify_all()

        producer = threading.Thread(
            target=produce, name=f"{self.name}-produce", daemon=True
        )
        producer.start()

        try:
            while True:
                wait_start = time.time()
                with queue_condition:
                    while not queue and not finished.is_set():
                        queue_condition.wait(0.25)
                    if not queue:
                        break
                    future, nbytes = queue.pop(0)
                waited = time.time() - wait_start
                try:
                    batch = future.result()
                except BaseException:
                    self.gate.release(nbytes)
                    raise
                with self._lock:
                    self.consumer_wait_seconds += waited
                    self.batches_yielded += 1
                try:
                    yield batch
                finally:
                    # Released only after the consumer resumed, i.e. after the training step
                    # that used this batch completed.  Releasing at yield time would let the
                    # in-flight byte count understate reality by a full batch.
                    del batch
                    self.gate.release(nbytes)
            if producer_error:
                raise producer_error[0]
            if self.expected_batches is not None:
                if self.batches_yielded != self.expected_batches:
                    raise RuntimeError(
                        f"{self.name}: yielded {self.batches_yielded} batches, expected "
                        f"{self.expected_batches}; epoch coverage would be incomplete"
                    )
        finally:
            stop.set()
            self.gate.wake()
            executor.shutdown(wait=False, cancel_futures=True)
