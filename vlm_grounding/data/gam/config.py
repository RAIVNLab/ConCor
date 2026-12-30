"""Dataset fields serialized in GAM worker configurations and checkpoints."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DataConfig:
    dataset_root: str
    train_annotations: str
    val_annotations: str
    num_frames: int = 16
    pixels_per_frame: int = 16_384
    min_total_pixels: int = 4_096
    num_workers: int = 4
    prefetch_factor: int = 2
    train_temporal_jitter: bool = True
    train_limit: int | None = None
    val_limit: int | None = None
    video_feature_dir: str | None = None
    max_query_tokens: int = 32
    group_by_length: bool = False
    # The original GAM schema keeps the mapping paths and cache settings in checkpoints.
    # Online workers decode videos directly and use only the sample-to-video mapping.
    spatial_cache_root: str | None = None
    # Path prefix shared by the .npz mapping and .json metadata.
    spatial_cache_mapping_train: str | None = None
    spatial_cache_mapping_val: str | None = None
    # Threads per DataLoader worker used to fetch the distinct objects of one microbatch.
    # num_workers * spatial_cache_read_threads should land near the measured CPFS concurrency
    # sweet spot (16-32 readers).
    spatial_cache_read_threads: int = 4
    # Pin the microbatch before the host->device copy.  Measured decisive: copying the ragged
    # bfloat16 tensors straight out of DataLoader worker shared memory runs at only ~2.4 GB/s
    # (437 ms of a 769 ms step) because every page of the fresh mapping faults in on the
    # copy; pinning moves that work into the loader's pin thread, where it overlaps compute.
    spatial_cache_pin_memory: bool = True
    # Optional bounded host LRU over raw frozen objects, in GiB, split across workers.
    # 0 disables it.  Measured benefit with the reference sampler is ~0.03% (the sampler
    # shuffles batch order, so cross-microbatch locality does not survive); intra-microbatch
    # dedup, which is always on, is what actually removes the duplicate reads.
    spatial_cache_host_lru_gib: float = 0.0
    # --- bounded byte-budgeted prefetch (single-node, num_workers=0 path) -------------------
    # PyTorch's prefetch_factor is denominated in BATCHES; per-object sizes here span
    # 18 MiB .. 1281 MiB, so "2 batches ahead" is anywhere between 0.3 and 20 GiB.  These two
    # knobs bound the lookahead jointly, in bytes AND in batches, and admission is decided from
    # the cache metadata before a read starts.  0 GiB means "derive from the measured cgroup
    # limit" (see HostMemoryBudget.prefetch_budget_bytes).
    spatial_cache_prefetch_gib: float = 0.0
    spatial_cache_prefetch_batches: int = 3
    # Fault the object's pages in on the reader thread (parallel, 2.2-3.0 GB/s at 8-16 threads)
    # instead of leaving them to the host->device copy (serial, 1.0-1.3 GB/s measured).
    spatial_cache_materialize: bool = True
    # Above this size an object is filled through safetensors get_slice in time-major chunks
    # rather than get_tensor().clone(), so the transient cost is one chunk instead of a second
    # full copy of a up-to-1281 MiB tensor.  Byte-identical; ~30% slower per object.
    spatial_cache_slice_threshold_mib: int = 256
    # Share of the effective (cgroup) RAM limit this process tree aims to stay under, and the
    # share of that working target the prefetch queue may hold.  Both are ceilings, not targets.
    host_memory_working_fraction: float = 0.68
    host_memory_prefetch_fraction: float = 0.25
    host_memory_high_water_fraction: float = 0.85
    host_memory_hard_water_fraction: float = 0.92
    host_memory_sample_seconds: float = 15.0
