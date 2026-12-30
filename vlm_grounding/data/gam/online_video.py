"""Online (uncached) visual path: raw video -> frozen Qwen3.5 vision tower -> ``[T, S, 1024]`` BF16.

* CPU side (collator threads): decode the frames named by the original sampling plan
  (``objects/<scope>.jsonl`` of the data folder: one global ``linspace`` index decision per video,
  ~4 raw fps) and resize them with the Qwen video processor's own ``resize`` to the planned
  ``resized_height x resized_width``.  Frames stay ``uint8``.
* GPU side (training process, ``torch.no_grad``): the processor's ``rescale_and_normalize``,
  the processor's patch layout, and ``model.backbone.model.visual`` (frozen, eval, BF16),
  in temporal chunks.  Vision attention is restricted to one temporal step, so chunking is
  exact (see data/gam/sampling/vendor/qwen35_adaptive512eq.py).

Everything downstream (packing, LM, post-backbone pooling, heads, loss) is unchanged: the
encoder writes ``spatial_video_tokens`` exactly where the cache collator used to.

One deliberate, optional deviation: ``max_visual_tokens``.  A 143 GiB card held a 575,316
token sample; an 80 GiB H100/A100 cannot.  When ``T * S`` of a video exceeds the cap, its
per-frame pixel budget is lowered (same ``smart_resize`` rule, same aspect ratio, same ``T``)
until it fits.  Temporal resolution -- what the grounding head localises on -- is untouched.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vlm_grounding.data.gam import sampling as _sampling

from .queries import QueryDataset

REFERENCE = _sampling.REFERENCE
PATCH_SIZE = int(_sampling.PATCH_SIZE)                    # 16
TEMPORAL_PATCH_SIZE = int(_sampling.TEMPORAL_PATCH_SIZE)  # 2
SPATIAL_MERGE_SIZE = int(_sampling.SPATIAL_MERGE_SIZE)    # 2
ALIGN = int(_sampling.ALIGN)                              # 32
PIXELS_PER_FRAME = int(_sampling.PIXELS_PER_FRAME)        # 262144
MIN_TOTAL_PIXELS = int(_sampling.MIN_TOTAL_PIXELS)        # 4096
HIDDEN = 1024


class OnlineMediaError(RuntimeError):
    """Raw media is missing, unreadable, or no longer matches its plan."""


# --------------------------------------------------------------------------------------
# plans
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class OnlinePlan:
    """Everything needed to turn one video into ``[T, S, 1024]``, decided before training."""

    object_id: str
    path: str
    source: str
    source_kind: str            # "video" | "frames"
    T: int                      # temporal tokens (== cached_T of the original cache)
    resized_height: int
    resized_width: int
    native_height: int
    native_width: int
    native_total_frames: int
    native_fps: float
    frame_fps: float
    frame_start: int
    frame_end_exclusive: int
    mode: str                   # "exact" (byte-identical source) | "replanned" (local re-encode)
    indices_sha256: str | None = None
    token_capped: bool = False

    @property
    def num_frames(self) -> int:
        return self.T * TEMPORAL_PATCH_SIZE

    @property
    def grid_h(self) -> int:
        return self.resized_height // PATCH_SIZE

    @property
    def grid_w(self) -> int:
        return self.resized_width // PATCH_SIZE

    @property
    def spatial_h(self) -> int:
        return self.resized_height // ALIGN

    @property
    def spatial_w(self) -> int:
        return self.resized_width // ALIGN

    @property
    def S(self) -> int:
        return self.spatial_h * self.spatial_w

    @property
    def visual_tokens(self) -> int:
        return self.T * self.S

    @property
    def frame_bytes(self) -> int:
        """Bytes of the decoded, resized uint8 frames the collator hands to the GPU."""
        return self.num_frames * 3 * self.resized_height * self.resized_width

    def indices(self) -> np.ndarray:
        """The ONE global sampling decision (identical formula to the cache extractor)."""
        value = _sampling.build_global_indices(
            self.frame_start, self.frame_end_exclusive, self.num_frames
        )
        if self.indices_sha256 and _sampling.indices_digest(value) != self.indices_sha256:
            raise OnlineMediaError(
                f"{self.object_id[:16]}: recomputed frame indices differ from the recorded plan"
            )
        return value


def capped_resize(
    num_frames: int, native_height: int, native_width: int, steps: int,
    max_visual_tokens: int | None,
) -> tuple[int, int, bool]:
    """``smart_resize`` geometry, lowered only as far as needed to satisfy ``T * S <= cap``."""
    height, width, _ = REFERENCE.smart_resize_hw(num_frames, native_height, native_width)
    if max_visual_tokens is None or steps * (height // ALIGN) * (width // ALIGN) <= max_visual_tokens:
        return height, width, False
    low, high, best = ALIGN * ALIGN, PIXELS_PER_FRAME, None
    while low <= high:  # S is monotone non-decreasing in the per-frame pixel budget
        middle = (low + high) // 2
        h, w, _ = REFERENCE.smart_resize_hw(
            num_frames, native_height, native_width, pixels_per_frame=middle
        )
        if steps * (h // ALIGN) * (w // ALIGN) <= max_visual_tokens:
            best = (h, w)
            low = middle + 1
        else:
            high = middle - 1
    if best is None:
        raise ValueError(
            f"T={steps} cannot fit max_visual_tokens={max_visual_tokens} at any resolution"
        )
    return best[0], best[1], True


def plan_from_record(row: dict[str, Any]) -> OnlinePlan:
    return OnlinePlan(
        object_id=str(row["object_id"]),
        path=str(row["path"]),
        source=str(row.get("source", "unknown")),
        source_kind=str(row.get("source_kind", "video")),
        T=int(row["T"]),
        resized_height=int(row["resized_height"]),
        resized_width=int(row["resized_width"]),
        native_height=int(row["native_height"]),
        native_width=int(row["native_width"]),
        native_total_frames=int(row["native_total_frames"]),
        native_fps=float(row["native_fps"]),
        frame_fps=float(row.get("frame_fps") or 0.0),
        frame_start=int(row["frame_start"]),
        frame_end_exclusive=int(row["frame_end_exclusive"]),
        mode=str(row.get("mode", "exact")),
        indices_sha256=row.get("indices_sha256"),
    )


def load_online_plans(path: str | Path, needed: set[str] | None = None) -> dict[str, OnlinePlan]:
    """Read the prepared local manifest (``python -m vlm_grounding.tools.gam.prepare_data``)."""
    plans: dict[str, OnlinePlan] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if needed is not None and row["object_id"] not in needed:
                continue
            plan = plan_from_record(row)
            if plan.resized_height % ALIGN or plan.resized_width % ALIGN:
                raise ValueError(f"{plan.object_id[:16]}: resized geometry is not {ALIGN}-aligned")
            plans[plan.object_id] = plan
    return plans


def apply_token_cap(plan: OnlinePlan, max_visual_tokens: int | None) -> OnlinePlan:
    if max_visual_tokens is None or plan.visual_tokens <= max_visual_tokens:
        return plan
    height, width, capped = capped_resize(
        plan.num_frames, plan.native_height, plan.native_width, plan.T, max_visual_tokens
    )
    if not capped:
        # The recorded geometry is larger than smart_resize would choose; never silently grow.
        raise ValueError(f"{plan.object_id[:16]}: recorded geometry disagrees with smart_resize")
    return replace(plan, resized_height=height, resized_width=width, token_capped=True)


# --------------------------------------------------------------------------------------
# dataset
# --------------------------------------------------------------------------------------
class OnlineVideoDataset(QueryDataset):
    """Join each query to its video and use the actual decode plan for token budgeting."""

    def __init__(
        self,
        annotations: str | Path,
        data_config,
        pretrained_path: str,
        moment_token_start: int,
        num_slots: int,
        training: bool,
        *,
        online_objects: str | Path,
        max_visual_tokens: int | None = None,
    ) -> None:
        super().__init__(annotations, data_config, pretrained_path, moment_token_start,
                         num_slots, training)
        used_rows = np.unique(self._rows)
        object_of_row = {int(row): self._map_object_id[int(row)].decode() for row in used_rows}
        needed = set(object_of_row.values())
        plans = load_online_plans(online_objects, needed)
        missing = needed - set(plans)
        if missing:
            raise RuntimeError(
                f"{len(missing)} of {len(needed)} visual objects have no online plan in "
                f"{online_objects} (first: {sorted(missing)[:3]}). Run python -m vlm_grounding.tools.gam.prepare_data."
            )
        self.max_visual_tokens = max_visual_tokens
        self.plans = {oid: apply_token_cap(plan, max_visual_tokens) for oid, plan in plans.items()}
        # Mapping arrays come from np.load and are shared; work on private copies.
        self._map_T = np.array(self._map_T, dtype=np.int64)
        self._map_S = np.array(self._map_S, dtype=np.int64)
        self._map_h = np.array(self._map_h, dtype=np.int64)
        self._map_w = np.array(self._map_w, dtype=np.int64)
        changed_geometry = 0
        for row, oid in object_of_row.items():
            plan = self.plans[oid]
            if plan.T != int(self._map_T[row]):
                raise RuntimeError(
                    f"{oid[:16]}: online plan T={plan.T} != mapping T={int(self._map_T[row])}; "
                    "T defines the time grid of the targets and must not change"
                )
            if plan.S != int(self._map_S[row]):
                changed_geometry += 1
            self._map_S[row] = plan.S
            self._map_h[row] = plan.spatial_h
            self._map_w[row] = plan.spatial_w
        self.online_summary = {
            "objects": len(self.plans),
            "exact_source": sum(p.mode == "exact" for p in self.plans.values()),
            "replanned_source": sum(p.mode != "exact" for p in self.plans.values()),
            "token_capped_objects": sum(p.token_capped for p in self.plans.values()),
            "objects_with_changed_S": changed_geometry,
            "max_visual_tokens": max_visual_tokens,
            "visual_tokens_max": max(p.visual_tokens for p in self.plans.values()),
        }

    def locator(self, index: int) -> dict[str, Any]:
        row = int(self._rows[int(index)])
        oid = self._map_object_id[row].decode()
        plan = self.plans[oid]
        return {
            "object_id": oid,
            "shard_rel": plan.path,
            "T": plan.T,
            "S": plan.S,
            "spatial_h": plan.spatial_h,
            "spatial_w": plan.spatial_w,
        }

    def object_bytes(self, index) -> int:
        row = int(self._rows[self._unwrap_index(index)])
        return self.plans[self._map_object_id[row].decode()].frame_bytes

    def batch_cost_bytes(self, indices: list) -> int:
        """Decoded-frame bytes a batch will hold, counting each distinct video once."""
        seen: set[str] = set()
        total = 0
        for index in indices:
            row = int(self._rows[self._unwrap_index(index)])
            oid = self._map_object_id[row].decode()
            if oid not in seen:
                seen.add(oid)
                total += self.plans[oid].frame_bytes
        return total


# --------------------------------------------------------------------------------------
# CPU: decode + resize
# --------------------------------------------------------------------------------------
class OnlineVideoCollator:
    """Pad queries and decode each distinct video once per batch.

    Emits ``spatial_video_frames`` (ragged list of uint8 ``[2T, 3, h, w]``) and
    ``spatial_video_grids`` (``[U, 3]`` = T, grid_h, grid_w); :class:`OnlineVisionEncoder`
    turns them into ``spatial_video_tokens`` on the GPU.
    """

    def __init__(
        self,
        pad_token_id: int,
        num_slots: int,
        plans: dict[str, OnlinePlan],
        video_processor,
        decode_threads: int = 8,
        chunk_frames: int = 64,
        raw_chunk_mib: int = 128,
        decord_threads: int = 1,
        retries: int = 2,
        evict_page_cache: bool = True,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.num_slots = int(num_slots)
        self.plans = plans
        self.video_processor = video_processor
        self.decode_threads = max(1, int(decode_threads))
        self.chunk_frames = max(2, (int(chunk_frames) // 2) * 2)
        self.raw_chunk_bytes = int(raw_chunk_mib) * 2**20
        self.decord_threads = max(1, int(decord_threads))
        self.retries = max(0, int(retries))
        self.evict_page_cache = bool(evict_page_cache)
        self._pool: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self.stats = {"decodes": 0, "decode_seconds": 0.0, "frames": 0, "frame_bytes": 0,
                      "retries": 0, "failures": 0}

    # ---- decode -------------------------------------------------------------------
    def _resize(self, frames: torch.Tensor, plan: OnlinePlan) -> torch.Tensor:
        if tuple(frames.shape[-2:]) == (plan.resized_height, plan.resized_width):
            return frames
        from transformers.image_utils import SizeDict

        return self.video_processor.resize(
            frames,
            size=SizeDict(height=plan.resized_height, width=plan.resized_width),
            resample=self.video_processor.resample,
        )

    def _decode_once(self, plan: OnlinePlan) -> torch.Tensor:
        indices = plan.indices()
        path = plan.path
        if plan.source_kind == "frames":
            files = REFERENCE.sorted_frame_files(Path(path))
            total = len(files)
        else:
            from decord import VideoReader, cpu

            if not os.path.isfile(path):
                raise OnlineMediaError(f"{plan.object_id[:16]}: missing video {path}")
            reader = VideoReader(path, ctx=cpu(0), num_threads=self.decord_threads)
            total = len(reader)
            if plan.native_fps > 0 and abs(float(reader.get_avg_fps()) - plan.native_fps) > 1e-3:
                raise OnlineMediaError(f"{plan.object_id[:16]}: native fps changed: {path}")
        if total != plan.native_total_frames:
            raise OnlineMediaError(
                f"{plan.object_id[:16]}: {total} frames, plan recorded "
                f"{plan.native_total_frames}: {path}"
            )
        per_pair = plan.native_height * plan.native_width * 3 * 2
        step = min(self.chunk_frames, max(2, int(self.raw_chunk_bytes // per_pair) * 2))
        output = torch.empty(
            (plan.num_frames, 3, plan.resized_height, plan.resized_width), dtype=torch.uint8
        )
        for start in range(0, plan.num_frames, step):
            stop = min(start + step, plan.num_frames)
            ids = indices[start:stop]
            if plan.source_kind == "frames":
                from PIL import Image

                stack = []
                for i in ids:
                    with Image.open(files[int(i)]) as image:
                        stack.append(np.asarray(image.convert("RGB")))
                raw = np.stack(stack)
            else:
                raw = reader.get_batch(ids).asnumpy()
            if raw.shape != (len(ids), plan.native_height, plan.native_width, 3):
                raise OnlineMediaError(
                    f"{plan.object_id[:16]}: decoded geometry {raw.shape} != plan "
                    f"{(len(ids), plan.native_height, plan.native_width, 3)}: {path}"
                )
            # Same layout the HF video processor builds before its own resize: [n, C, H, W].
            frames = torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous()
            output[start:stop] = self._resize(frames, plan)
            del raw, frames
        if plan.source_kind != "frames":
            del reader
            if self.evict_page_cache:
                # One pass over ~1.3 TB of video per epoch must not pin the page cache.
                try:
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(fd)
                except OSError:
                    pass
        return output

    def decode(self, object_id: str) -> torch.Tensor:
        plan = self.plans[object_id]
        started = time.time()
        attempt = 0
        while True:
            try:
                frames = self._decode_once(plan)
                break
            except Exception:
                attempt += 1
                with self._lock:
                    self.stats["retries"] += 1
                if attempt > self.retries:
                    with self._lock:
                        self.stats["failures"] += 1
                    raise
                time.sleep(2.0 * attempt)
        with self._lock:
            self.stats["decodes"] += 1
            self.stats["decode_seconds"] += time.time() - started
            self.stats["frames"] += plan.num_frames
            self.stats["frame_bytes"] += plan.frame_bytes
        return frames

    def _get_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            with self._lock:
                if self._pool is None:
                    self._pool = ThreadPoolExecutor(
                        max_workers=self.decode_threads, thread_name_prefix="video-decode"
                    )
        return self._pool

    def decode_many(self, object_ids: list[str]) -> dict[str, torch.Tensor | BaseException]:
        """Decode distinct videos in parallel; a failure is returned, not raised."""

        def safe(oid: str):
            try:
                return self.decode(oid)
            except BaseException as error:  # noqa: BLE001 -- reported to the caller
                return error

        if len(object_ids) <= 1 or self.decode_threads <= 1:
            return {oid: safe(oid) for oid in object_ids}
        return dict(zip(object_ids, self._get_pool().map(safe, object_ids)))

    def reader_stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.stats)

    def collate_rank(self, logical, selected, frames_by_object=None):
        """Keep positions and loss denominators identical when a logical batch spans ranks."""
        if not logical:
            raise ValueError("A logical batch must contain at least one query")
        # An empty rank still participates in synchronization, with a zero-weight example.
        batch = self(
            selected or logical[:1],
            frames_by_object=frames_by_object,
            text_width=max(x["input_ids"].numel() for x in logical),
        )
        batch["spatial_pad_steps"] = max(x["cache_locator"]["T"] for x in logical)
        batch["spatial_pad_tokens"] = max(x["cache_locator"]["T"] * x["cache_locator"]["S"] for x in logical)
        batch["_logical_samples"] = len(logical)
        batch["_logical_positives"] = sum(x["targets"].numel() > 0 for x in logical)
        batch["_rank_examples"] = len(selected)
        return batch

    def __call__(
        self,
        examples: list[dict[str, Any]],
        frames_by_object: dict[str, torch.Tensor] | None = None,
        *,
        text_width: int | None = None,
    ) -> dict[str, Any]:
        batch_size = len(examples)
        max_text_length = text_width or max(example["input_ids"].numel() for example in examples)
        input_ids = torch.full((batch_size, max_text_length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_text_length), dtype=torch.long)
        moment_mask = torch.zeros((batch_size, max_text_length), dtype=torch.bool)
        for position, example in enumerate(examples):
            length = example["input_ids"].numel()
            start = max_text_length - length
            input_ids[position, start:] = example["input_ids"]
            attention_mask[position, start:] = example["attention_mask"]
            moment_mask[position, start:] = example["moment_mask"]
        if not torch.all(moment_mask.sum(dim=1) == self.num_slots):
            raise RuntimeError("Every sample must contain exactly num_slots moment tokens")

        slot_of_object: dict[str, int] = {}
        distinct: list[dict[str, Any]] = []
        index_map: list[int] = []
        for example in examples:
            locator = example["cache_locator"]
            slot = slot_of_object.get(locator["object_id"])
            if slot is None:
                slot = len(distinct)
                slot_of_object[locator["object_id"]] = slot
                distinct.append(locator)
            index_map.append(slot)
        object_ids = [locator["object_id"] for locator in distinct]
        if frames_by_object is None:
            frames_by_object = self.decode_many(object_ids)
        frames = []
        for oid in object_ids:
            value = frames_by_object[oid]
            if isinstance(value, BaseException):
                raise OnlineMediaError(f"cannot decode {self.plans[oid].path}") from value
            frames.append(value)

        batch: dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            "spatial_video_frames": frames,
            "spatial_object_ids": object_ids,
            "spatial_video_grids": torch.tensor(
                [[self.plans[oid].T, self.plans[oid].grid_h, self.plans[oid].grid_w]
                 for oid in object_ids], dtype=torch.long),
            "spatial_video_index": torch.tensor(index_map, dtype=torch.long),
            "spatial_video_lengths": torch.tensor(
                [locator["S"] for locator in distinct], dtype=torch.long),
            "spatial_video_steps": torch.tensor(
                [locator["T"] for locator in distinct], dtype=torch.long),
            "targets": [example["targets"] for example in examples],
            "durations": torch.tensor(
                [example["duration"] for example in examples], dtype=torch.float32),
        }
        for key in (
            "sample_id", "qid", "video_id", "video_relpath", "video_path", "query",
            "source", "source_split", "annotation_scope", "quality_flags",
            "frame_indices", "decoder_fps",
        ):
            batch[key] = [example[key] for example in examples]
        batch["cache_locator"] = [example["cache_locator"] for example in examples]
        return batch


_RAGGED_OBJECT_KEYS = ("spatial_video_frames", "spatial_object_ids")
_OBJECT_TENSOR_KEYS = ("spatial_video_grids", "spatial_video_steps", "spatial_video_lengths")
_SPECIAL_KEYS = frozenset(
    _RAGGED_OBJECT_KEYS + _OBJECT_TENSOR_KEYS
    + ("spatial_video_tokens", "spatial_video_index", "spatial_pad_steps", "spatial_pad_tokens")
)


def slice_online_batch(batch: dict[str, Any], start: int, end: int) -> dict[str, Any]:
    """Return one physical chunk of a logical batch.

    Logical-batch video padding (``spatial_pad_*``) is preserved, so RoPE positions of the
    query do not depend on how the logical batch is split physically.
    """
    return select_online_batch(batch, slice(start, end))


def select_online_batch(batch: dict[str, Any], indices: list[int] | slice) -> dict[str, Any]:
    """Gather a physical row, remapping its distinct videos in order of first use."""
    def select(value):
        if isinstance(indices, slice) or torch.is_tensor(value):
            return value[indices]
        return [value[i] for i in indices]

    out = {key: select(value) for key, value in batch.items() if key not in _SPECIAL_KEYS}
    out["spatial_pad_steps"] = int(
        batch.get("spatial_pad_steps", batch["spatial_video_steps"].max().item()))
    if "spatial_pad_tokens" in batch:
        out["spatial_pad_tokens"] = int(batch["spatial_pad_tokens"])
    old = batch["spatial_video_index"][indices].tolist()
    slots = list(dict.fromkeys(old))
    mapping = {value: index for index, value in enumerate(slots)}
    out["spatial_video_index"] = torch.tensor([mapping[value] for value in old], dtype=torch.long)
    for key in (*_RAGGED_OBJECT_KEYS, "spatial_video_tokens"):
        if key in batch:
            out[key] = [batch[key][slot] for slot in slots]
    for key in _OBJECT_TENSOR_KEYS:
        out[key] = batch[key][slots]
    return out


# --------------------------------------------------------------------------------------
# GPU: frozen vision tower
# --------------------------------------------------------------------------------------
class OnlineVisionEncoder:
    """uint8 frames -> ``[T, S, 1024]`` BF16 through the frozen Qwen3.5 vision tower."""

    def __init__(self, visual, video_processor, device, chunk_frames: int = 64) -> None:
        self.visual = visual
        self.video_processor = video_processor
        self.device = torch.device(device)
        self.chunk_frames = max(2, (int(chunk_frames) // 2) * 2)
        self.merge = int(getattr(visual, "spatial_merge_size", SPATIAL_MERGE_SIZE))
        if self.merge != SPATIAL_MERGE_SIZE:
            raise ValueError("unexpected vision spatial_merge_size")
        if any(parameter.requires_grad for parameter in visual.parameters()):
            raise ValueError("the online path requires a frozen vision tower (freeze_vision)")
        self.dtype = next(visual.parameters()).dtype
        self.stats = {"objects": 0, "seconds": 0.0, "tokens": 0, "reused": 0}

    def _patches(self, frames: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        """Processor ``rescale_and_normalize`` + the patch layout of
        ``Qwen3VLVideoProcessor._preprocess`` (transformers 5.6), on the model device."""
        vp = self.video_processor
        video = vp.rescale_and_normalize(
            frames.unsqueeze(0), True, float(vp.rescale_factor), True,
            tuple(vp.image_mean), tuple(vp.image_std),
        )
        batch, frames_n, channel, height, width = video.shape
        grid_t = frames_n // TEMPORAL_PATCH_SIZE
        grid_h, grid_w = height // PATCH_SIZE, width // PATCH_SIZE
        patches = video.view(
            batch, grid_t, TEMPORAL_PATCH_SIZE, channel,
            grid_h // self.merge, self.merge, PATCH_SIZE,
            grid_w // self.merge, self.merge, PATCH_SIZE,
        ).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
        flat = patches.reshape(
            grid_t * grid_h * grid_w, channel * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE)
        return flat, [grid_t, grid_h, grid_w]

    @torch.no_grad()
    def encode(self, frames: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        steps, grid_h, grid_w = (int(value) for value in grid)
        if frames.dtype != torch.uint8 or frames.shape[0] != steps * TEMPORAL_PATCH_SIZE:
            raise ValueError(f"expected uint8 [2T, 3, h, w] frames, got {tuple(frames.shape)}")
        spatial = (grid_h // self.merge) * (grid_w // self.merge)
        was_training = self.visual.training
        if was_training:
            self.visual.eval()
        parts = []
        try:
            for start in range(0, frames.shape[0], self.chunk_frames):
                chunk = frames[start:start + self.chunk_frames].to(self.device, non_blocking=True)
                patches, chunk_grid = self._patches(chunk)
                if chunk_grid[1:] != [grid_h, grid_w]:
                    raise RuntimeError(f"patch grid {chunk_grid} != planned {(grid_h, grid_w)}")
                grid_thw = torch.tensor([chunk_grid], device=self.device, dtype=torch.long)
                output = self.visual(
                    patches.to(self.dtype), grid_thw=grid_thw, return_dict=True
                ).pooler_output
                if output.ndim != 2 or output.shape[0] != chunk_grid[0] * spatial:
                    raise RuntimeError(f"unexpected vision output {tuple(output.shape)}")
                parts.append(output.reshape(chunk_grid[0], spatial, -1))
                del chunk, patches, output
        finally:
            if was_training:
                self.visual.train()
        tokens = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        if tokens.shape != (steps, spatial, HIDDEN) or tokens.dtype != torch.bfloat16:
            raise RuntimeError(f"vision tokens {tuple(tokens.shape)} {tokens.dtype}")
        if not bool(torch.isfinite(tokens).all()):
            raise RuntimeError("nonfinite vision features")
        return tokens

    def attach(self, batch: dict[str, Any], cache: dict[str, torch.Tensor] | None = None) -> dict[str, Any]:
        """Add ``spatial_video_tokens`` for the distinct videos of ``batch``.

        ``cache`` (object_id -> GPU features) lets consecutive physical chunks of one update
        reuse a video they share; the caller evicts entries no later chunk needs.
        """
        started = time.monotonic()
        tokens = []
        for oid, frames, grid in zip(
            batch["spatial_object_ids"], batch["spatial_video_frames"],
            batch["spatial_video_grids"].tolist(),
        ):
            value = None if cache is None else cache.get(oid)
            if value is None:
                value = self.encode(frames, grid)
                self.stats["objects"] += 1
                self.stats["tokens"] += int(value.shape[0] * value.shape[1])
                if cache is not None:
                    cache[oid] = value
            else:
                self.stats["reused"] += 1
            tokens.append(value)
        # The frames have served their purpose. Leaving them in the dict would make DDP's
        # input scatter copy every uint8 frame of the chunk onto the GPU for nothing.
        batch.pop("spatial_video_frames")
        batch["spatial_video_tokens"] = tokens
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.stats["seconds"] += time.monotonic() - started
        return batch


def manifest_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()
