#!/usr/bin/env python3
"""adaptive512eq video-feature extraction core for Qwen3.5-0.8B.

Derived from (read-only, never modified in place):
  version2/result-v2/iter-v34/code/tools/extract_qwen35_features.py
  version3/Combine-ALL-data/extract-st-evidence/extract_qwen35_features_v2.py
  version2/result-v4/qwen-hc2f-full-omtg/scripts/extract_features_manifest.py

Fixed contract (identical for ActivityNet / ST-Evidence / Soccer):
  pixels_per_frame   = 262144        (= 512*512 max AREA budget per raw frame)
  seconds_per_token  = 0.5           (=> ~2 feature tokens/sec)
  raw sampling       = 2*ceil(duration/0.5) uniformly spaced frames (~4 raw fps)
  resize             = Qwen native smart_resize, original aspect ratio kept,
                       H/W aligned to patch_size*spatial_merge_size = 32.
                       No stretch / crop / letterbox / forced upscale.
  temporal patch     = 2
  spatial pooling    = mean over the spatial tokens of each temporal step
  output             = NPZ key "features", float32 [T, 1024]

Two implementation facts about this checkpoint that this module relies on and
verifies at runtime (see `--self-test`):

1. `Qwen3_5VisionModel.forward` builds
       cu_seqlens = repeat_interleave(grid_h*grid_w, grid_t).cumsum()
   i.e. vision self-attention is restricted to ONE TEMPORAL STEP at a time, and
   both `rot_pos_emb` (spatial row/col only, repeated per frame) and
   `fast_pos_embed_interpolate` (depends on h,w only, repeated per frame) are
   frame-local.  Therefore every temporal step is processed *independently*:
   temporal chunking is mathematically exact, not an approximation.

2. `smart_resize` picks (h_bar, w_bar) from
       beta = sqrt(num_frames*H*W / max_pixels),  max_pixels = num_frames*ppf
   so for the two branches that can fire on real data -- `align_only` and
   `downscale` -- both the trigger (`h_bar*w_bar > ppf`) and the scale
   (`beta = sqrt(H*W/ppf)`) are INDEPENDENT of the frame count.  Passing
   `longest_edge = chunk_frames*ppf` for a chunk therefore reproduces the exact
   same (h_bar, w_bar) as the whole video.
   The third branch, the total-pixel MINIMUM `n*h_bar*w_bar < shortest_edge`, is
   *not* frame-count free, so a small trailing chunk could upscale where the whole
   video did not.  `_forward_chunk` therefore disables that minimum for real chunks
   (see the comment there); this is provably inert, because a video is only chunked
   when `num_frames >= 4` and `h_bar*w_bar >= 1024`, i.e. the whole-video plan
   already exceeded `MIN_TOTAL_PIXELS` and could not have upscaled either.
   Either way the extractor asserts the realised grid against the predicted
   (h_bar, w_bar) on EVERY chunk, so a divergence fails loudly instead of writing
   a cache entry with wrong provenance.

`BATCHED_VISION_ATTENTION` replaces the stock per-segment Python loop (which the
sdpa path runs `grid_t` times per block, 12 blocks per chunk) with one batched
SDPA call over the equal-length segments.  Block-diagonal attention over B
segments of equal length L is exactly a batch of B independent L-length
attentions, so this is an exact rewrite; `--self-test` proves it numerically
against the stock path.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

# ----------------------------------------------------------------------------
# fixed adaptive512eq constants
# ----------------------------------------------------------------------------
PIXELS_PER_FRAME = 262144          # 512*512 area budget per raw frame
SECONDS_PER_TOKEN = 0.5            # ~2 feature tokens / second
MIN_TOTAL_PIXELS = 4096            # historical --min-total-pixels
TEMPORAL_PATCH_SIZE = 2
PATCH_SIZE = 16
SPATIAL_MERGE_SIZE = 2
ALIGN = PATCH_SIZE * SPATIAL_MERGE_SIZE   # 32
HIDDEN = 1024
RESIZE_MODE = "adaptive_aspect_ratio"
CACHE_TAG = "adaptive512eq"

VIDEO_SUFFIXES = (".mp4", ".mkv", ".webm", ".avi", ".mov", ".m4v")
FRAME_SUFFIXES = (".jpg", ".jpeg", ".png")


# ----------------------------------------------------------------------------
# planning
# ----------------------------------------------------------------------------
def expected_tokens(duration: float, seconds_per_token: float = SECONDS_PER_TOKEN) -> int:
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"duration must be finite and positive, got {duration}")
    return math.ceil(duration / seconds_per_token)


def frame_count_for_duration(duration: float, seconds_per_token: float = SECONDS_PER_TOKEN) -> int:
    """2*ceil(D/S) -- even, yields ceil(D/S) temporal tokens (temporal_patch_size=2)."""
    return 2 * expected_tokens(duration, seconds_per_token)


def smart_resize_hw(
    num_frames: int,
    height: int,
    width: int,
    pixels_per_frame: int = PIXELS_PER_FRAME,
    min_total_pixels: int = MIN_TOTAL_PIXELS,
) -> tuple[int, int, str]:
    """Byte-for-byte the transformers Qwen3VL `smart_resize`, plus which branch fired.

    max_pixels = num_frames * pixels_per_frame  (a per-frame AREA budget).
    """
    factor = ALIGN
    temporal_factor = TEMPORAL_PATCH_SIZE
    max_pixels = num_frames * pixels_per_frame
    if height < factor or width < factor:
        raise ValueError(f"height:{height} or width:{width} must be larger than factor:{factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = math.ceil(num_frames / temporal_factor) * temporal_factor
    branch = "align_only"
    if t_bar * h_bar * w_bar > max_pixels:
        branch = "downscale"
        beta = math.sqrt((num_frames * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_total_pixels:
        branch = "upscale"
        beta = math.sqrt(min_total_pixels / (num_frames * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar), branch


def even_chunks(num_frames: int, max_frames_per_chunk: int) -> list[tuple[int, int]]:
    """Split [0, num_frames) into EVEN-sized contiguous chunks.

    num_frames is always even (2*ceil(D/S)) and max_frames_per_chunk is forced
    even, so every chunk holds a whole number of temporal patches and the
    chunked temporal patching is identical to the whole-video one.  Frame
    indices are decided ONCE globally; chunks only slice that array.
    """
    if num_frames % 2:
        raise ValueError(f"num_frames must be even, got {num_frames}")
    step = max(2, (max_frames_per_chunk // 2) * 2)
    out = []
    start = 0
    while start < num_frames:
        end = min(start + step, num_frames)
        out.append((start, end))
        start = end
    assert all((e - s) % 2 == 0 for s, e in out), out
    assert out[0][0] == 0 and out[-1][1] == num_frames
    return out


# ----------------------------------------------------------------------------
# decoding: video files (decord) and pre-extracted frame folders
# ----------------------------------------------------------------------------
_NUM_RE = re.compile(r"(\d+)")


def sorted_frame_files(folder: Path) -> list[Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in FRAME_SUFFIXES]

    def key(p: Path):
        m = _NUM_RE.findall(p.stem)
        return (int(m[-1]) if m else 0, p.name)

    return sorted(files, key=key)


def probe_source(path: Path, frame_fps: float) -> dict[str, Any]:
    """Native geometry + frame count + fps, without decoding pixels we don't need."""
    if path.is_dir():
        files = sorted_frame_files(path)
        if not files:
            raise RuntimeError(f"frame folder has no images: {path}")
        from PIL import Image

        with Image.open(files[0]) as im:
            width, height = im.size
        return {
            "kind": "frames",
            "total_frames": len(files),
            "fps": float(frame_fps),
            "native_height": int(height),
            "native_width": int(width),
            "decoded_duration": len(files) / float(frame_fps),
        }
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
    total = len(reader)
    fps = float(reader.get_avg_fps())
    if total < 1 or not math.isfinite(fps) or fps <= 0:
        raise RuntimeError(f"invalid video metadata for {path}: frames={total}, fps={fps}")
    frame0 = reader[0].asnumpy()
    del reader
    return {
        "kind": "video",
        "total_frames": int(total),
        "fps": fps,
        "native_height": int(frame0.shape[0]),
        "native_width": int(frame0.shape[1]),
        "decoded_duration": total / fps,
    }


def uniform_indices(total_frames: int, num_frames: int) -> np.ndarray:
    """The ONE global sampling decision. Identical formula to the historical extractor."""
    return np.linspace(0, total_frames - 1, num_frames).round().astype(np.int64)


def decode_indices(path: Path, indices: np.ndarray, decode_threads: int = 2) -> np.ndarray:
    """Decode exactly the requested frame indices as uint8 HWC RGB."""
    if path.is_dir():
        from PIL import Image

        files = sorted_frame_files(path)
        return np.stack(
            [np.asarray(Image.open(files[i]).convert("RGB")) for i in indices], axis=0
        )
    from decord import VideoReader, cpu

    reader = VideoReader(str(path), ctx=cpu(0), num_threads=decode_threads)
    frames = reader.get_batch(indices).asnumpy()
    del reader
    return frames


# ----------------------------------------------------------------------------
# exact batched vision attention (optional, verified by --self-test)
# ----------------------------------------------------------------------------
_PATCHED = False


def enable_batched_vision_attention() -> None:
    """Replace the per-segment Python loop with one batched SDPA call.

    Stock sdpa path (`Qwen3_5VisionAttention.forward`, non-flash branch) splits
    q/k/v on cu_seqlens and loops -- `grid_t` iterations per block, 12 blocks per
    forward.  All segments of a single video share length grid_h*grid_w, so the
    loop is exactly a batch: reshape (1, heads, B*L, d) -> (B, heads, L, d), one
    SDPA call, reshape back.  Falls back to the stock loop when the segment
    lengths are not all equal.
    """
    global _PATCHED
    if _PATCHED:
        return
    import torch.nn.functional as F
    from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

    stock_forward = mq.Qwen3_5VisionAttention.forward

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None,
                position_embeddings=None, **kwargs):
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        if not lengths or len(set(lengths)) != 1:
            return stock_forward(self, hidden_states, cu_seqlens,
                                 rotary_pos_emb=rotary_pos_emb,
                                 position_embeddings=position_embeddings, **kwargs)
        seg_len = lengths[0]
        n_seg = len(lengths)
        seq_length = hidden_states.shape[0]
        if seq_length != seg_len * n_seg:
            return stock_forward(self, hidden_states, cu_seqlens,
                                 rotary_pos_emb=rotary_pos_emb,
                                 position_embeddings=position_embeddings, **kwargs)
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_length, 3, self.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = mq.apply_rotary_pos_emb_vision(q, k, cos, sin)
        # (S, heads, d) -> (n_seg, heads, seg_len, d)
        head_dim = q.shape[-1]
        q = q.view(n_seg, seg_len, self.num_heads, head_dim).transpose(1, 2)
        k = k.view(n_seg, seg_len, self.num_heads, head_dim).transpose(1, 2)
        v = v.view(n_seg, seg_len, self.num_heads, head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=self.scaling
        )
        out = out.transpose(1, 2).reshape(seq_length, -1).contiguous()
        return self.proj(out)

    mq.Qwen3_5VisionAttention.forward = forward
    _PATCHED = True


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def load_model(model_path: str | Path, device: torch.device, attn: str = "sdpa"):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, dtype=torch.bfloat16, attn_implementation=attn
    ).to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, processor


# ----------------------------------------------------------------------------
# core forward
# ----------------------------------------------------------------------------
def _forward_chunk(
    model,
    processor,
    frames_chunk: np.ndarray,
    metadata_kwargs: dict[str, Any],
    pixels_per_frame: int,
    min_total_pixels: int,
    device: torch.device,
    expect_hw: tuple[int, int] | None,
    total_num_frames_planned: int,
) -> tuple[torch.Tensor, list[int]]:
    """One temporal chunk -> [chunk_T, 1024] (mean over spatial tokens)."""
    from transformers.video_utils import VideoMetadata

    n = int(frames_chunk.shape[0])
    if n % 2:
        raise RuntimeError(f"chunk frame count must be even, got {n}")
    metadata = VideoMetadata(
        total_num_frames=metadata_kwargs["total_num_frames"],
        fps=metadata_kwargs["fps"],
        duration=metadata_kwargs["duration"],
        video_backend=metadata_kwargs["video_backend"],
        height=int(frames_chunk.shape[1]),
        width=int(frames_chunk.shape[2]),
        frames_indices=metadata_kwargs["frames_indices"],
    )
    processed = processor.video_processor(
        videos=[frames_chunk],
        video_metadata=[metadata],
        do_sample_frames=False,
        size={
            # longest_edge scales with the chunk so the per-frame AREA budget is
            # unchanged: smart_resize's downscale beta = sqrt(H*W/pixels_per_frame) and
            # its trigger h_bar*w_bar > pixels_per_frame are both frame-count free.
            # shortest_edge is smart_resize's *total*-pixel MINIMUM, and its trigger
            # (n*h_bar*w_bar < shortest_edge) is NOT frame-count free.  Leaving it at the
            # whole-video value would let a small trailing chunk take the upscale branch
            # that the whole video did not, so it is disabled for real chunks.  That is
            # provably inert rather than a semantic change: a video is only chunked when
            # num_frames > chunk_frames >= 4, and h_bar*w_bar >= 32*32, so the whole-video
            # plan already had num_frames*h_bar*w_bar >= 4096 == MIN_TOTAL_PIXELS and could
            # never have taken the upscale branch itself.
            "shortest_edge": int(min_total_pixels) if n == total_num_frames_planned else 1,
            "longest_edge": int(n * pixels_per_frame),
        },
        return_tensors="pt",
    )
    grid = processed["video_grid_thw"]
    grid_t, grid_h, grid_w = (int(x) for x in grid[0].tolist())
    # Asserted for EVERY chunk, including a single whole-video "chunk": the grid the
    # processor actually produced must equal the (h_bar, w_bar) this module predicted
    # from the whole-video plan.  This is what makes chunking provably equivalent, and
    # it also guarantees the provenance we record is the geometry that really ran
    # (e.g. a container whose reported size differs from the decoded frames fails loudly
    # instead of being written with a wrong resized H x W).
    if expect_hw is not None and (grid_h, grid_w) != expect_hw:
        raise RuntimeError(
            f"processor grid (h,w)=({grid_h},{grid_w}) != predicted {expect_hw} "
            f"for {n} frames of {frames_chunk.shape[1]}x{frames_chunk.shape[2]}; "
            "refusing to write a cache entry whose provenance would be wrong"
        )
    if grid_t != n // TEMPORAL_PATCH_SIZE:
        raise RuntimeError(f"grid_t={grid_t} != {n}//{TEMPORAL_PATCH_SIZE}")
    pixel_values = processed["pixel_values_videos"].to(
        device=device, dtype=next(model.parameters()).dtype
    )
    grid = grid.to(device=device)
    with torch.inference_mode():
        output = model.model.get_video_features(pixel_values, grid, return_dict=True)
    pooler = output.pooler_output
    tokens = pooler[0] if isinstance(pooler, (tuple, list)) else pooler
    if tokens.ndim == 3 and tokens.shape[0] == 1:
        tokens = tokens[0]
    merge = int(model.model.visual.spatial_merge_size)
    if grid_h % merge or grid_w % merge:
        raise RuntimeError(f"grid {[grid_t, grid_h, grid_w]} incompatible with merge={merge}")
    spatial_tokens = (grid_h // merge) * (grid_w // merge)
    expected = grid_t * spatial_tokens
    if tokens.shape[0] != expected:
        raise RuntimeError(
            f"Qwen returned {tokens.shape[0]} video tokens; expected {expected} "
            f"from grid={[grid_t, grid_h, grid_w]} merge={merge}"
        )
    feats = tokens.reshape(grid_t, spatial_tokens, -1).mean(dim=1)
    return feats.float().cpu(), [grid_t, grid_h, grid_w]


def extract_video_feature(
    model,
    processor,
    path: Path,
    duration: float,
    device: torch.device,
    *,
    seconds_per_token: float = SECONDS_PER_TOKEN,
    pixels_per_frame: int = PIXELS_PER_FRAME,
    min_total_pixels: int = MIN_TOTAL_PIXELS,
    frame_fps: float = 6.0,
    max_frames_per_chunk: int = 0,
    decode_threads: int = 2,
    probe: dict[str, Any] | None = None,
    frames: np.ndarray | None = None,
    indices: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """adaptive512eq features for one video: float32 [T,1024] + full provenance."""
    t0 = time.perf_counter()
    if probe is None:
        probe = probe_source(path, frame_fps)
    num_frames = frame_count_for_duration(duration, seconds_per_token)
    expect_T = num_frames // TEMPORAL_PATCH_SIZE

    # --- ONE global sampling decision -------------------------------------
    if indices is None:
        indices = uniform_indices(probe["total_frames"], num_frames)
    if indices.shape[0] != num_frames:
        raise RuntimeError(f"indices {indices.shape[0]} != num_frames {num_frames}")

    # --- ONE global resize decision ---------------------------------------
    h_bar, w_bar, branch = smart_resize_hw(
        num_frames, probe["native_height"], probe["native_width"],
        pixels_per_frame, min_total_pixels,
    )
    if h_bar % ALIGN or w_bar % ALIGN:
        raise RuntimeError(f"resized {h_bar}x{w_bar} not aligned to {ALIGN}")
    expect_hw = (h_bar // PATCH_SIZE, w_bar // PATCH_SIZE)

    t_decode = 0.0
    if frames is None:
        d0 = time.perf_counter()
        frames = decode_indices(path, indices, decode_threads)
        t_decode = time.perf_counter() - d0
    if frames.shape[0] != num_frames:
        raise RuntimeError(f"decoded {frames.shape[0]} frames != {num_frames}")

    metadata_kwargs = {
        "total_num_frames": probe["total_frames"],
        "fps": probe["fps"],
        "duration": probe["decoded_duration"],
        "video_backend": "decord" if probe["kind"] == "video" else "frames",
        "frames_indices": indices,
    }
    chunk_frames = num_frames if max_frames_per_chunk <= 0 else max_frames_per_chunk
    spans = even_chunks(num_frames, chunk_frames)
    parts, grids = [], []
    fwd0 = time.perf_counter()
    for start, end in spans:
        feats, grid = _forward_chunk(
            model, processor, frames[start:end], metadata_kwargs,
            pixels_per_frame, min_total_pixels, device, expect_hw, num_frames,
        )
        parts.append(feats)
        grids.append(grid)
    t_forward = time.perf_counter() - fwd0

    array = torch.cat(parts, dim=0).numpy().astype(np.float32, copy=False)
    if array.shape != (expect_T, HIDDEN):
        raise RuntimeError(f"feature shape {array.shape} != {(expect_T, HIDDEN)}")
    if not np.isfinite(array).all():
        raise RuntimeError("feature array is not finite")

    grid_h, grid_w = grids[0][1], grids[0][2]
    if any((g[1], g[2]) != (grid_h, grid_w) for g in grids):
        raise RuntimeError(f"inconsistent chunk grids: {grids}")
    if sum(g[0] for g in grids) != expect_T:
        raise RuntimeError(f"chunk grid_t sum {sum(g[0] for g in grids)} != {expect_T}")
    # resized geometry recorded from the grid the processor really returned
    # (identical to (h_bar, w_bar) -- asserted per chunk above)
    if (grid_h * PATCH_SIZE, grid_w * PATCH_SIZE) != (h_bar, w_bar):
        raise RuntimeError(
            f"grid {grid_h}x{grid_w} -> {grid_h * PATCH_SIZE}x{grid_w * PATCH_SIZE} "
            f"disagrees with predicted resize {h_bar}x{w_bar}")
    h_bar, w_bar = grid_h * PATCH_SIZE, grid_w * PATCH_SIZE

    diagnostics = {
        "source_path": str(path),
        "source_kind": probe["kind"],
        "native_height": probe["native_height"],
        "native_width": probe["native_width"],
        "decoded_frame_height": int(frames.shape[1]),
        "decoded_frame_width": int(frames.shape[2]),
        "native_total_frames": probe["total_frames"],
        "native_fps": round(float(probe["fps"]), 6),
        "decoded_duration": round(float(probe["decoded_duration"]), 6),
        "annotation_duration": float(duration),
        "resized_height": int(h_bar),
        "resized_width": int(w_bar),
        "resize_branch": branch,
        "resized_pixels_per_frame": int(h_bar * w_bar),
        "aspect_ratio_native": round(probe["native_width"] / probe["native_height"], 6),
        "aspect_ratio_resized": round(w_bar / h_bar, 6),
        "video_grid_thw": [expect_T, grid_h, grid_w],
        "chunk_grid_thw": grids,
        "num_chunks": len(spans),
        "chunk_spans": spans,
        "sampled_frames": int(num_frames),
        "frame_index_first": int(indices[0]),
        "frame_index_last": int(indices[-1]),
        "spatial_tokens_per_step": (grid_h // SPATIAL_MERGE_SIZE) * (grid_w // SPATIAL_MERGE_SIZE),
        "feature_shape": list(array.shape),
        "feature_dtype": str(array.dtype),
        "expected_T": expect_T,
        "pixels_per_frame": int(pixels_per_frame),
        "min_total_pixels": int(min_total_pixels),
        "seconds_per_token": float(seconds_per_token),
        "temporal_patch_size": TEMPORAL_PATCH_SIZE,
        "patch_size": PATCH_SIZE,
        "spatial_merge_size": SPATIAL_MERGE_SIZE,
        "align": ALIGN,
        "resize_mode": RESIZE_MODE,
        "cache_tag": CACHE_TAG,
        "batched_vision_attention": _PATCHED,
        "decode_seconds": round(t_decode, 4),
        "forward_seconds": round(t_forward, 4),
        "total_seconds": round(time.perf_counter() - t0, 4),
    }
    return array, diagnostics


# ----------------------------------------------------------------------------
# atomic write + provenance-aware validation
# ----------------------------------------------------------------------------
PROV_KEYS = (
    "pixels_per_frame", "seconds_per_token", "min_total_pixels", "resize_mode", "cache_tag",
    "resized_height", "resized_width", "resized_pixels_per_frame", "resize_branch",
    "video_grid_thw", "sampled_frames", "num_chunks",
    "native_height", "native_width", "decoded_frame_height", "decoded_frame_width",
    "source_kind", "temporal_patch_size", "patch_size", "spatial_merge_size", "align",
    "expected_T", "batched_vision_attention",
)


def save_npz_atomic(path: str | Path, array: np.ndarray, diagnostics: dict[str, Any]) -> None:
    """Publish `<key>.npz` atomically: temp -> re-verify the bytes on disk -> os.replace.

    The temp name carries the pid so two concurrent shard processes can never collide on
    one key.  That means a failure would leave a pid-specific orphan behind (a fixed temp
    name would be consumed by the next successful retry), so every failure path -- including
    KeyboardInterrupt landing inside savez_compressed -- unlinks the temp file.  Without
    that, one CPFS hiccup in a 26k-video run leaves a `<key>.npz.partial-<pid>.npz` that
    nothing can clear, and the audit's "no leftover partials" gate stays FAIL forever even
    once the real key has been written correctly by a retry.
    """
    path = str(path)
    prov = {k: diagnostics[k] for k in PROV_KEYS if k in diagnostics}
    tmp = f"{path}.partial-{os.getpid()}.npz"
    try:
        np.savez_compressed(
            tmp,
            features=array,
            provenance=np.frombuffer(
                json.dumps(prov, ensure_ascii=False, sort_keys=True).encode("utf-8"), dtype=np.uint8
            ),
        )
        # verify the bytes on disk before publishing the key
        with np.load(tmp) as handle:
            got = handle["features"]
            if got.shape != array.shape or got.dtype != np.float32 or not np.isfinite(got).all():
                raise RuntimeError(f"temp NPZ failed verification: {tmp}")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def read_provenance(path: str | Path) -> dict[str, Any] | None:
    try:
        with np.load(str(path)) as handle:
            if "provenance" not in handle.files:
                return None
            return json.loads(bytes(handle["provenance"].tobytes()).decode("utf-8"))
    except Exception:
        return None


def valid_cached_npz(
    path: str | Path,
    expect_T: int,
    *,
    pixels_per_frame: int = PIXELS_PER_FRAME,
    seconds_per_token: float = SECONDS_PER_TOKEN,
    require_provenance: bool = True,
) -> tuple[bool, str]:
    """A cached file may be skipped ONLY if shape+finite+adaptive512eq provenance all hold."""
    if not os.path.exists(path):
        return False, "absent"
    try:
        with np.load(str(path)) as handle:
            if "features" not in handle.files:
                return False, "no_features_key"
            array = handle["features"]
            if array.ndim != 2 or array.shape[1] != HIDDEN:
                return False, f"bad_shape:{array.shape}"
            if array.shape[0] != expect_T:
                return False, f"bad_T:{array.shape[0]}!={expect_T}"
            if array.dtype != np.float32:
                return False, f"bad_dtype:{array.dtype}"
            if not np.isfinite(array).all():
                return False, "not_finite"
            prov = None
            if "provenance" in handle.files:
                prov = json.loads(bytes(handle["provenance"].tobytes()).decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"unreadable:{type(exc).__name__}"
    if require_provenance:
        if prov is None:
            return False, "no_provenance"
        if prov.get("cache_tag") != CACHE_TAG:
            return False, f"bad_cache_tag:{prov.get('cache_tag')}"
        if int(prov.get("pixels_per_frame", -1)) != int(pixels_per_frame):
            return False, f"bad_ppf:{prov.get('pixels_per_frame')}"
        if abs(float(prov.get("seconds_per_token", -1)) - seconds_per_token) > 1e-9:
            return False, f"bad_spt:{prov.get('seconds_per_token')}"
        if prov.get("resize_mode") != RESIZE_MODE:
            return False, f"bad_resize_mode:{prov.get('resize_mode')}"
        # the official cache must come from the stock transformers sdpa path
        if prov.get("batched_vision_attention") is True:
            return False, "batched_vision_attention_was_enabled"
        rh, rw = prov.get("resized_height"), prov.get("resized_width")
        if not rh or not rw or rh % ALIGN or rw % ALIGN or rh * rw > pixels_per_frame:
            return False, f"bad_resized_hw:{rh}x{rw}"
    return True, "ok"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def env_fingerprint() -> dict[str, Any]:
    import transformers

    info = {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_total_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
        )
    with contextlib.suppress(Exception):
        import decord

        info["decord"] = decord.__version__
    with contextlib.suppress(Exception):
        import PIL

        info["pillow"] = PIL.__version__
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="module self-description / constants dump")
    ap.add_argument("--dump-contract", action="store_true")
    args = ap.parse_args()
    if args.dump_contract:
        print(json.dumps({
            "pixels_per_frame": PIXELS_PER_FRAME,
            "seconds_per_token": SECONDS_PER_TOKEN,
            "min_total_pixels": MIN_TOTAL_PIXELS,
            "temporal_patch_size": TEMPORAL_PATCH_SIZE,
            "patch_size": PATCH_SIZE,
            "spatial_merge_size": SPATIAL_MERGE_SIZE,
            "align": ALIGN,
            "hidden": HIDDEN,
            "resize_mode": RESIZE_MODE,
            "cache_tag": CACHE_TAG,
            "env": env_fingerprint(),
        }, indent=2))
