"""Shared discrete-frame protocol for Frame-version/version1.

This module is the SINGLE SOURCE OF TRUTH for the discrete frame grid used by
the whole experiment: training-label construction, prediction decoding, the
presence pooling interval, the presence quality target, anchor<->GT matching,
NMS and every eval metric all import from here.  Training and evaluation must
use the exact same mapping, so nothing outside this module is allowed to invent
its own seconds<->frame conversion.

Frame definition (established time correspondence of the adaptive512eq cache)
---------------------------------------------------------------------------
Each cached video is a length-``T`` sequence of temporal feature positions that
UNIFORMLY cover the whole video ``[0, D]`` seconds (``adaptive512eq``: the
sampler adapts its stride so the T tokens span the full duration; T is capped at
512, so long videos simply get coarser frames).  ``T`` is the per-sample valid
feature length (``video_mask.sum()``), NOT the config ``num_frames`` and NOT a
fixed FPS.  Frame ``t`` (0-indexed, ``0 <= t < T``) is the half-open time cell::

    frame t  <->  normalized time [t / T, (t + 1) / T)
             <->  seconds        [t * D / T, (t + 1) * D / T)

so each frame spans ``D / T`` seconds.  GT intervals are stored in seconds and
normalized by ``D`` before mapping, exactly as the dataset does
(``targets = intervals_sec / duration``).  This is the same normalized-over-
duration convention the original v32/v36 training/decoding already used
(``pos_t = (t + 0.5) / T``), so nothing about the cache's time meaning changes.

GT time interval -> discrete frame span
---------------------------------------
For a half-open GT interval ``[s, e)`` in normalized time and valid length ``T``::

    start_idx = floor(s * T)
    end_idx   = ceil(e * T) - 1

This is exactly the "positive-length intersection between the GT interval and a
frame's time cell selects that frame" rule for a uniform grid.  Indices are
clamped to ``[0, T-1]``, a tiny epsilon absorbs float boundary error, and a
valid short event always maps to at least one frame (``end_idx >= start_idx``).
The selected frame set of a span is the CLOSED integer range
``[start_idx, end_idx]`` (length ``end_idx - start_idx + 1``); a single-frame
span ``start_idx == end_idx`` is legal.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch

# Bump this string if the frame protocol ever changes; it is written into every
# prediction file so a scorer can refuse to score mismatched protocols.
PROTOCOL_VERSION = "frame-v1"
# Float guard for grid-boundary GT (e.g. s*T landing exactly on an integer).
_EPS = 1e-6


# ---------------------------------------------------------------------------
# GT normalized interval -> discrete closed frame span
# ---------------------------------------------------------------------------
def frame_span_from_norm(start_norm: float, end_norm: float, num_frames: int) -> tuple[int, int]:
    """Map one normalized ``[start, end)`` interval to a closed frame span.

    Returns ``(start_idx, end_idx)`` with ``0 <= start_idx <= end_idx <= T-1``.
    A valid short/degenerate event still yields at least one frame.
    """

    T = int(num_frames)
    if T < 1:
        raise ValueError(f"num_frames must be >= 1, got {T}")
    s = float(start_norm)
    e = float(end_norm)
    # Order-guard: a malformed e < s interval still yields a 1-frame span.
    if e < s:
        s, e = e, s
    start_idx = int(np.floor(s * T + _EPS))
    end_idx = int(np.ceil(e * T - _EPS)) - 1
    start_idx = max(0, min(start_idx, T - 1))
    end_idx = max(0, min(end_idx, T - 1))
    if end_idx < start_idx:
        end_idx = start_idx
    return start_idx, end_idx


def frame_spans_from_norm_np(intervals_norm: np.ndarray, num_frames: int) -> np.ndarray:
    """Vectorized ``[M, 2]`` normalized intervals -> ``[M, 2]`` int frame spans."""

    intervals_norm = np.asarray(intervals_norm, dtype=np.float64).reshape(-1, 2)
    T = int(num_frames)
    if T < 1:
        raise ValueError(f"num_frames must be >= 1, got {T}")
    s = np.minimum(intervals_norm[:, 0], intervals_norm[:, 1])
    e = np.maximum(intervals_norm[:, 0], intervals_norm[:, 1])
    start_idx = np.floor(s * T + _EPS).astype(np.int64)
    end_idx = np.ceil(e * T - _EPS).astype(np.int64) - 1
    start_idx = np.clip(start_idx, 0, T - 1)
    end_idx = np.clip(end_idx, 0, T - 1)
    end_idx = np.maximum(end_idx, start_idx)
    return np.stack((start_idx, end_idx), axis=-1)


def frame_spans_from_norm_torch(
    starts: torch.Tensor, ends: torch.Tensor, num_frames: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized torch mapping for one sample (shared valid length ``T``).

    ``starts``/``ends`` are 1-D normalized coordinates; returns two long tensors.
    """

    T = int(num_frames)
    if T < 1:
        raise ValueError(f"num_frames must be >= 1, got {T}")
    lo = torch.minimum(starts, ends)
    hi = torch.maximum(starts, ends)
    start_idx = torch.floor(lo * T + _EPS).long()
    end_idx = torch.ceil(hi * T - _EPS).long() - 1
    start_idx = start_idx.clamp(0, T - 1)
    end_idx = end_idx.clamp(0, T - 1)
    end_idx = torch.maximum(end_idx, start_idx)
    return start_idx, end_idx


# ---------------------------------------------------------------------------
# Constrained boundary decode: argmax over i<=j of start_logit[i] + end_logit[j]
# ---------------------------------------------------------------------------
def constrained_frame_decode(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    valid_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Constrained boundary argmax for variable-length sequences.

    For every (batch, slot) choose the frame pair ``(i, j)`` with ``0 <= i <= j``
    that maximizes ``log P_start(i) + log P_end(j)``.  Because softmax
    normalization is a per-slot constant, this is identical to maximizing the raw
    ``start_logits[i] + end_logits[j]`` subject to ``i <= j`` (the constraint is
    the only coupling), which is what we compute -- no ``T x T`` matrix is ever
    materialized.

    Tie-break rule (documented and deterministic across CPU/GPU): among all
    optimal pairs pick the SMALLEST ``i``; among ends achieving the best value at
    that ``i`` pick the SMALLEST ``j``.

    Args:
        start_logits, end_logits: ``[B, K, T]`` boundary logits.
        valid_mask: ``[B, T]`` bool/int; padded frames are excluded. ``None`` ->
            all frames valid.
    Returns:
        ``(start_idx, end_idx)`` long tensors, each ``[B, K]``, on the input
        device, with ``0 <= start_idx <= end_idx <= T_valid - 1`` per sample.
    """

    if start_logits.ndim != 3 or end_logits.shape != start_logits.shape:
        raise ValueError(
            "start/end logits must both be [B, K, T], got "
            f"{tuple(start_logits.shape)} and {tuple(end_logits.shape)}"
        )
    B, K, T = start_logits.shape
    device = start_logits.device
    neg_inf = torch.finfo(torch.float32).min
    start = start_logits.float()
    end = end_logits.float()
    if valid_mask is not None:
        valid = valid_mask.bool()
        if valid.shape != (B, T):
            raise ValueError(f"valid_mask must be [B, T], got {tuple(valid.shape)}")
        invalid = ~valid[:, None, :]
        start = start.masked_fill(invalid, neg_inf)
        end = end.masked_fill(invalid, neg_inf)

    positions = torch.arange(T, device=device)

    # suffix_max_end[b, k, i] = max_{j >= i} end[b, k, j], via reverse cummax.
    suffix_max_end = end.flip(-1).cummax(dim=-1).values.flip(-1)
    score = start + suffix_max_end  # [B, K, T]; -inf where start-frame invalid.

    # Smallest-i argmax over the coupled score.
    best_score = score.max(dim=-1, keepdim=True).values
    is_best = score >= best_score  # >= is exact here; best came from this tensor.
    start_idx = torch.where(
        is_best, positions[None, None, :].expand_as(score), torch.full_like(score, T)
    ).min(dim=-1).values.long().clamp_(0, T - 1)  # [B, K]

    # Smallest-j argmax of end over j >= start_idx.
    end_allowed = end.masked_fill(positions[None, None, :] < start_idx[..., None], neg_inf)
    best_end = end_allowed.max(dim=-1, keepdim=True).values
    is_best_end = end_allowed >= best_end
    end_idx = torch.where(
        is_best_end, positions[None, None, :].expand_as(end_allowed), torch.full_like(end_allowed, T)
    ).min(dim=-1).values.long().clamp_(0, T - 1)  # [B, K]

    end_idx = torch.maximum(end_idx, start_idx)
    return start_idx, end_idx


# ---------------------------------------------------------------------------
# Discrete frame IoU on closed integer spans  [start, end], length end-start+1
# ---------------------------------------------------------------------------
def frame_iou(s1: int, e1: int, s2: int, e2: int) -> float:
    """IoU of two closed integer frame spans ``[s1,e1]`` and ``[s2,e2]``."""

    inter = min(int(e1), int(e2)) - max(int(s1), int(s2)) + 1
    if inter < 0:
        inter = 0
    len1 = int(e1) - int(s1) + 1
    len2 = int(e2) - int(s2) + 1
    union = len1 + len2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def frame_iou_matrix_np(spans_a: np.ndarray, spans_b: np.ndarray) -> np.ndarray:
    """``[Na,Nb]`` IoU matrix of two arrays of closed integer spans ``[N,2]``."""

    spans_a = np.asarray(spans_a, dtype=np.int64).reshape(-1, 2)
    spans_b = np.asarray(spans_b, dtype=np.int64).reshape(-1, 2)
    if spans_a.size == 0 or spans_b.size == 0:
        return np.zeros((len(spans_a), len(spans_b)), dtype=np.float64)
    a_s = spans_a[:, None, 0]
    a_e = spans_a[:, None, 1]
    b_s = spans_b[None, :, 0]
    b_e = spans_b[None, :, 1]
    inter = np.maximum(0, np.minimum(a_e, b_e) - np.maximum(a_s, b_s) + 1)
    len_a = (a_e - a_s + 1)
    len_b = (b_e - b_s + 1)
    union = len_a + len_b - inter
    return inter / np.maximum(union, 1)


def frame_iou_matrix_torch(spans_a: torch.Tensor, spans_b: torch.Tensor) -> torch.Tensor:
    """``[Na,Nb]`` IoU matrix of closed integer spans (torch, long/float in)."""

    a = spans_a.reshape(-1, 2).float()
    b = spans_b.reshape(-1, 2).float()
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))
    a_s = a[:, None, 0]
    a_e = a[:, None, 1]
    b_s = b[None, :, 0]
    b_e = b[None, :, 1]
    inter = (torch.minimum(a_e, b_e) - torch.maximum(a_s, b_s) + 1).clamp_min(0.0)
    len_a = a_e - a_s + 1
    len_b = b_e - b_s + 1
    union = len_a + len_b - inter
    return inter / union.clamp_min(1.0)


def union_frame_set(spans: Sequence[Sequence[int]]) -> set[int]:
    """Union of many closed integer spans into one frame set."""

    frames: set[int] = set()
    for span in spans:
        frames.update(range(int(span[0]), int(span[1]) + 1))
    return frames


def frame_nms(spans: np.ndarray, scores: np.ndarray, iou_threshold: float, max_keep: int | None = None) -> list[int]:
    """Greedy NMS on closed integer frame spans using discrete frame IoU.

    Single-frame spans (start == end) are first-class and never dropped by a
    length filter -- the only removal criterion is IoU vs an already-kept span.
    Returns the kept indices (score-descending order, stable).
    """

    spans = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float64)
    if len(spans) == 0:
        return []
    order = np.argsort(-scores, kind="stable").tolist()
    kept: list[int] = []
    for idx in order:
        drop = False
        for k in kept:
            if frame_iou(spans[idx, 0], spans[idx, 1], spans[k, 0], spans[k, 1]) > iou_threshold:
                drop = True
                break
        if not drop:
            kept.append(idx)
            if max_keep is not None and len(kept) >= max_keep:
                break
    return kept
