"""Frame-version/version1 discrete-frame scorer.

The formal evaluator for this experiment.  It consumes the frame prediction
files written by :func:`vtg.evaluation.save_frame_predictions` (all 32 slots'
integer closed frame spans + presence scores + the valid length T + the GT
discrete labels) and computes every metric on the DISCRETE frame grid -- the
same grid training labels use.  It never touches seconds, so it is not the old
continuous-tIoU scorer; predictions and GT are quantized identically.

Protocol / conventions (all fixed, no test-set tuning):
  * committed set  = presence >= 0.5  ->  frame-NMS 0.5  ->  top-10 (score desc).
  * ranked set     = frame-NMS 0.5    ->  top-10 (no presence gate); used for AP/R@K.
  * top-1 retrieval= highest-score slot span (no gate); used for R1@tau / mIoU.
  * closed-span length is end - start + 1; single-frame spans are first-class
    and are never dropped by any length filter.
  * every overlap (NMS, matching, AP, R1, span-IoU) is DISCRETE frame IoU.

Reporting split (spec):
  * "positive_complete": complete-annotation queries with >=1 GT segment ->
    frame-set Precision/Recall/F1/IoU (macro & micro), one-to-one span metrics,
    top-1 retrieval, and ranked AP / R@K.
  * "empty_gt": complete-annotation queries with 0 GT -> correct-reject / false-
    positive stats ONLY (reported separately, never mixed into the main P/R/F1).
  * "positive_only": incomplete annotation -> retrieval/coverage ONLY; the
    complete-set metrics are marked not-applicable (unlabeled frames are never
    assumed negative).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from vlm_grounding.data.gam.frame_grid import (
    PROTOCOL_VERSION,
    frame_iou_matrix_np,
    frame_nms,
)

DEFAULT_TIOU = (0.3, 0.5, 0.7)
DEFAULT_PRESENCE_THRESHOLD = 0.5
DEFAULT_NMS_THRESHOLD = 0.5
DEFAULT_MAX_CANDIDATES = 10


# ---------------------------------------------------------------------------
# Candidate committing
# ---------------------------------------------------------------------------
def slot_arrays(slots: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``spans [N,2] int`` and ``scores [N] float`` from a slot list."""

    if not slots:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float64)
    spans = np.array([[int(s["start_idx"]), int(s["end_idx"])] for s in slots], dtype=np.int64)
    scores = np.array([float(s["score"]) for s in slots], dtype=np.float64)
    return spans, scores


def commit_candidates(
    spans: np.ndarray,
    scores: np.ndarray,
    presence_threshold: float,
    nms_threshold: float,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    """presence gate -> frame-NMS -> top-K.  Returns committed spans & scores."""

    keep = np.flatnonzero(scores >= presence_threshold)
    if keep.size == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float64)
    spans_k = spans[keep]
    scores_k = scores[keep]
    order = frame_nms(spans_k, scores_k, nms_threshold, max_keep=max_candidates)
    return spans_k[order], scores_k[order]


def rank_candidates(
    spans: np.ndarray,
    scores: np.ndarray,
    nms_threshold: float,
    max_candidates: int,
) -> tuple[np.ndarray, np.ndarray]:
    """frame-NMS -> top-K with NO presence gate (for ranked AP / R@K)."""

    if len(spans) == 0:
        return spans, scores
    order = frame_nms(spans, scores, nms_threshold, max_keep=max_candidates)
    return spans[order], scores[order]


# ---------------------------------------------------------------------------
# Frame-set (union) metrics
# ---------------------------------------------------------------------------
def _frame_mask(spans: np.ndarray, T: int) -> np.ndarray:
    """Boolean length-T mask of the union of closed integer spans."""

    mask = np.zeros(int(T), dtype=bool)
    for s, e in np.asarray(spans, dtype=np.int64).reshape(-1, 2):
        s = max(0, int(s))
        e = min(int(T) - 1, int(e))
        if e >= s:
            mask[s : e + 1] = True
    return mask


def _prf_from_counts(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if (tp + fp) else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def frame_set_counts(pred_spans: np.ndarray, gt_spans: np.ndarray, T: int) -> tuple[int, int, int, int]:
    """Return (tp, fp, fn, union) in frame units for the union frame sets."""

    pred_mask = _frame_mask(pred_spans, T)
    gt_mask = _frame_mask(gt_spans, T)
    tp = int(np.sum(pred_mask & gt_mask))
    fp = int(np.sum(pred_mask & ~gt_mask))
    fn = int(np.sum(~pred_mask & gt_mask))
    union = int(np.sum(pred_mask | gt_mask))
    return tp, fp, fn, union


# ---------------------------------------------------------------------------
# One-to-one span matching (frame IoU)
# ---------------------------------------------------------------------------
def span_match_counts(pred_spans: np.ndarray, gt_spans: np.ndarray, tiou: float) -> tuple[int, int, int]:
    """Hungarian one-to-one match on frame IoU; count TP at ``tiou``."""

    if len(pred_spans) == 0:
        return 0, 0, len(gt_spans)
    if len(gt_spans) == 0:
        return 0, len(pred_spans), 0
    iou = frame_iou_matrix_np(pred_spans, gt_spans)
    valid = (iou >= tiou).astype(np.float64)
    row, col = linear_sum_assignment(-(1000.0 * valid + iou))
    tp = int(np.sum(iou[row, col] >= tiou))
    return tp, len(pred_spans) - tp, len(gt_spans) - tp


def span_matched_miou(pred_spans: np.ndarray, gt_spans: np.ndarray) -> float:
    """Mean frame IoU of the optimal one-to-one assignment (0 if either empty)."""

    if len(pred_spans) == 0 or len(gt_spans) == 0:
        return 0.0
    iou = frame_iou_matrix_np(pred_spans, gt_spans)
    row, col = linear_sum_assignment(-iou)
    return float(np.mean(iou[row, col]))


def average_precision(
    ranked_lists: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    tiou: float,
) -> float:
    """Frame-IoU AP over queries. Each item = (spans, scores, gt_spans)."""

    detections: list[tuple[float, int]] = []
    total_gt = sum(len(gt) for _, _, gt in ranked_lists)
    for spans, scores, gt in ranked_lists:
        used = np.zeros(len(gt), dtype=bool)
        order = np.argsort(-scores, kind="stable")
        for j in order:
            if len(gt) == 0:
                detections.append((float(scores[j]), 0))
                continue
            iou = frame_iou_matrix_np(spans[[j]], gt)[0]
            iou[used] = -1.0
            best = int(np.argmax(iou))
            hit = int(iou[best] >= tiou)
            if hit:
                used[best] = True
            detections.append((float(scores[j]), hit))
    if total_gt == 0 or not detections:
        return 0.0
    detections.sort(key=lambda x: x[0], reverse=True)
    labels = np.asarray([d[1] for d in detections], dtype=np.float64)
    tp = np.cumsum(labels)
    fp = np.cumsum(1.0 - labels)
    recall = tp / total_gt
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    changes = np.flatnonzero(recall[1:] != recall[:-1])
    return float(np.sum((recall[changes + 1] - recall[changes]) * precision[changes + 1]))


def _top1_frame_iou(spans: np.ndarray, scores: np.ndarray, gt_spans: np.ndarray) -> float:
    """Frame IoU of the highest-score span vs its best-matching GT span."""

    if len(spans) == 0 or len(gt_spans) == 0:
        return 0.0
    top = int(np.argmax(scores))
    return float(np.max(frame_iou_matrix_np(spans[[top]], gt_spans)[0]))


# ---------------------------------------------------------------------------
# Main entry
# ---------------------------------------------------------------------------
def score_frame_records(
    records: list[dict],
    tiou_thresholds: Iterable[float] = DEFAULT_TIOU,
    presence_threshold: float = DEFAULT_PRESENCE_THRESHOLD,
    nms_threshold: float = DEFAULT_NMS_THRESHOLD,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> dict[str, Any]:
    tiou_thresholds = [float(t) for t in tiou_thresholds]
    if 0.5 not in tiou_thresholds:
        tiou_thresholds = sorted(set(tiou_thresholds) | {0.5})

    scope_dist: dict[str, int] = {}
    num_gt_dist = {"empty": 0, "single": 0, "multi": 0}

    # Accumulators keyed by report bucket.
    pos_macro = {"precision": [], "recall": [], "f1": [], "iou": []}
    pos_micro = {"tp": 0, "fp": 0, "fn": 0, "inter": 0, "union": 0}
    span_macro = {f"{t:.2f}": {"tp": 0, "fp": 0, "fn": 0} for t in tiou_thresholds}
    span_miou_vals: list[float] = []
    top1_ious: list[float] = []
    ranked_for_ap: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    recall_at_k = {f"{t:.2f}": [] for t in tiou_thresholds}  # top-1-hit recall (frame IoU)
    n_positive_complete = 0

    empty_n = 0
    empty_correct_reject = 0
    empty_fp_frames: list[int] = []

    only_n = 0
    only_top1_ious: list[float] = []
    only_recall = {f"{t:.2f}": [] for t in tiou_thresholds}

    protocol_seen: set[str] = set()

    for rec in records:
        scope = rec.get("annotation_scope", "complete_set")
        scope_dist[scope] = scope_dist.get(scope, 0) + 1
        protocol_seen.add(rec.get("protocol_version", "?"))
        T = int(rec["valid_length"])
        slots = rec.get("slots", [])
        spans, scores = slot_arrays(slots)
        gt_spans = np.asarray(rec.get("gt_frame_spans", []), dtype=np.int64).reshape(-1, 2)
        num_gt = int(rec.get("num_gt", len(gt_spans)))
        if num_gt == 0:
            num_gt_dist["empty"] += 1
        elif num_gt == 1:
            num_gt_dist["single"] += 1
        else:
            num_gt_dist["multi"] += 1

        committed_spans, committed_scores = commit_candidates(
            spans, scores, presence_threshold, nms_threshold, max_candidates
        )

        # --- Empty-GT queries: correct-reject / false-positive only. ---
        if num_gt == 0:
            if scope != "positive_only":
                empty_n += 1
                if len(committed_spans) == 0:
                    empty_correct_reject += 1
                else:
                    empty_fp_frames.append(int(np.sum(_frame_mask(committed_spans, T))))
            continue

        top1 = _top1_frame_iou(spans, scores, gt_spans)

        if scope == "positive_only":
            # Incomplete annotation: retrieval/coverage only.
            only_n += 1
            only_top1_ious.append(top1)
            for t in tiou_thresholds:
                only_recall[f"{t:.2f}"].append(1.0 if top1 >= t else 0.0)
            continue

        # --- Complete-annotation, >=1 GT: full metrics. ---
        n_positive_complete += 1
        tp, fp, fn, union = frame_set_counts(committed_spans, gt_spans, T)
        inter = tp
        p, r, f1 = _prf_from_counts(tp, fp, fn)
        iou = inter / union if union > 0 else (1.0 if fn == 0 and fp == 0 else 0.0)
        pos_macro["precision"].append(p)
        pos_macro["recall"].append(r)
        pos_macro["f1"].append(f1)
        pos_macro["iou"].append(iou)
        pos_micro["tp"] += tp
        pos_micro["fp"] += fp
        pos_micro["fn"] += fn
        pos_micro["inter"] += inter
        pos_micro["union"] += union

        for t in tiou_thresholds:
            stp, sfp, sfn = span_match_counts(committed_spans, gt_spans, t)
            cell = span_macro[f"{t:.2f}"]
            cell["tp"] += stp
            cell["fp"] += sfp
            cell["fn"] += sfn
        span_miou_vals.append(span_matched_miou(committed_spans, gt_spans))

        top1_ious.append(top1)
        for t in tiou_thresholds:
            recall_at_k[f"{t:.2f}"].append(1.0 if top1 >= t else 0.0)

        ranked_spans, ranked_scores = rank_candidates(spans, scores, nms_threshold, max_candidates)
        ranked_for_ap.append((ranked_spans, ranked_scores, gt_spans))

    # --- Assemble report. ---
    def _macro(vals: list[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    positive_complete: dict[str, Any] = {"n": n_positive_complete}
    if n_positive_complete:
        micro_p, micro_r, micro_f1 = _prf_from_counts(
            pos_micro["tp"], pos_micro["fp"], pos_micro["fn"]
        )
        positive_complete["frame_union"] = {
            "macro_precision": _macro(pos_macro["precision"]),
            "macro_recall": _macro(pos_macro["recall"]),
            "macro_f1": _macro(pos_macro["f1"]),
            "macro_iou": _macro(pos_macro["iou"]),
            "micro_precision": micro_p,
            "micro_recall": micro_r,
            "micro_f1": micro_f1,
            "micro_iou": (pos_micro["inter"] / pos_micro["union"]) if pos_micro["union"] else 0.0,
            "tp_frames": pos_micro["tp"],
            "fp_frames": pos_micro["fp"],
            "fn_frames": pos_micro["fn"],
        }
        span_block: dict[str, Any] = {}
        for t in tiou_thresholds:
            cell = span_macro[f"{t:.2f}"]
            sp, sr, sf1 = _prf_from_counts(cell["tp"], cell["fp"], cell["fn"])
            span_block[f"{t:.2f}"] = {
                "precision": sp, "recall": sr, "f1": sf1,
                "tp": cell["tp"], "fp": cell["fp"], "fn": cell["fn"],
            }
        span_block["mIoU_matched"] = _macro(span_miou_vals)
        positive_complete["span_frame_iou"] = span_block
        positive_complete["retrieval_top1_frame_iou"] = {
            "mIoU": _macro(top1_ious),
            **{f"R1@{t:.2f}": _macro(recall_at_k[f"{t:.2f}"]) for t in tiou_thresholds},
        }
        positive_complete["ranked_frame_iou"] = {
            "mAP_avg": float(np.mean([average_precision(ranked_for_ap, t) for t in tiou_thresholds])),
            **{f"AP@{t:.2f}": average_precision(ranked_for_ap, t) for t in tiou_thresholds},
        }

    empty_gt = {"n": empty_n}
    if empty_n:
        empty_gt["correct_reject_rate"] = empty_correct_reject / empty_n
        empty_gt["false_positive_rate"] = (empty_n - empty_correct_reject) / empty_n
        empty_gt["mean_predicted_frames_when_fp"] = (
            float(np.mean(empty_fp_frames)) if empty_fp_frames else 0.0
        )

    positive_only = {"n": only_n}
    if only_n:
        positive_only["note"] = (
            "incomplete annotation: complete-set frame P/R/F1/IoU not applicable "
            "(unlabeled frames are not assumed negative); retrieval/coverage only"
        )
        positive_only["retrieval_top1_frame_iou"] = {
            "mIoU": _macro(only_top1_ious),
            **{f"R1@{t:.2f}": _macro(only_recall[f"{t:.2f}"]) for t in tiou_thresholds},
        }

    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_versions_in_file": sorted(protocol_seen),
        "n_queries": len(records),
        "presence_threshold": presence_threshold,
        "nms_threshold": nms_threshold,
        "max_candidates": max_candidates,
        "tiou_thresholds": tiou_thresholds,
        "scope_distribution": scope_dist,
        "num_gt_distribution": num_gt_dist,
        "positive_complete": positive_complete,
        "empty_gt": empty_gt,
        "positive_only": positive_only,
    }


def load_frame_records(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def score_frame_file(
    predictions_path: str | Path,
    output_path: str | Path | None = None,
    dataset: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    records = load_frame_records(predictions_path)
    report = score_frame_records(records, **kwargs)
    if dataset is not None:
        report = {"dataset": dataset, **report}
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return report
