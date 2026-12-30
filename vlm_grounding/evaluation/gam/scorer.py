"""GAM single- and multi-moment metrics on the shared closed integer frame grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from vlm_grounding.data.gam.frame_grid import frame_iou, frame_iou_matrix_np, union_frame_set

NEW_TIOU = (0.3, 0.5, 0.7)
OLD_SINGLE_TIOU = (0.3, 0.5, 0.7)
OLD_MULTI_TIOU = (0.1, 0.3, 0.5)
TF1_TIOU = 0.5


def _frame_pair_iou(a, b) -> float:
    return frame_iou(int(a[0]), int(a[1]), int(b[0]), int(b[1]))


def _frame_set_iou(pred_spans, gt_spans) -> float:
    """Union frame-set IoU.  Merges BOTH pred and GT (documented adaptation:
    the reference vidi_vue_tr merges only predictions and assumes GT is
    non-overlapping; integer set union merges GT support too so overlapping GT
    is handled -- validated to match the reference on non-overlapping cases)."""
    G = union_frame_set([[int(s), int(e)] for s, e in gt_spans])
    P = union_frame_set([[int(s), int(e)] for s, e in pred_spans])
    if not G:
        return 1.0 if not P else 0.0
    if not P:
        return 0.0
    inter = len(P & G)
    uni = len(P | G)
    return inter / uni if uni else 0.0


def single_iou(top1: Optional[Sequence[float]], gt: Sequence[float]) -> float:
    """tIoU of the single top-ranked prediction vs the single GT (0 if none)."""
    if top1 is None:
        return 0.0
    return _frame_pair_iou(top1, gt)


def multi_set_iou(pred_spans: Sequence[Sequence[float]], gt_spans: Sequence[Sequence[float]]) -> float:
    return _frame_set_iou(pred_spans, gt_spans)


def tf1_at(pred_spans, gt_spans, tiou: float = TF1_TIOU) -> float:
    """tF1@tau: Hungarian max TOTAL tIoU, then count matched pairs >= tau.

    f = 2T / (|P| + |G|).  Positive query only; empty pred (or empty GT) -> 0.
    """
    P = len(pred_spans)
    G = len(gt_spans)
    if P == 0 or G == 0:
        return 0.0
    iou = frame_iou_matrix_np(np.asarray(pred_spans), np.asarray(gt_spans))
    row, col = linear_sum_assignment(-iou)  # maximize total tIoU
    T = int(np.sum(iou[row, col] >= tiou))
    return 2.0 * T / (P + G)


def map_r_at(cand_spans, gt_spans, tiou: float) -> tuple[float, float, int]:
    """Greedy ranked scan for mAP_m and R_m at one tau (old-metric.md §7-8, §5.1).

    Candidates are already in ranked (confidence-desc / emission) order.  For
    each candidate, match the UNMATCHED GT with the highest IoU >= tau (tie ->
    lowest GT index); a candidate matching no available GT is a valid FP.  When
    an occurrence is first found with F valid FPs seen so far:
        a_j = 1 / (F + 1)   (mAP_m contribution)
        h_j = 1[F == 0]     (R_m contribution)
    A correctly-matched candidate is NOT a FP for any occurrence.  Returns
    ``(sum_a, sum_h, K)`` for this query; aggregate over queries as
    ``sum(sum_a)/sum(K)`` and ``sum(sum_h)/sum(K)`` (occurrence-weighted).
    """
    G = len(gt_spans)
    if G == 0:
        return 0.0, 0.0, 0
    if len(cand_spans) == 0:
        return 0.0, 0.0, G  # every occurrence unfound; K still counts
    iou = frame_iou_matrix_np(np.asarray(cand_spans), np.asarray(gt_spans))  # [C, G], ranked order
    matched = [False] * G
    a = [0.0] * G
    h = [0.0] * G
    valid_fp = 0
    for ci in range(iou.shape[0]):
        best_g = -1
        best_iou = -1.0
        row = iou[ci]
        for gi in range(G):
            if matched[gi]:
                continue
            if row[gi] >= tiou and row[gi] > best_iou:
                best_iou = row[gi]
                best_g = gi
        if best_g >= 0:
            matched[best_g] = True
            a[best_g] = 1.0 / (valid_fp + 1)
            h[best_g] = 1.0 if valid_fp == 0 else 0.0
        else:
            valid_fp += 1
    return float(sum(a)), float(sum(h)), G


# ===========================================================================
# Query record and dataset aggregation
# ===========================================================================
@dataclass
class ScoredQuery:
    query_id: str
    task: str  # "single" | "multi"
    scope: str  # "positive" | "empty_gt"
    gt_spans: list  # closed frame spans [[s,e],...]
    top1: Optional[list]  # single top-1 frame span, or None
    committed: list  # P: committed frame spans (order irrelevant for set/tF1)
    candidates: list  # C: ranked frame spans (order = rank)
    parse_status: str = "ok"  # "ok" | "empty" | "parse_invalid"
    n_pred_raw: int = 0  # legal intervals the model emitted (pre P/C derivation)


def _mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def score_single(queries: list[ScoredQuery]) -> dict:
    """new+old single metrics over POSITIVE queries (identical formulas; both
    reported).  Denominator = all positive queries (missing/invalid pred = 0),
    which DIVERGES from timelens.py's exclude-missing behaviour (disclosed)."""
    pos = [q for q in queries if q.scope == "positive"]
    ious = [single_iou(q.top1, q.gt_spans[0]) for q in pos]
    miou = _mean(ious)
    out = {"miou": miou}
    for t in NEW_TIOU:
        out[f"r1_{t}"] = _mean([1.0 if u >= t else 0.0 for u in ious])
    return {"new": dict(out), "old": dict(out), "n_positive": len(pos)}


def score_multi(queries: list[ScoredQuery]) -> dict:
    """new multi (set-union mIoU + R1@tau) and old multi (Set-mIoU, tF1@0.5,
    mAP_m@{.1,.3,.5}, R_m@{.1,.3,.5}) over POSITIVE queries.  Empty-GT queries
    are excluded here and reported separately by ``empty_gt_stats``."""
    pos = [q for q in queries if q.scope == "positive"]
    set_ious = [multi_set_iou(q.committed, q.gt_spans) for q in pos]
    new = {"miou": _mean(set_ious)}
    for t in NEW_TIOU:
        new[f"r1_{t}"] = _mean([1.0 if u >= t else 0.0 for u in set_ious])

    tf1s = [tf1_at(q.committed, q.gt_spans, TF1_TIOU) for q in pos]
    old = {"set_miou": _mean(set_ious), "tf1_0.5": _mean(tf1s)}
    for t in OLD_MULTI_TIOU:
        sum_a = sum_h = 0.0
        K = 0
        for q in pos:
            qa, qh, qk = map_r_at(q.candidates, q.gt_spans, t)
            sum_a += qa
            sum_h += qh
            K += qk
        old[f"map_m_{t}"] = (sum_a / K) if K else 0.0
        old[f"r_m_{t}"] = (sum_h / K) if K else 0.0
    return {"new": new, "old": old, "n_positive": len(pos)}


def empty_gt_stats(queries: list[ScoredQuery]) -> dict:
    """Empty-GT (null-query) reporting: empty-return / correct-reject and false-
    positive rate.  Correct-reject is credited to an empty committed set from a
    parse SUCCESS -- a parse failure or an unrun/crashed query is NOT a correct
    reject (COMMON_PROTOCOL §4: "a parse failure must not count as a correct rejection").  A committed set with
    >=1 frame span is a false positive.  This covers both score-based Our
    (parse_status='ok', empty committed = genuine abstention) and generative
    baselines (parse_status='empty' legal empty list, or 'ok' that legalized to
    empty).  Denominator keeps ALL empty-GT queries."""
    empt = [q for q in queries if q.scope == "empty_gt"]
    n = len(empt)
    if n == 0:
        return {"n_empty_gt": 0, "empty_return_rate": None, "false_positive_rate": None, "n_parse_invalid": 0}
    not_credit = {"parse_invalid", "system_failure"}
    correct_reject = sum(1 for q in empt if len(q.committed) == 0 and q.parse_status not in not_credit)
    false_positive = sum(1 for q in empt if len(q.committed) > 0)
    parse_invalid = sum(1 for q in empt if q.parse_status == "parse_invalid")
    return {
        "n_empty_gt": n,
        "empty_return_rate": correct_reject / n,
        "false_positive_rate": false_positive / n,
        "n_parse_invalid": parse_invalid,
    }
