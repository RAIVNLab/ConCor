# Portable NumPy decoder for the 62 archived postprocessors.
# Inputs are already on the canonical frame-v1 grid.
import numpy as np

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

def frame_nms(spans: np.ndarray, scores: np.ndarray, iou_threshold: float, max_keep: int | None=None) -> list[int]:
    """Greedy NMS on closed integer frame spans using discrete frame IoU.

    Single-frame spans (start == end) are first-class and never dropped by a
    length filter -- the only removal criterion is IoU vs an already-kept span.
    Returns the kept indices (score-descending order, stable).
    """
    spans = np.asarray(spans, dtype=np.int64).reshape(-1, 2)
    scores = np.asarray(scores, dtype=np.float64)
    if len(spans) == 0:
        return []
    order = np.argsort(-scores, kind='stable').tolist()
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

# Original phase: legacy
"""GT-blind reranking and competition on original integer-frame slot endpoints."""

def legacy_prepare(slots, T):
    spans = np.array([[s['start_idx'], s['end_idx']] for s in slots], dtype=np.int64)
    scores = np.array([s['score'] for s in slots], dtype=np.float64)
    assert len(spans) > 0 and T > 0 and np.isfinite(scores).all()
    assert np.all(scores[:-1] >= scores[1:])
    assert np.all((0 <= spans[:, 0]) & (spans[:, 0] <= spans[:, 1]) & (spans[:, 1] < T))
    length = spans[:, 1] - spans[:, 0] + 1
    inter = np.maximum(0, np.minimum(spans[:, None, 1], spans[None, :, 1]) - np.maximum(spans[:, None, 0], spans[None, :, 0]) + 1)
    iou = inter / (length[:, None] + length[None, :] - inter)
    iomin = inter / np.minimum(length[:, None], length[None, :])
    selected = np.flatnonzero(scores >= 0.2)
    ranked = np.array(frame_nms(spans, scores, 0.5, max_keep=10), dtype=np.int64)
    committed = selected[frame_nms(spans[selected], scores[selected], 0.5, max_keep=10)] if len(selected) else selected
    return dict(spans=spans, scores=scores, iou=iou, iomin=iomin, ranked=ranked, committed=committed, selected=selected, cache={})

def legacy_vote_scores(p, m):
    if m['alpha'] == 0:
        return p['scores']
    key = (m['tau'], m['supporters'], m['alpha'])
    if key in p['cache']:
        return p['cache'][key]
    support = p['iou'] ** 2 * p['scores'][None, :]
    support[(p['iou'] <= m['tau']) | (p['scores'][None, :] < 0.2)] = 0.0
    np.fill_diagonal(support, 0.0)
    best = np.sort(support, axis=1)[:, -m['supporters']:][:, ::-1]
    bonus = np.minimum(0.3, m['alpha'] * (best * np.array([1.0, 0.5])[:m['supporters']]).sum(1))
    result = p['scores'] + bonus
    p['cache'][key] = result
    return result

def ordered(ids, score):
    return np.asarray(ids, dtype=np.int64)[np.argsort(-score[ids], kind='stable')]

def suppress(p, ids, score, mode):
    remaining = ordered(ids, score).tolist()
    kept = []
    tau = 0.3 if mode == 'nms30' else 0.5
    while remaining and len(kept) < 10:
        i = remaining.pop(0)
        kept.append(i)
        remaining = [j for j in remaining if not (p['iou'][i, j] > tau or (mode == 'iomin80' and p['iomin'][i, j] > 0.8))]
    return np.array(kept, dtype=np.int64)

def legacy_decode(p, m):
    mode = m['mode']
    score = legacy_vote_scores(p, m)
    if mode == 'baseline':
        top = 0
        committed = p['committed']
        ranked = p['ranked']
    elif mode == 'rerank_fixed':
        ranked = ordered(p['ranked'], score)
        top = int(ranked[0])
        committed = p['committed']
    else:
        ranked = suppress(p, np.arange(len(score)), score, mode)
        committed = suppress(p, p['selected'], score, mode)
        top = int(ranked[0])
    return dict(top1_idx=top, committed_idx=committed, ranked_idx=ranked, top1=p['spans'][top].tolist(), committed=p['spans'][committed].tolist(), candidates=p['spans'][ranked].tolist(), ranking_scores=score)

# Original phase: p1
"""Alternative agreement scores. Decoder accepts predictions only, never GT."""

def p1_prepare(slots, T):
    p = legacy_prepare(slots, T)
    p['length'] = p['spans'][:, 1] - p['spans'][:, 0] + 1
    p['intersection'] = np.maximum(0, np.minimum(p['spans'][:, None, 1], p['spans'][None, :, 1]) - np.maximum(p['spans'][:, None, 0], p['spans'][None, :, 0]) + 1)
    return p

def p1_scores(p, m):
    s = p['scores']
    kind = m['kind']
    if kind == 'baseline':
        return s
    floor = m.get('floor', 0.05)
    eligible = s >= floor
    if kind in ('expected_iou', 'frame_soft_iou'):
        w = np.where(eligible, np.maximum(s, 0) ** m['power'], 0)
        if w.sum() == 0:
            return s.copy()
        w = w / w.sum()
        if kind == 'expected_iou':
            return p['iou'] @ w
        intersection = p['intersection'] @ w
        return intersection / (p['length'] + float(p['length'] @ w) - intersection)
    close = (p['iou'] > m['tau']) & eligible[None, :]
    other = close.copy()
    np.fill_diagonal(other, False)
    if kind == 'strongest':
        support = np.where(other, p['iou'] ** 2 * s[None, :], 0).max(axis=1)
        return s + np.minimum(0.3, m['alpha'] * support)
    if kind == 'count_bonus':
        return s + np.minimum(0.3, m['alpha'] * other.sum(axis=1))
    if kind == 'majority':
        return close.sum(axis=1) + s
    if kind == 'soft_count':
        support = other * p['iou'] ** 2 @ np.minimum(1.0, s / m['reliability_scale'])
        return s + m['cap'] * -np.expm1(-support)
    if kind == 'kernel_sqrt':
        return close * p['iou'] ** 2 @ np.sqrt(np.maximum(s, 0))
    if kind == 'logsumexp':
        include = close.copy()
        np.fill_diagonal(include, True)
        t = m['temperature']
        return t * np.log(include @ np.exp(s / t))
    raise ValueError(kind)

def p1_decode(p, m):
    if m['kind'] == 'baseline':
        return legacy_decode(p, m)
    score = p1_scores(p, m)
    assert np.isfinite(score).all()
    ranked = suppress(p, np.arange(len(score)), score, 'nms50')
    committed = suppress(p, p['selected'], score, 'nms50')
    top = int(ranked[0])
    return dict(top1_idx=top, committed_idx=committed, ranked_idx=ranked, top1=p['spans'][top].tolist(), committed=p['spans'][committed].tolist(), candidates=p['spans'][ranked].tolist(), ranking_scores=score)

# Original phase: p2
"""Confidence/consensus hybrids with fixed geometry, original gate and NMS."""

def p2_scores(p, m):
    if m['kind'] not in ('hybrid', 'geometric'):
        return p1_scores(p, m)
    evidence = p1_scores(p, dict(kind='expected_iou', floor=0.05, power=0.5))
    base = p['scores'] if m['base'] == 'original' else p1_scores(p, dict(kind='strongest', floor=0.2, alpha=0.75, tau=0.7))
    if m['kind'] == 'geometric':
        return np.sqrt(np.maximum(base, 0) * np.maximum(evidence, 0))
    addition = m['alpha'] * evidence
    if 'margin' in m:
        addition = np.where(base >= base.max() - m['margin'], addition, 0.0)
    return base + addition

def p2_decode(p, m):
    if m['kind'] not in ('hybrid', 'geometric'):
        return p1_decode(p, m)
    score = p2_scores(p, m)
    assert np.isfinite(score).all()
    ranked = suppress(p, np.arange(len(score)), score, 'nms50')
    committed = suppress(p, p['selected'], score, 'nms50')
    top = int(ranked[0])
    return dict(top1_idx=top, committed_idx=committed, ranked_idx=ranked, top1=p['spans'][top].tolist(), committed=p['spans'][committed].tolist(), candidates=p['spans'][ranked].tolist(), ranking_scores=score)

# Original phase: p3
"""Prediction-only structured consensus; geometry and original presence gate preserved."""
P3_NEW = {'topk', 'loo', 'density', 'dedup', 'rerank_only', 'gap', 'pagerank'}
PUBLISHED = dict(kind='strongest', mode='nms50', floor=0.2, alpha=0.75, tau=0.7)
PREVIOUS = dict(kind='hybrid', mode='nms50', base='original', alpha=1.0)

def p3_scores(p, m):
    if m['kind'] not in P3_NEW:
        return p2_scores(p, m)
    s = p['scores']
    kind = m['kind']
    eligible = s >= 0.05
    w = np.where(eligible, np.sqrt(np.maximum(s, 0)), 0.0)
    if kind in ('rerank_only', 'gap'):
        if kind == 'gap':
            published = p2_scores(p, PUBLISHED)
            order = np.argsort(-published, kind='stable')
            if len(order) > 1 and published[order[0]] - published[order[1]] > m['margin']:
                return published
        return p2_scores(p, PREVIOUS)
    if kind == 'topk':
        ids = np.flatnonzero(eligible)[:m['k']]
        keep = np.zeros(len(s), dtype=bool)
        keep[ids] = True
        w = np.where(keep, w, 0.0)
    elif kind == 'loo':
        denominator = w.sum() - w
        numerator = p['iou'] @ w - w
        return s + np.divide(numerator, denominator, out=np.zeros_like(s), where=denominator > 1e-12)
    elif kind == 'density':
        degree = ((p['iou'] > m['tau']) & eligible[None, :]).sum(axis=1)
        w = w / np.maximum(degree, 1) ** m['beta']
    elif kind == 'dedup':
        ids = np.flatnonzero(eligible)
        keep = ids[frame_nms(p['spans'][ids], s[ids], m['tau'], max_keep=len(ids))] if len(ids) else ids
        unique = np.zeros(len(s), dtype=bool)
        unique[keep] = True
        w = np.where(unique, w, 0.0)
    elif kind == 'pagerank':
        if w.sum() == 0:
            return s.copy()
        prior = w / w.sum()
        A = p['iou'] ** 2 * (p['iou'] > m['tau']) * eligible[:, None] * eligible[None, :]
        np.fill_diagonal(A, 0.0)
        total = A.sum(axis=1)
        for i in np.flatnonzero(total == 0):
            A[i, i] = 1.0
        transition = A / A.sum(axis=1)[:, None]
        current = prior.copy()
        d = m['damping']
        for _ in range(80):
            nxt = (1 - d) * prior + d * (transition.T @ current)
            if np.max(np.abs(nxt - current)) < 1e-12:
                current = nxt
                break
            current = nxt
        bonus = np.where(eligible, m['alpha'] * np.log((current + 1e-15) / (prior + 1e-15)), 0.0)
        return s + np.clip(bonus, -0.3, 0.3)
    evidence = p['iou'] @ (w / w.sum()) if w.sum() > 0 else np.zeros_like(s)
    return s + evidence

def p3_decode(p, m):
    if m['kind'] not in P3_NEW:
        return p2_decode(p, m)
    score = p3_scores(p, m)
    assert np.isfinite(score).all()
    ranked = suppress(p, np.arange(len(score)), score, 'nms50')
    if m.get('preserve_published_P'):
        committed = p2_decode(p, PUBLISHED)['committed_idx']
    else:
        committed = suppress(p, p['selected'], score, 'nms50')
    top = int(ranked[0])
    return dict(top1_idx=top, committed_idx=committed, ranked_idx=ranked, top1=p['spans'][top].tolist(), committed=p['spans'][committed].tolist(), candidates=p['spans'][ranked].tolist(), ranking_scores=score)

# Original phase: p4
"""GT-blind cross-slot scores and explicit subset objectives."""
P4_NEW = {'shrinkage', 'power_loo', 'boundary', 'rank_fusion', 'facility', 'diversity'}

def p4_scores(p, m):
    if m['kind'] == 'legacy':
        return legacy_vote_scores(p, m)
    if m['kind'] not in P4_NEW:
        return p3_scores(p, m)
    s = p['scores']
    kind = m['kind']
    eligible = s >= 0.05
    w = np.where(eligible, np.sqrt(np.maximum(s, 0)), 0.0)
    if kind in ('facility', 'diversity'):
        return p3_scores(p, PUBLISHED)
    if kind == 'shrinkage':
        close = (p['iou'] > m['tau']) & eligible[None, :]
        np.fill_diagonal(close, False)
        weight = close * w[None, :]
        return s + m['cap'] * (weight * p['iou'] ** 2).sum(axis=1) / (m['kappa'] + weight.sum(axis=1))
    if kind == 'power_loo':
        w = np.where(eligible, np.maximum(s, 0) ** m['power'], 0.0)
        den = w.sum() - w
        return s + np.divide(p['iou'] @ w - w, den, out=np.zeros_like(s), where=den > 1e-12)
    if kind == 'boundary':
        delta = p['spans'][:, None, :] - p['spans'][None, :, :]
        sigma = np.maximum(1.0, m['scale'] * np.sqrt(p['length'][:, None] * p['length'][None, :]))
        kernel = np.exp(-0.25 * (delta.astype(float) ** 2).sum(axis=2) / sigma ** 2)
        np.fill_diagonal(kernel, 0.0)
        den = w.sum() - w
        agreement = np.divide(kernel @ w, den, out=np.zeros_like(s), where=den > 1e-12)
        return s + m['alpha'] * agreement
    if kind == 'rank_fusion':
        variants = [s, p3_scores(p, PUBLISHED), p3_scores(p, PREVIOUS), p3_scores(p, dict(kind='loo', mode='nms50'))]
        total = np.zeros_like(s)
        for scores in variants:
            order = np.argsort(-scores, kind='stable')
            ranks = np.empty(len(s), dtype=float)
            ranks[order] = np.arange(1, len(s) + 1)
            total += 1 / (m['rank_constant'] + ranks)
        return total
    raise ValueError(kind)

def p4_choose_set(p, m, score):
    remaining = list(map(int, p['selected']))
    kept = []
    if not remaining:
        return np.array([], dtype=np.int64)
    if m['kind'] == 'facility':
        w = np.where(p['scores'] >= 0.05, np.sqrt(np.maximum(p['scores'], 0)), 0.0)
        w /= w.sum()
        kernel = p['iou'] ** 2
        kernel = kernel.copy()
        np.fill_diagonal(kernel, m['self_discount'])
        covered = np.zeros(len(score))
        while remaining and len(kept) < 10:
            gains = ((np.maximum(kernel[remaining], covered) - covered) * w).sum(axis=1) + m['prior_bonus'] * p['scores'][remaining]
            pos = int(np.argmax(gains))
            if gains[pos] <= m['cost'] + 1e-12:
                break
            i = remaining[pos]
            kept.append(i)
            covered = np.maximum(covered, kernel[i])
            remaining = [j for j in remaining if j != i and p['iou'][i, j] <= 0.5]
    else:
        while remaining and len(kept) < 10:
            redundancy = np.max(p['iomin'][np.ix_(remaining, kept)], axis=1) if kept else np.zeros(len(remaining))
            value = score[remaining] - m['penalty'] * redundancy
            pos = int(np.argmax(value))
            if value[pos] < m['min_utility']:
                break
            i = remaining[pos]
            kept.append(i)
            remaining = [j for j in remaining if j != i and p['iou'][i, j] <= 0.5]
    return np.array(kept, dtype=np.int64)

def p4_decode(p, m):
    kind = m['kind']
    if kind == 'legacy':
        return legacy_decode(p, m)
    if kind not in P4_NEW:
        return p3_decode(p, m)
    score = p4_scores(p, m)
    assert np.isfinite(score).all()
    if kind in ('facility', 'diversity'):
        reference = p3_decode(p, PUBLISHED)
        ranked = reference['ranked_idx']
        committed = p4_choose_set(p, m, score)
        top = reference['top1_idx']
    else:
        ranked = suppress(p, np.arange(len(score)), score, 'nms50')
        committed = suppress(p, p['selected'], score, 'nms50')
        top = int(ranked[0])
    return dict(top1_idx=top, committed_idx=committed, ranked_idx=ranked, top1=p['spans'][top].tolist(), committed=p['spans'][committed].tolist(), candidates=p['spans'][ranked].tolist(), ranking_scores=score)

CONFIGS = {
    'nms_score02': {'id': 'nms_score02', 'mode': 'baseline', 'alpha': 0.0, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'raw_nms30': {'id': 'raw_nms30', 'mode': 'nms30', 'alpha': 0.0, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'raw_iomin80': {'id': 'raw_iomin80', 'mode': 'iomin80', 'alpha': 0.0, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou50_rerank_fixed': {'id': 'vote2_iou50_rerank_fixed', 'mode': 'rerank_fixed', 'alpha': 0.75, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou50_nms50': {'id': 'vote2_iou50_nms50', 'mode': 'nms50', 'alpha': 0.75, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou50_nms30': {'id': 'vote2_iou50_nms30', 'mode': 'nms30', 'alpha': 0.75, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou50_iomin80': {'id': 'vote2_iou50_iomin80', 'mode': 'iomin80', 'alpha': 0.75, 'tau': 0.5, 'supporters': 1, 'kind': 'legacy'},
    'vote3_iou50_rerank_fixed': {'id': 'vote3_iou50_rerank_fixed', 'mode': 'rerank_fixed', 'alpha': 0.75, 'tau': 0.5, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou50_nms50': {'id': 'vote3_iou50_nms50', 'mode': 'nms50', 'alpha': 0.75, 'tau': 0.5, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou50_nms30': {'id': 'vote3_iou50_nms30', 'mode': 'nms30', 'alpha': 0.75, 'tau': 0.5, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou50_iomin80': {'id': 'vote3_iou50_iomin80', 'mode': 'iomin80', 'alpha': 0.75, 'tau': 0.5, 'supporters': 2, 'kind': 'legacy'},
    'vote2_iou70_rerank_fixed': {'id': 'vote2_iou70_rerank_fixed', 'mode': 'rerank_fixed', 'alpha': 0.75, 'tau': 0.7, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou70_nms50': {'id': 'vote2_iou70_nms50', 'mode': 'nms50', 'alpha': 0.75, 'tau': 0.7, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou70_nms30': {'id': 'vote2_iou70_nms30', 'mode': 'nms30', 'alpha': 0.75, 'tau': 0.7, 'supporters': 1, 'kind': 'legacy'},
    'vote2_iou70_iomin80': {'id': 'vote2_iou70_iomin80', 'mode': 'iomin80', 'alpha': 0.75, 'tau': 0.7, 'supporters': 1, 'kind': 'legacy'},
    'vote3_iou70_rerank_fixed': {'id': 'vote3_iou70_rerank_fixed', 'mode': 'rerank_fixed', 'alpha': 0.75, 'tau': 0.7, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou70_nms50': {'id': 'vote3_iou70_nms50', 'mode': 'nms50', 'alpha': 0.75, 'tau': 0.7, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou70_nms30': {'id': 'vote3_iou70_nms30', 'mode': 'nms30', 'alpha': 0.75, 'tau': 0.7, 'supporters': 2, 'kind': 'legacy'},
    'vote3_iou70_iomin80': {'id': 'vote3_iou70_iomin80', 'mode': 'iomin80', 'alpha': 0.75, 'tau': 0.7, 'supporters': 2, 'kind': 'legacy'},
    'weak05_alpha075': {'id': 'weak05_alpha075', 'kind': 'strongest', 'mode': 'nms50', 'floor': 0.05, 'alpha': 0.75, 'tau': 0.7},
    'weak05_alpha150': {'id': 'weak05_alpha150', 'kind': 'strongest', 'mode': 'nms50', 'floor': 0.05, 'alpha': 1.5, 'tau': 0.7},
    'count05_iou70_bonus15': {'id': 'count05_iou70_bonus15', 'kind': 'count_bonus', 'mode': 'nms50', 'floor': 0.05, 'alpha': 0.15, 'tau': 0.7},
    'count10_iou70_bonus15': {'id': 'count10_iou70_bonus15', 'kind': 'count_bonus', 'mode': 'nms50', 'floor': 0.1, 'alpha': 0.15, 'tau': 0.7},
    'count05_iou85_bonus15': {'id': 'count05_iou85_bonus15', 'kind': 'count_bonus', 'mode': 'nms50', 'floor': 0.05, 'alpha': 0.15, 'tau': 0.85},
    'majority05_iou70': {'id': 'majority05_iou70', 'kind': 'majority', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.7},
    'softcount05_iou70': {'id': 'softcount05_iou70', 'kind': 'soft_count', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.7, 'cap': 0.3, 'reliability_scale': 0.2},
    'softcount05_iou85': {'id': 'softcount05_iou85', 'kind': 'soft_count', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.85, 'cap': 0.3, 'reliability_scale': 0.2},
    'cluster_sqrt05_iou70': {'id': 'cluster_sqrt05_iou70', 'kind': 'kernel_sqrt', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.7},
    'cluster_sqrt05_iou85': {'id': 'cluster_sqrt05_iou85', 'kind': 'kernel_sqrt', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.85},
    'logsumexp05_iou70_T05': {'id': 'logsumexp05_iou70_T05', 'kind': 'logsumexp', 'mode': 'nms50', 'floor': 0.05, 'tau': 0.7, 'temperature': 0.5},
    'expected_iou05_sqrt': {'id': 'expected_iou05_sqrt', 'kind': 'expected_iou', 'mode': 'nms50', 'floor': 0.05, 'power': 0.5},
    'frame_soft_iou05_sqrt': {'id': 'frame_soft_iou05_sqrt', 'kind': 'frame_soft_iou', 'mode': 'nms50', 'floor': 0.05, 'power': 0.5},
    'published_expected_l025': {'id': 'published_expected_l025', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'published', 'alpha': 0.25},
    'published_expected_l05': {'id': 'published_expected_l05', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'published', 'alpha': 0.5},
    'published_expected_l10': {'id': 'published_expected_l10', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'published', 'alpha': 1.0},
    'published_expected_l20': {'id': 'published_expected_l20', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'published', 'alpha': 2.0},
    'published_expected_gate20_l10': {'id': 'published_expected_gate20_l10', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'published', 'alpha': 1.0, 'margin': 0.2},
    'published_expected_geometric': {'id': 'published_expected_geometric', 'kind': 'geometric', 'mode': 'nms50', 'base': 'published'},
    'original_expected_l10': {'id': 'original_expected_l10', 'kind': 'hybrid', 'mode': 'nms50', 'base': 'original', 'alpha': 1.0},
    'top4_expected': {'id': 'top4_expected', 'kind': 'topk', 'mode': 'nms50', 'k': 4},
    'top8_expected': {'id': 'top8_expected', 'kind': 'topk', 'mode': 'nms50', 'k': 8},
    'leave_one_out_expected': {'id': 'leave_one_out_expected', 'kind': 'loo', 'mode': 'nms50'},
    'density_half_expected': {'id': 'density_half_expected', 'kind': 'density', 'mode': 'nms50', 'tau': 0.85, 'beta': 0.5},
    'density_full_expected': {'id': 'density_full_expected', 'kind': 'density', 'mode': 'nms50', 'tau': 0.85, 'beta': 1.0},
    'dedup90_expected': {'id': 'dedup90_expected', 'kind': 'dedup', 'mode': 'nms50', 'tau': 0.9},
    'rerank_only_expected': {'id': 'rerank_only_expected', 'kind': 'rerank_only', 'mode': 'nms50', 'preserve_published_P': True},
    'gap05_rerank_only': {'id': 'gap05_rerank_only', 'kind': 'gap', 'mode': 'nms50', 'margin': 0.05, 'preserve_published_P': True},
    'gap10_rerank_only': {'id': 'gap10_rerank_only', 'kind': 'gap', 'mode': 'nms50', 'margin': 0.1, 'preserve_published_P': True},
    'pagerank035': {'id': 'pagerank035', 'kind': 'pagerank', 'mode': 'nms50', 'damping': 0.35, 'tau': 0.3, 'alpha': 0.15},
    'pagerank065': {'id': 'pagerank065', 'kind': 'pagerank', 'mode': 'nms50', 'damping': 0.65, 'tau': 0.3, 'alpha': 0.15},
    'local_shrink70': {'id': 'local_shrink70', 'kind': 'shrinkage', 'mode': 'nms50', 'tau': 0.7, 'cap': 0.3, 'kappa': 0.5},
    'local_shrink50': {'id': 'local_shrink50', 'kind': 'shrinkage', 'mode': 'nms50', 'tau': 0.5, 'cap': 0.3, 'kappa': 0.5},
    'linear_weight_loo': {'id': 'linear_weight_loo', 'kind': 'power_loo', 'mode': 'nms50', 'power': 1.0},
    'squared_weight_loo': {'id': 'squared_weight_loo', 'kind': 'power_loo', 'mode': 'nms50', 'power': 2.0},
    'boundary_consensus05': {'id': 'boundary_consensus05', 'kind': 'boundary', 'mode': 'nms50', 'scale': 0.15, 'alpha': 0.5},
    'boundary_consensus10': {'id': 'boundary_consensus10', 'kind': 'boundary', 'mode': 'nms50', 'scale': 0.15, 'alpha': 1.0},
    'rank_fusion4': {'id': 'rank_fusion4', 'kind': 'rank_fusion', 'mode': 'nms50', 'rank_constant': 4.0},
    'facility_cost02': {'id': 'facility_cost02', 'kind': 'facility', 'mode': 'set_only', 'cost': 0.02, 'self_discount': 0.25, 'prior_bonus': 0.0},
    'facility_cost05': {'id': 'facility_cost05', 'kind': 'facility', 'mode': 'set_only', 'cost': 0.05, 'self_discount': 0.25, 'prior_bonus': 0.0},
    'facility_prior_cost05': {'id': 'facility_prior_cost05', 'kind': 'facility', 'mode': 'set_only', 'cost': 0.05, 'self_discount': 0.25, 'prior_bonus': 0.05},
    'diversity_penalty15': {'id': 'diversity_penalty15', 'kind': 'diversity', 'mode': 'set_only', 'penalty': 0.15, 'min_utility': 0.2},
    'diversity_penalty30': {'id': 'diversity_penalty30', 'kind': 'diversity', 'mode': 'set_only', 'penalty': 0.3, 'min_utility': 0.2},
}

def decode_slots(slots, T, method="vote2_iou70_nms50"):
    """Return JSON-ready top1, committed=P, candidates=C and input-list indices.

    Keep all slots, sorted stably by descending original score before calling.
    No GT, dataset name, checkpoint or filesystem path is used.
    """
    if method not in CONFIGS:
        raise ValueError(f"Unknown method: {method}")
    if not isinstance(T, (int, np.integer)) or T < 1 or not slots:
        raise ValueError("T must be positive and slots must be nonempty")
    for slot in slots:
        a, b, score = slot["start_idx"], slot["end_idx"], slot["score"]
        if (not isinstance(a, (int, np.integer))
                or not isinstance(b, (int, np.integer))
                or not 0 <= a <= b < T):
            raise ValueError("Expected integer closed intervals 0 <= start <= end < T")
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("score must be a finite original probability in [0, 1]")
    if any(slots[i]["score"] < slots[i+1]["score"] for i in range(len(slots)-1)):
        raise ValueError("Sort all raw slots stably by descending original score first")
    decoded = p4_decode(p1_prepare(slots, T), CONFIGS[method])
    return {k: v.tolist() if isinstance(v, np.ndarray)
            else int(v) if isinstance(v, np.integer) else v
            for k, v in decoded.items()}
