#!/usr/bin/env python3
"""Score a finished evaluation run with the two decoders of the paper.

    python -m vlm_grounding.evaluation.gam.score_paper --run <output_root>/<name>

* ``linear_weight_loo``  the decoder of the main tables
* ``nms_score02``        presence >= 0.2 + temporal NMS (the decoder of python -m vlm_grounding.evaluation.gam.score)

Single-moment sets (ActivityNet, QVHighlights, LongVALE, COIN, ProcObject single) score the top-1
interval against the one ground-truth interval; the other sets score the union of the committed
intervals against the union of the ground-truth intervals.  mIoU and R1@0.3/0.5/0.7 are computed on
the time grid of the model (one step per 0.5 s).  Soccer-GMR's 492 queries without a ground-truth
moment are counted separately (``correct_empty_predictions``) and are not part of its score.

Before scoring, every prediction is checked against the annotation file and the sample index of the
run (same queries, same time grid, same ground-truth spans). If vlm_grounding.evaluation.gam.score has run,
the nms_score02 numbers are also cross-checked against that separately implemented scorer.

Writes <run>/results/paper_protocol_metrics.{json,csv}.  ``macro`` is the unweighted mean over the
settings that were evaluated (ten for a full run).
"""
import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from vlm_grounding.data.gam.manifest import sha
from vlm_grounding.evaluation.gam.slot_postprocess import CONFIGS as DECODERS
from vlm_grounding.evaluation.gam.slot_postprocess import decode_slots, frame_iou

METHODS = ('linear_weight_loo', 'nms_score02')
SINGLE = {'activitynet', 'qvhighlights', 'longvale', 'coin', 'procobject_single'}
COUNTS = {'activitynet': 4489, 'qvhighlights': 1541, 'longvale': 13867, 'coin': 9442,
          'procobject_single': 403, 'procobject_multi': 408, 'omtg_bench': 320, 'soccer': 1036,
          'st_evidence_gen': 164, 'eg_vqa': 2489}
POSITIVE = dict(COUNTS, soccer=544)
ORDER = list(COUNTS)
KEYS = ['miou', 'r1_0.3', 'r1_0.5', 'r1_0.7']


def load(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def union_iou(spans, gt, t):
    p = np.zeros(t, dtype=bool)
    g = np.zeros(t, dtype=bool)
    for a, b in spans:
        p[a:b + 1] = True
    for a, b in gt:
        g[a:b + 1] = True
    return np.count_nonzero(p & g) / max(1, np.count_nonzero(p | g))


def score_task(task):
    name, records = task
    values = {method: [] for method in METHODS}
    empty = {method: 0 for method in METHODS}
    for row in records:
        t = row['valid_length']
        gt = row['gt_frame_spans']
        slots = sorted(row['slots'], key=lambda x: -x['score'])
        assert row['protocol_version'] == 'frame-v1' and len(slots) == 32 and t > 0
        assert row['num_gt'] == len(gt)
        assert all(0 <= a <= b < t for a, b in gt)
        assert all(
            0 <= s["start_idx"] <= s["end_idx"] < t and math.isfinite(s["score"]) and 0 <= s["score"] <= 1
            for s in slots
        )
        if name in SINGLE:
            assert len(gt) == 1
        if name == 'eg_vqa':
            assert len(gt) >= 2
        for method in METHODS:
            decoded = decode_slots(slots, t, method)
            if not gt:
                empty[method] += not decoded['committed']
            else:
                values[method].append(frame_iou(*decoded['top1'], *gt[0]) if name in SINGLE
                                      else union_iou(decoded['committed'], gt, t))
    rows = []
    for method, vals in values.items():
        a = np.asarray(vals, dtype=float)
        rows.append(dict(dataset=name, method=method, queries=len(records), positive=len(a),
                         empty_gt=len(records) - len(a), correct_empty_predictions=empty[method],
                         miou=float(100 * a.mean()) if len(a) else 0.,
                         **{f'r1_{t}': float(100 * (a >= t).mean()) if len(a) else 0. for t in [.3, .5, .7]}))
    return rows


def checked_rows(name, spec, file):
    """Predictions of one evaluation set, verified against its annotations and time grid."""
    rows = load(file)
    expected = {str(x['sample_id']): x for x in load(spec['annotations'])}
    assert len(rows) == len(expected) and {str(r['sample_id']) for r in rows} == expected.keys(), \
        f'{name}: predictions do not cover the annotation file'
    with np.load(spec['mapping'] + '.npz') as mapping:
        lengths = {s.decode(): int(t) for s, t in zip(mapping['sample_id'], mapping['T'])}
    for row in rows:
        sid = str(row['sample_id'])
        ann = expected[sid]
        t = lengths[sid]
        assert row['valid_length'] == t and row['query'] == ann.get('query', ann.get('question')) \
            and str(row['video_id']) == str(ann['video_id']), (name, sid)
        normalized = (np.asarray(ann['intervals_sec'], dtype=np.float32).reshape(-1, 2)
                      / np.float32(ann['video_duration'])).clip(0, 1)
        gt = []
        for lo, hi in normalized:
            s = max(0, min(t - 1, math.floor(float(min(lo, hi)) * t + 1e-6)))
            e = max(s, min(t - 1, math.ceil(float(max(lo, hi)) * t - 1e-6) - 1))
            gt.append([s, e])
        assert row['gt_frame_spans'] == gt, (name, sid)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='run folder written by GAM evaluation or training')
    p.add_argument('--results', help='results folder inside the run (default: <run>/results)')
    p.add_argument('--workers', type=int, default=32)
    a = p.parse_args()
    run = Path(a.run)
    result_dir = Path(a.results) if a.results else run / 'results'
    manifest = json.loads((run / 'config/evaluation_manifest.json').read_text())
    tasks, coverage = [], {}
    for name, spec in manifest.items():
        file = result_dir / name / 'frame_predictions.jsonl'
        if not file.is_file():
            continue
        rows = checked_rows(name, spec, file)
        groups = {name: rows} if name != 'procobject' else {
            'procobject_single': [r for r in rows if r['num_gt'] == 1],
            'procobject_multi': [r for r in rows if r['num_gt'] >= 2]}
        for group, items in groups.items():
            assert len(items) == COUNTS[group], (group, len(items))
            # CPU decoding in parallel pieces; query weights are unchanged.
            for offset in range(0, len(items), 256):
                tasks.append((group, items[offset:offset + 256]))
        coverage[name] = {'queries': len(rows), 'sha256': sha(file), 'annotation_sha256': sha(spec['annotations'])}
    assert tasks, f'No predictions under {result_dir}'
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pieces = list(pool.map(score_task, tasks))
    merged = {}
    for part in pieces:
        for row in part:
            dest = merged.setdefault(
                (row["dataset"], row["method"]),
                {
                    **row,
                    "queries": 0,
                    "positive": 0,
                    "empty_gt": 0,
                    "correct_empty_predictions": 0,
                    **{k: 0.0 for k in KEYS},
                },
            )
            for metric in KEYS:
                if row['positive']:
                    dest[metric] += row[metric] * row['positive']
            for count in ['queries', 'positive', 'empty_gt', 'correct_empty_predictions']:
                dest[count] += row[count]
    rows = sorted(merged.values(), key=lambda r: (METHODS.index(r['method']), ORDER.index(r['dataset'])))
    cross_checked = 0
    for row in rows:
        assert row['queries'] == COUNTS[row['dataset']] and row['positive'] == POSITIVE[row['dataset']], row
        for key in KEYS:
            row[key] /= row['positive']
        scored = result_dir / 'scored' / row['dataset'] / 'metrics.json'
        if row['method'] == 'nms_score02' and scored.is_file():
            old = json.loads(scored.read_text())['metrics']['new']
            for key in KEYS:
                assert math.isclose(row[key], 100 * old[key], abs_tol=1e-9), (row['dataset'], key)
            cross_checked += 1
    macro = []
    for method in METHODS:
        group = [r for r in rows if r['method'] == method]
        macro.append(
            dict(
                dataset=f"macro{len(group)}",
                method=method,
                **{key: sum(r[key] for r in group) / len(group) for key in KEYS},
            )
        )
    report = {'verified': True, 'rows': rows, 'macro': macro, 'coverage': coverage,
              'cross_checked_with_score_py': cross_checked, 'protocols': {m: DECODERS.get(m, m) for m in METHODS},
              'decoder_sha256': sha(Path(__file__).with_name('slot_postprocess.py'))}
    (result_dir / 'paper_protocol_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    with (result_dir / 'paper_protocol_metrics.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows + [{**{k: '' for k in rows[0]}, **m} for m in macro])
    print(f'\n{"dataset":20s} {"queries":>7s}  ' + '  '.join(f'{m + " mIoU":>22s} {"R1@0.5":>6s}' for m in METHODS))
    by = {(r['dataset'], r['method']): r for r in rows + macro}
    for dataset in [d for d in ORDER if (d, METHODS[0]) in by] + [macro[0]['dataset']]:
        count = by[(dataset, METHODS[0])].get('positive', '')
        print(f'{dataset:20s} {count!s:>7s}  ' + '  '.join(
            f'{by[(dataset, m)]["miou"]:22.2f} {by[(dataset, m)]["r1_0.5"]:6.2f}' for m in METHODS))


if __name__ == '__main__':
    main()
