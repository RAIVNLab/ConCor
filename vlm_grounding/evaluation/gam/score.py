#!/usr/bin/env python3
"""Score saved predictions with the fixed report decoder (presence >= 0.2, temporal NMS 0.5, at most 10 moments).

    python -m vlm_grounding.evaluation.gam.score --input <output_root>/<name>/results [--datasets omtg_bench ...]

Writes <input>/scored/<dataset>/metrics.json and <input>/report_metrics.{json,csv}.
The paper scorer (python -m vlm_grounding.evaluation.gam.score_paper) also reports linear_weight_loo.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vlm_grounding.evaluation.gam import EVAL_TASKS
from vlm_grounding.evaluation.gam.frame_eval import commit_candidates, rank_candidates, score_frame_records, slot_arrays
from vlm_grounding.evaluation.gam.scorer import ScoredQuery, empty_gt_stats, score_multi, score_single

PRESENCE = 0.2
NMS = 0.5
MAX_CANDIDATES = 10


def score_records(records, task):
    assert task in ("single", "multi")
    ids = [str(r["sample_id"]) for r in records]
    assert len(ids) == len(set(ids))
    queries = []
    for r in records:
        assert r["protocol_version"] == "frame-v1"
        assert r["num_gt"] == len(r["gt_frame_spans"])
        spans, scores = slot_arrays(r["slots"])
        length = r["valid_length"]
        if not len(spans) or not np.isfinite(scores).all() or np.any(scores[:-1] < scores[1:]):
            raise ValueError("Expected a nonempty list of slots sorted by decreasing score")
        if np.any((spans[:, 0] < 0) | (spans[:, 0] > spans[:, 1]) | (spans[:, 1] >= length)):
            raise ValueError("Invalid frame interval")
        committed, _ = commit_candidates(spans, scores, PRESENCE, NMS, MAX_CANDIDATES)
        ranked, _ = rank_candidates(spans, scores, NMS, MAX_CANDIDATES)
        queries.append(
            ScoredQuery(
                query_id=str(r["sample_id"]),
                task=task,
                scope="positive" if r["num_gt"] else "empty_gt",
                gt_spans=r["gt_frame_spans"],
                top1=spans[0].tolist(),
                committed=committed.tolist(),
                candidates=ranked.tolist(),
                n_pred_raw=len(spans),
            )
        )
    metrics = (score_single if task == "single" else score_multi)(queries)
    positive = sum(q.scope == "positive" for q in queries)
    return {
        "queries": len(records),
        "task": task,
        "metrics": metrics,
        "empty_gt_report": empty_gt_stats(queries),
        "mean_submitted_on_positive": sum(len(q.committed) for q in queries if q.scope == "positive")
        / max(1, positive),
        "frame_metrics": score_frame_records(
            records, presence_threshold=PRESENCE, nms_threshold=NMS, max_candidates=MAX_CANDIDATES
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--datasets", nargs="+")
    a = p.parse_args()
    root = Path(a.input)
    summary = {}
    rows = []
    for ds in a.datasets or EVAL_TASKS:
        source = root / ds / "frame_predictions.jsonl"
        records = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        meta = json.loads((root / ds / "eval_summary.json").read_text())
        assert len(records) == meta["n_queries"]
        kind = EVAL_TASKS[ds]
        if kind != "split_single_multi":
            groups = [(ds, kind, records)]
        else:
            groups = [
                (ds + "_single", "single", [r for r in records if r["num_gt"] == 1]),
                (ds + "_multi", "multi", [r for r in records if r["num_gt"] >= 2]),
            ]
        for name, task, group in groups:
            value = score_records(group, task)
            value.update(
                dataset=name,
                source_predictions=str(source),
                scoring={
                    "presence_threshold": 0.2,
                    "nms_threshold": 0.5,
                    "max_candidates": 10,
                    "postprocessor": "original",
                },
            )
            out = root / "scored" / name
            out.mkdir(parents=True, exist_ok=True)
            (out / "metrics.json").write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
            summary[name] = value["metrics"]
            rows.append(
                {
                    "dataset": name,
                    "queries": len(group),
                    **value["metrics"]["new"],
                    "tf1_0.5": value["metrics"]["old"].get("tf1_0.5"),
                }
            )
    (root / "report_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (root / "report_metrics.csv").open("w") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"groups": len(summary), "results": str(root / "report_metrics.json")}))


if __name__ == "__main__":
    main()
