"""GAM benchmark definitions and aggregation of verified paper metrics."""

import json

EVAL_TASKS = {
    "activitynet": "single",
    "qvhighlights": "single",
    "longvale": "single",
    "coin": "single",
    "procobject": "split_single_multi",
    "omtg_bench": "multi",
    "soccer": "multi",
    "st_evidence_gen": "multi",
    "eg_vqa": "multi",
}
EVAL_SCOPES = list(EVAL_TASKS)


def write_gam_summary(results, checkpoint):
    """Render the verified GAM scores using the shared Markdown format, without rescoring."""
    from vlm_grounding.evaluation.runner import write_summary

    report = json.loads((results / "paper_protocol_metrics.json").read_text())
    if not report["verified"]:
        raise ValueError("Cannot report unverified GAM scores")
    tables = {}
    columns = {"mIoU": "miou", "R1@0.3": "r1_0.3", "R1@0.5": "r1_0.5", "R1@0.7": "r1_0.7"}
    for row in report["rows"] + report["macro"]:
        table = tables.setdefault(f"GAM temporal grounding, {row['method']} (positive queries)", {})
        metrics = {label: row[key] / 100 for label, key in columns.items()}
        if "positive" in row:
            metrics["num_samples"] = row["positive"]
        table[row["dataset"]] = metrics
    write_summary(results, str(checkpoint), tables, digits=2)
