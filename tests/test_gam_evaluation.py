"""Compatibility tests for the GAM benchmark, coverage validation and result files."""

import json
from types import SimpleNamespace

import pytest
import torch

from vlm_grounding.engine.distributed import DistributedContext
from vlm_grounding.evaluation.gam.predictions import PredictionCollector, collect_predictions
from vlm_grounding.evaluation.runner import rank_units
from vlm_grounding.models.gam.evaluate_online import GAMBenchmark, merge_loss_metrics
from vlm_grounding.models.gam.train_online import rank_units as train_units


@pytest.mark.parametrize("count,part,real", [(3, 0, 2), (3, 1, 1), (1, 1, 0)])
def test_rank_batch_keeps_logical_padding_and_denominators(count, part, real):
    from vlm_grounding.data.gam.online_video import OnlineVideoCollator
    from vlm_grounding.data.gam.queries import rank_half

    plans = {i: SimpleNamespace(T=i + 1, grid_h=2, grid_w=2) for i in range(count)}
    collator = OnlineVideoCollator(99, 1, plans, video_processor=None)
    examples = []
    for i in range(count):
        row = dict.fromkeys(("sample_id", "qid", "video_id", "video_relpath", "video_path", "query",
                             "source", "source_split", "annotation_scope", "quality_flags",
                             "frame_indices", "decoder_fps"), i)
        examples.append(dict(
            row, input_ids=torch.arange(count - i), attention_mask=torch.ones(count - i),
            moment_mask=torch.arange(count - i) == count - i - 1, duration=2.0,
            targets=torch.ones(i % 2, 2), cache_locator={"object_id": i, "T": i + 1, "S": 1},
        ))
    selected = rank_half(examples, part)
    frames = {i: torch.zeros(1) for i in range(count)}
    batch = collator.collate_rank(examples, selected, frames)
    assert batch["_rank_examples"] == real
    assert batch["_logical_samples"] == count and batch["_logical_positives"] == count // 2
    assert batch["spatial_pad_steps"] == batch["spatial_pad_tokens"] == count
    assert list(batch["input_ids"].shape) == [max(1, real), count]
    for index, item in enumerate(selected or examples[:1]):
        pad = item["sample_id"]
        assert batch["input_ids"][index].tolist() == [99] * pad + list(range(count - pad))
        assert batch["attention_mask"][index].tolist() == [0] * pad + [1] * (count - pad)


def test_rank_mapping_preserves_four_logical_shards():
    for size in (1, 2, 4, 8):
        for rank in range(size):
            ctx = DistributedContext(rank, rank, size)
            assert [divmod(u, 2) for u in rank_units(ctx, GAMBenchmark.units)] == train_units(rank, size)


def test_collector_retains_slots_and_weighted_loss():
    class Model(torch.nn.Module):
        def forward(self, input_ids):
            n = len(input_ids)
            masks = torch.ones(n, 2, 3)
            return SimpleNamespace(
                intervals=torch.tensor([[[0., 1.], [0., .5]]]).expand(n, 2, 2),
                presence_logits=torch.zeros(n, 2), membership_logits=masks, start_logits=masks, end_logits=masks,
                pred_start_idx=torch.zeros(n, 2), pred_end_idx=torch.ones(n, 2),
                temporal_valid_lengths=torch.full((n,), 3), temporal_mask=torch.ones(n, 3, dtype=torch.bool),
            )

    def criterion(intervals, logits, targets, **kwargs):
        n = len(targets)
        return SimpleNamespace(
            **{key: torch.tensor(float(n)) for key in PredictionCollector._terms},
            positive_slots=1, negative_slots_supervised=2 * n - 1, mean_matched_frame_iou=torch.tensor(1. / n),
        )

    def batch(ids):
        n = len(ids)
        return dict(
            input_ids=torch.ones(n, 4), annotation_scope=["complete_set"] * n, sample_id=ids, video_id=ids,
            targets=[torch.tensor([[0., 1.]])] * n, query=["x"] * n, durations=[3.] * n,
            source_split=["test"] * n, quality_flags=[[]] * n,
        )

    inputs = [batch(["a", "b"]), batch(["c"])]
    records, metrics = collect_predictions(Model(), inputs, criterion, torch.device("cpu"))
    assert [r.sample_id for r in records] == ["a", "b", "c"]
    assert all(list(r.scores) == [.5, .5] for r in records)
    assert metrics["examples"] == 3 and metrics["loss"] == pytest.approx(5 / 3)
    assert metrics["mean_matched_frame_iou"] == .75 and metrics["negative_slots_supervised"] == 4
    per_unit = [collect_predictions(Model(), [x], criterion, torch.device("cpu"))[1] for x in inputs]
    assert merge_loss_metrics(per_unit) == metrics


def fixture_benchmark(tmp_path):
    benchmark = object.__new__(GAMBenchmark)
    benchmark.name = "fixture"
    benchmark.parts = tmp_path
    benchmark.shards = []
    benchmark.records = {k: {} for k, _ in benchmark.files}
    benchmark.ids = ["a", "b", "c"]
    for rank, sample_ids in enumerate([["b", "a"], ["c"]]):
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(dict(rank=rank, n_queries=len(sample_ids))))
        for prefix, _ in benchmark.files:
            (tmp_path / f"{prefix}_rank{rank}.jsonl").write_text(
                "".join(json.dumps(dict(sample_id=sid)) + "\n" for sid in sample_ids)
            )
    return benchmark


def test_duplicate_rank_output_is_rejected(tmp_path):
    ds = fixture_benchmark(tmp_path)
    ds.merge_rank(0)
    (tmp_path / "frame_rank1.jsonl").write_text('{"sample_id":"a"}\n')
    with pytest.raises(RuntimeError, match="duplicate prediction"):
        ds.merge_rank(1)


def test_missing_or_mixed_rank_results_are_rejected(tmp_path):
    ds = fixture_benchmark(tmp_path)
    ds.merge_rank(0)
    with pytest.raises(RuntimeError, match="merged coverage mismatch"):
        ds.compute()
    (tmp_path / "seconds_rank1.jsonl").write_text("")
    with pytest.raises(RuntimeError, match="seconds shard size"):
        ds.merge_rank(1)
    assert not (tmp_path / "complete.json").exists()


def test_summary_uses_positive_counts_and_paper_percentages(tmp_path):
    from vlm_grounding.evaluation.gam import write_gam_summary

    row = {"method": "linear_weight_loo", "miou": 45.333, "r1_0.3": 66., "r1_0.5": 36., "r1_0.7": 16.}
    report = dict(
        verified=True, rows=[dict(row, dataset="soccer", queries=9, positive=4)],
        macro=[dict(row, dataset="macro1")],
    )
    (tmp_path / "paper_protocol_metrics.json").write_text(json.dumps(report))
    write_gam_summary(tmp_path, "checkpoint_epoch3.pt")
    text = (tmp_path / "summary.md").read_text()
    assert "| soccer | 4 | 45.33 | 66.00 | 36.00 | 16.00 |" in text
    assert "| macro1 |  | 45.33 |" in text


def test_report_scoring_keeps_the_frame_threshold_and_empty_queries_separate():
    from vlm_grounding.evaluation.gam.score import score_records

    slots = [
        dict(start_idx=0, end_idx=3, score=0.9),
        dict(start_idx=0, end_idx=2, score=0.7),  # suppressed by the first span
        dict(start_idx=6, end_idx=7, score=0.2),  # exactly on the presence threshold
    ]
    record = dict(protocol_version="frame-v1", valid_length=8, sample_id="positive", slots=slots)
    positive = dict(record, num_gt=2, gt_frame_spans=[[0, 3], [6, 7]])
    empty = dict(record, num_gt=0, gt_frame_spans=[], sample_id="negative", slots=[dict(slots[0], score=0.19)])
    report = score_records([positive, empty], "multi")
    assert report["metrics"]["new"]["miou"] == 1.0
    assert report["mean_submitted_on_positive"] == 2
    assert report["empty_gt_report"]["empty_return_rate"] == 1.0
    single = dict(record, num_gt=1, gt_frame_spans=[[0, 3]])
    assert score_records([single], "single")["metrics"]["new"]["miou"] == 1.0
