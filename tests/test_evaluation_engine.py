"""The shared evaluation loop and native API, without GPUs or model downloads."""
import json
from types import SimpleNamespace

import pytest
import torch

from vlm_grounding.engine.distributed import DistributedContext
from vlm_grounding.evaluation.runner import Evaluation, EvaluationTask, rank_units
from vlm_grounding.models.shared.concor.settings import EvalSettings


class CPUContext(DistributedContext):
    @property
    def device(self):
        return torch.device("cpu")


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_logical_units_are_independent_of_world_size(size):
    contexts = [CPUContext(i, i, size) for i in range(size)]
    assert [u for ctx in contexts for u in rank_units(ctx, 8)] == list(range(8))
    for ctx in contexts:
        assert list(rank_units(ctx, None)) == [ctx.rank]
        assert len(rank_units(ctx, 8)) == 8 // size


def test_prepared_evaluation_uses_each_unit_once_and_reports_after_merge(monkeypatch):
    from vlm_grounding.evaluation import runner as evaluation

    events = []
    monkeypatch.setattr(evaluation, "barrier", lambda context: events.append("sync"))

    class Dataset:
        name = "test"
        units = 4

        def batches(self, unit):
            yield {"input": torch.tensor(unit)}
            yield {"input": torch.tensor(unit + 10)}

        def update(self, batch, output):
            assert not torch.is_grad_enabled()
            assert not torch.is_inference_mode_enabled()
            assert not model.training
            events.append(output.item())

        def save_rank(self):
            events.append("save")

        def merge_rank(self, rank):
            events.append(f"merge{rank}")

        def compute(self):
            return {"result": {"count": 8}}

    def datasets(only):
        assert only == ["test"]
        return [Dataset()]

    model = torch.nn.Identity()
    task = EvaluationTask(
        model, lambda batch, device: batch, datasets, lambda results: events.append("finish"),
        record=lambda *args: events.append("record"), inference_mode=False,
    )
    result = Evaluation(context=CPUContext(0, 0, 2), task=task).run(only=["test"])
    assert result == {"result": {"test": {"count": 8}}}
    assert events == [0, 10, 1, 11, "save", "sync", "merge0", "merge1", "sync", "record", "finish"]
    events.clear()
    result = Evaluation(context=CPUContext(1, 1, 2), task=task).run(only=["test"])
    assert result == {}
    assert events == [2, 12, 3, 13, "save", "sync", "sync"]

    def fail(rank):
        raise RuntimeError("bad shard")

    events.clear()
    monkeypatch.setattr(Dataset, "merge_rank", staticmethod(fail))
    with pytest.raises(RuntimeError, match="bad shard"):
        Evaluation(context=CPUContext(0, 0, 1), task=task).run(only=["test"])
    assert "finish" not in events and "record" not in events


def test_native_video_and_action_share_inference_and_keep_reports(monkeypatch, tmp_path):
    from vlm_grounding.models.shared.concor import evaluate as native

    calls = []

    class Model(torch.nn.Module):
        config = SimpleNamespace(has_action_tokens=True)

        def forward(self, x):
            assert torch.is_inference_mode_enabled()
            calls.append(x)
            return x

    class Metric:
        def __init__(self):
            self.rows = []

        def update(self, prediction, gt, row):
            assert prediction == gt
            self.rows.append(row)

        def compute(self):
            return {"num_samples": len(self.rows), "JointF1": 1.0}

    def loader(processor, dataset, batch_size, num_workers, sampler):
        assert sampler == [0, 1]
        return [dict(row_index=sampler, sample=dataset, original_size=[1, 1])]

    def decode(config, output, batch, index, *args, **kwargs):
        return dict(objects=output[index], actions=output[index], frame_indices=[0])

    monkeypatch.setattr(native, "ConCorModel", SimpleNamespace(from_pretrained=lambda *a, **kw: Model()))
    monkeypatch.setattr(native, "ConCorProcessor", SimpleNamespace(from_pretrained=lambda *a, **kw: None))
    monkeypatch.setattr(native, "load_data_paths", lambda p: None)
    monkeypatch.setattr(native, "build_dataset", lambda name, *args: [name + "0", name + "1"])
    monkeypatch.setattr(native, "is_video_dataset", lambda name: name == "video_dataset")
    monkeypatch.setattr(native, "build_evaluation_loader", loader)
    monkeypatch.setattr(native, "model_inputs", lambda batch, device: {"x": batch["sample"]})
    monkeypatch.setattr(native, "decode_sample", decode)
    for label in ("image", "video", "action"):
        monkeypatch.setattr(native, label + "_ground_truth", lambda sample, *args: sample)
        monkeypatch.setattr(native, label.title() + "Evaluator", Metric)

    settings = EvalSettings(output_dir=str(tmp_path))
    settings.model.checkpoint = "fixture"
    settings.image.datasets = ["image_dataset"]
    settings.action.datasets = settings.video.datasets = ["video_dataset"]
    adapter = native.ConCorEvaluation(settings, CPUContext(0, 0, 1))
    runner = Evaluation(adapter.context, adapter.task())
    report = runner.run()
    assert len(calls) == 2
    assert list(report) == ["image", "video", "action"]
    for task in report:
        name = "image_dataset" if task == "image" else "video_dataset"
        persisted = json.loads((tmp_path / task / name / "metrics.json").read_text())
        assert persisted["metrics"] == report[task][name] == {"num_samples": 2, "JointF1": 1.0}
    assert "video_dataset" in (tmp_path / "summary.md").read_text()
    assert runner.run(only=["video_dataset"])["image"] == {}
    assert len(calls) == 3
    assert set(adapter.evaluate_dataset("video_dataset", object(), object(), 1)) == {"objects", "actions"}
    with pytest.raises(ValueError, match="video benchmark"):
        adapter.evaluate_dataset("image_dataset", None, object(), 1)
