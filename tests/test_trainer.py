"""Real training control with small CPU tasks, no model downloads."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vlm_grounding import load_train_settings
from vlm_grounding.engine.distributed import DistributedContext
from vlm_grounding.engine.trainer import Step, StepEnd, Trainer, TrainingTask


def test_resume_and_stop_after_saving():
    model = torch.nn.Linear(1, 1, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    events = []

    def prepare(step):
        def report(result):
            assert result.skipped == (step == 4)
            return StepEnd(save=lambda: events.append(("save", step)),
                           complete=lambda: events.append(("complete", step)), stop=step == 5)

        return Step(2, lambda i: model.weight.sum() * (float("nan") if step == 4 else 1), report,
                    after_backward=lambda i: events.append((step, i)))

    old = model.weight.detach().clone()
    task = TrainingTask("test", model, opt, None, 1., 3, 8, prepare, close=lambda: events.append("closed"))
    result = Trainer(task=task).train()
    assert result.step == 5 and result.stopped
    torch.testing.assert_close(model.weight, old - .1)
    assert events == [(4, 0), (4, 1), ("save", 4), ("complete", 4),
                      (5, 0), (5, 1), ("save", 5), ("complete", 5), "closed"]


def test_short_stream_cannot_report_completion():
    model = torch.nn.Linear(1, 1)
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    stream = iter([])
    task = TrainingTask("test", model, opt, None, 1., 0, 2, lambda step: next(stream))
    with pytest.raises(RuntimeError, match="exhausted before step 1"):
        Trainer(task=task).train()


@pytest.mark.parametrize("recipe", ["concor1/train.yaml", "concor2/train_0.8b.yaml"])
def test_concor_task_in_shared_loop(monkeypatch, recipe):
    from contextlib import nullcontext

    from vlm_grounding.models.shared.concor import train as native

    config = Path(__file__).resolve().parents[1] / "configs" / recipe
    settings = load_train_settings(str(config), ["optim.max_steps=3", "optim.grad_accum_steps=2",
        "data.packing=false", "data.shared_tables=false", "run.save_interval=2", "run.log_interval=1"])
    adapter = native.ConCorTask(settings, DistributedContext(0, 0, 1))
    module = torch.nn.Linear(1, 1, bias=False)
    module.config = None
    module.weight.data.fill_(1.)
    opt = torch.optim.SGD([dict(params=module.parameters(), peak_lr=.1, name="backbone")], lr=.1)
    events = []
    batch = dict(attention_mask=torch.ones(1), num_instances=torch.ones(1), x=torch.ones(1, 1))

    class Criterion:
        def count_valid_samples(self, b):
            return torch.ones(len(native.SUPERVISION_TERMS), dtype=torch.long)

        def __call__(self, output, b):
            return SimpleNamespace(terms={native.SUPERVISION_TERMS[0]: output.sum()}, diagnostics={})

        def step_objective(self, loss, counts, world, accum):
            assert world == 1 and accum == 2 and set(counts.values()) == {2}
            return sum(loss.terms.values()) / accum

    monkeypatch.setattr(torch, "autocast", lambda **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(native, "ConCorCriterion", lambda *a, **kw: Criterion())
    monkeypatch.setattr(native, "pixel_normalizers", lambda p: None)
    monkeypatch.setattr(native, "forward_inputs", lambda b, *a: {"input": b["x"]})
    monkeypatch.setattr(adapter, "_build_model", lambda: module)
    monkeypatch.setattr(adapter, "_restore_weights", lambda m: native.ResumeState(step=1))
    monkeypatch.setattr(adapter, "_freeze_pretrained_embeddings", lambda m: None)
    monkeypatch.setattr(adapter, "_build_optimizer", lambda *a: opt)
    monkeypatch.setattr(adapter, "_build_processor", lambda m: None)
    monkeypatch.setattr(adapter, "_build_loader", lambda *a: [batch] * 4)
    monkeypatch.setattr(adapter, "_init_wandb", lambda r: None)
    monkeypatch.setattr(adapter, "_save_checkpoint", lambda m, o, p, step, *a: events.append(step))
    assert Trainer(adapter.setup()).train().step == 3
    assert events == [2, 3]
    assert module.weight.item() < 1

    # A completed checkpoint may be newer than the requested stop step.
    monkeypatch.setattr(adapter, "_restore_weights", lambda m: native.ResumeState(step=4))
    assert Trainer(adapter.setup()).train().step == 4
    assert events == [2, 3]


@pytest.mark.parametrize("backend,failed", [("nccl", True), ("nccl", False), ("gloo", True)])
def test_distributed_cleanup_only_aborts_failed_nccl_jobs(monkeypatch, backend, failed):
    from vlm_grounding.engine import distributed

    events = []
    world = SimpleNamespace(abort=lambda: events.append("abort"))
    monkeypatch.setattr(distributed.dist, "group", SimpleNamespace(WORLD=world))
    monkeypatch.setattr(distributed.dist, "get_backend", lambda: backend)
    monkeypatch.setattr(distributed.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(distributed.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed.dist, "destroy_process_group", lambda: events.append("close"))

    def run():
        try:
            if failed:
                raise RuntimeError("worker failed")
        finally:
            distributed.shutdown_distributed(DistributedContext(0, 0, 2))

    if failed:
        with pytest.raises(RuntimeError, match="worker failed"):
            run()
    else:
        run()
    assert events == (["abort", "close"] if failed and backend == "nccl" else ["close"])
