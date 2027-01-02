"""Use CPU ranks to test torchrun coordination without a model or any video data."""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vlm_grounding.engine import distributed
from vlm_grounding.models.gam import launch as gam_launch


def test_external_gpus_must_match(monkeypatch):
    run = SimpleNamespace(gpus=None)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert gam_launch.torchrun_size(run) is None
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    assert gam_launch.torchrun_size(run) == 2
    run.gpus = 4
    with pytest.raises(ValueError, match="conflicts"):
        gam_launch.torchrun_size(run)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    with pytest.raises(ValueError, match="single"):
        gam_launch.torchrun_size(run)


def test_plain_python_starts_exactly_one_job(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    settings = SimpleNamespace(run=SimpleNamespace(gpus=2))
    calls = []
    monkeypatch.setattr(gam_launch, "run_child", lambda command, *args: calls.append(command))

    def prepare(settings, args, worker):
        worker("train", ["--config", "shared.yaml"], None, "training", {}, 123, settings.run.gpus)

    gam_launch.launch_gam(settings, None, prepare)
    (cmd,) = calls
    assert cmd[1:3] == ["-m", "torch.distributed.run"]
    assert "--nproc_per_node=2" in cmd
    assert cmd[-4:-2] == ["--module", "vlm_grounding.models.gam.train_online"]
    assert cmd[-2:] == ["--config", "shared.yaml"]


def _rank(rank, directory, mode):
    os.environ.update(LOCAL_RANK=str(rank), RANK=str(rank), LOCAL_WORLD_SIZE="2", WORLD_SIZE="2")
    settings = SimpleNamespace(run=SimpleNamespace(gpus=None))

    def init(backend):
        assert backend == "gloo"
        dist.init_process_group(backend, init_method=(directory / "init").as_uri(), rank=rank, world_size=2)
        return distributed.DistributedContext(rank, rank, 2)

    def prepare(settings, args, worker):
        assert rank == 0 and settings.run.gpus == 2
        (directory / "prepared").touch(exist_ok=False)
        if mode == "error":
            raise ValueError("invalid manifest")
        if mode == "run":
            worker("evaluate", ["--config", "resolved.yaml"], directory, "eval", {}, 128, 2)

    def record(context, operation, argv):
        assert context.rank == rank
        t = torch.tensor(1)
        dist.all_reduce(t)
        assert t.item() == 2
        (directory / f"{rank}.json").write_text(json.dumps([operation, argv]))

    distributed.init_distributed = init
    gam_launch._worker = record
    if mode == "error" and rank == 0:
        with pytest.raises(ValueError, match="invalid manifest"):
            gam_launch.launch_gam(settings, SimpleNamespace(), prepare)
    else:
        gam_launch.launch_gam(settings, SimpleNamespace(), prepare)
    assert not dist.is_initialized()


@pytest.mark.parametrize("mode", ["run", "skip", "error"])
def test_preparation_runs_once_and_releases_idle_ranks(tmp_path, mode):
    mp.start_processes(_rank, (tmp_path, mode), nprocs=2, start_method="fork")
    assert (tmp_path / "prepared").is_file()
    for rank in range(2):
        p = tmp_path / f"{rank}.json"
        if mode != "run":
            assert not p.exists()
        else:
            assert json.loads(p.read_text()) == ["evaluate", ["--config", "resolved.yaml"]]
