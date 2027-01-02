"""A launch is reserved before even the first worker heartbeat exists."""

import json
import multiprocessing
import os
import time

import pytest

from vlm_grounding.models.gam import run_ownership as jobs

pytestmark = pytest.mark.skipif(os.name != "posix", reason="online launchers use POSIX process groups")


def _compete(runs, barrier, results, job):
    barrier.wait(timeout=15)
    results.put((job, jobs.claim(runs, job, 2)))


def test_only_one_launcher_starts_before_first_heartbeat(tmp_path):
    ctx = multiprocessing.get_context("spawn")
    gate, results = ctx.Barrier(2), ctx.Queue()
    runs = tmp_path / "runs"
    workers = [ctx.Process(target=_compete, args=(runs, gate, results, name)) for name in ("a", "b")]
    for worker in workers:
        worker.start()
    try:
        outcomes = dict(results.get(timeout=20) for _ in workers)
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
        results.close()
    assert sorted(outcomes.values()) == ["owner", "yield"]
    current = json.loads((runs / "owner.json").read_text())
    assert outcomes[current["id"]] == "owner"
    assert jobs.claim(runs, current["id"], 2) == "yield"


def test_abandoned_startup_expires(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    previous = {"id": "old", "world": 8, "claimed_at": time.time() - jobs.ALIVE_SECONDS - 1}
    (runs / "owner.json").write_text(json.dumps(previous))
    assert jobs.claim(runs, "new", 1) == "owner"
    assert json.loads((runs / "owner.json").read_text())["id"] == "new"


def test_live_owner_yields_only_to_larger_job(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    assert jobs.claim(runs, "small", 2) == "owner"
    previous = jobs.Ownership(runs, "small")
    (runs / "heartbeat").write_text("small\n")
    now = time.time() + 0.1
    os.utime(runs / "heartbeat", (now, now))
    monkeypatch.setattr(jobs, "proves_alive", lambda runs, log: True)
    assert jobs.claim(runs, "equal", 2) == "yield"
    assert previous.new_owner() is None

    # A stale hand-over record must not let the new launcher proceed early.
    (runs / "released.json").write_text(json.dumps({"id": "small", "to": "big", "step": 1}))
    monkeypatch.setattr(jobs.time, "sleep", lambda _: previous.release(42, previous.new_owner()))
    assert jobs.claim(runs, "big", 4) == "owner"
    assert previous.new_owner() == "big"
    assert json.loads((runs / "released.json").read_text())["step"] == 42
