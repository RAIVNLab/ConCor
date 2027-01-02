"""Lightweight memory guard checks. No model, CUDA or training data required."""

from vlm_grounding.models.gam import common as _common
from vlm_grounding.models.gam.vtg import membudget


def test_wsl_without_memory_current_uses_the_same_estimate_in_both_guards(monkeypatch):
    sample = {"current_bytes": None, "inactive_file_bytes": 3 * membudget.GIB, "events": {"oom_kill": 1}}
    info = {"MemTotal": 20 * membudget.GIB, "MemAvailable": 5 * membudget.GIB}
    monkeypatch.setattr(membudget, "meminfo_available", lambda: info)
    monkeypatch.setattr(membudget.CgroupMemory, "sample", lambda self: sample)
    assert membudget.host_memory_usage(sample) == (15 * membudget.GIB, 15 * membudget.GIB, 20 * membudget.GIB)
    reading = _common.memory_sample()
    assert reading["host_current_gib"] == reading["host_working_gib"] == 15
    assert reading["limit_gib"] == 20
    assert reading["events"] == {"oom_kill": 1}


def test_cgroup_usage_uses_its_own_limit_and_reclaims_inactive_files_once(monkeypatch):
    monkeypatch.setattr(membudget, "meminfo_available", lambda: {"MemTotal": 1000})
    sample = {"current_bytes": 50, "limit_bytes": 80, "inactive_file_bytes": 10}
    assert membudget.host_memory_usage(sample) == (50, 40, 80)
    assert membudget.host_memory_usage(dict(sample, limit_bytes=None)) == (50, 40, 1000)
    assert membudget.host_memory_usage(dict(sample, current_bytes=0)) == (0, 0, 80)
