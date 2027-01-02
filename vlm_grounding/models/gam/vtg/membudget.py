"""Measure the current cgroup v2 memory pressure, with a host fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

GIB = 1024 ** 3


def _cgroup_v2_dir() -> Path | None:
    """Resolve this process's cgroup v2 directory under the mounted hierarchy."""
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0":
                relative = parts[2].lstrip("/")
                candidate = Path("/sys/fs/cgroup") / relative
                if candidate.is_dir():
                    return candidate
                # namespaced container: the mount root *is* our cgroup
                if Path("/sys/fs/cgroup/memory.max").exists():
                    return Path("/sys/fs/cgroup")
    except OSError:
        pass
    if Path("/sys/fs/cgroup/memory.max").exists():
        return Path("/sys/fs/cgroup")
    return None


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text().strip()
    except OSError:
        return None
    if text == "max":
        return -1
    try:
        return int(text)
    except ValueError:
        return None


def _read_keyed(path: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in path.read_text().splitlines():
            key, _, value = line.partition(" ")
            try:
                out[key] = int(value)
            except ValueError:
                continue
    except OSError:
        pass
    return out


class CgroupMemory:
    """cgroup v2 (with a v1 fallback) memory view for *this* process's cgroup.

    Walks to the nearest ancestor that actually declares a limit, because a container often
    leaves the leaf cgroup unlimited and enforces at a parent.
    """

    def __init__(self) -> None:
        self.version = 0
        self.dir: Path | None = None
        self.limit_bytes: int | None = None
        self.limit_source: str | None = None
        self.swap_max: int | None = None

        directory = _cgroup_v2_dir()
        if directory is not None:
            self.version = 2
            self.dir = directory
            node: Path | None = directory
            root = Path("/sys/fs/cgroup")
            while node is not None:
                value = _read_int(node / "memory.max")
                if value is not None and value > 0:
                    self.limit_bytes = value
                    self.limit_source = str(node / "memory.max")
                    break
                if node == root:
                    break
                node = node.parent if node.parent != node else None
            self.swap_max = _read_int(directory / "memory.swap.max")
        elif Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").exists():
            self.version = 1
            self.dir = Path("/sys/fs/cgroup/memory")
            value = _read_int(self.dir / "memory.limit_in_bytes")
            # v1 uses a sentinel near 2^63 for "unlimited"
            if value is not None and 0 < value < (1 << 62):
                self.limit_bytes = value
                self.limit_source = str(self.dir / "memory.limit_in_bytes")

    # ------------------------------------------------------------------ live sample
    def sample(self) -> dict[str, Any]:
        if self.dir is None:
            return {"cgroup_version": 0}
        if self.version == 2:
            stat = _read_keyed(self.dir / "memory.stat")
            events = _read_keyed(self.dir / "memory.events")
            current = _read_int(self.dir / "memory.current")
            peak = _read_int(self.dir / "memory.peak")
            return {
                "cgroup_version": 2,
                "limit_bytes": self.limit_bytes,
                "current_bytes": current,
                # memory.peak only exists on newer kernels; None is reported honestly
                # rather than substituting current and calling it a peak.
                "peak_bytes": peak if (peak is not None and peak >= 0) else None,
                "anon_bytes": stat.get("anon"),
                "file_bytes": stat.get("file"),
                "shmem_bytes": stat.get("shmem"),
                "slab_bytes": stat.get("slab"),
                "inactive_file_bytes": stat.get("inactive_file"),
                "active_file_bytes": stat.get("active_file"),
                "pgmajfault": stat.get("pgmajfault"),
                "events": events,
                "swap_max": self.swap_max,
            }
        stat = _read_keyed(self.dir / "memory.stat")
        return {
            "cgroup_version": 1,
            "limit_bytes": self.limit_bytes,
            "current_bytes": _read_int(self.dir / "memory.usage_in_bytes"),
            "peak_bytes": _read_int(self.dir / "memory.max_usage_in_bytes"),
            "anon_bytes": stat.get("rss"),
            "file_bytes": stat.get("cache"),
            "shmem_bytes": stat.get("shmem"),
            "events": {"oom_kill": _read_keyed(self.dir / "memory.oom_control").get("oom_kill", 0)},
        }


def meminfo_available() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemTotal", "MemFree", "MemAvailable", "Shmem", "SwapTotal", "SwapFree"):
                out[key] = int(value.strip().split()[0]) * 1024
    except OSError:
        pass
    return out


def host_memory_usage(sample: dict[str, Any]) -> tuple[int, int, int]:
    """Current, working and limit bytes for both the launcher and the online worker."""
    current = sample.get("current_bytes")
    limit = sample.get("limit_bytes")
    if current is None:
        # WSL can expose inactive_file but no memory.current. MemAvailable already
        # accounts for reclaimable pages, so do not subtract inactive_file again.
        info = meminfo_available()
        total = info["MemTotal"]
        used = max(0, total - info["MemAvailable"])
        return used, used, total
    working = max(0, current - (sample.get("inactive_file_bytes") or 0))
    return current, working, limit or meminfo_available()["MemTotal"]
