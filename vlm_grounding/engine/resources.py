"""Locate packaged resources from a checkout or a wheel, with caller-owned files taking precedence."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def resource_path(path: str | Path, *, root: Path = ROOT, moved: dict[str, str] | None = None) -> Path:
    path = Path(path).expanduser()
    if path.exists():
        return path
    relative = path.relative_to(root) if path.is_relative_to(root) else path
    bundled = root / relative
    if bundled.exists():
        return bundled
    if moved and relative.as_posix() in moved:
        return root / moved[relative.as_posix()]
    return path
