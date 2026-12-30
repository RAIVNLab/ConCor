"""Resolve dataset locations and validate annotation, object and frame mappings."""

import hashlib
import json
import os
from pathlib import Path

from vlm_grounding.engine.resources import ROOT, resource_path
from vlm_grounding.engine.settings import read_yaml

DEFAULT_PATHS = "configs/data/gam.yaml"
GAM_PATHS = ROOT / DEFAULT_PATHS


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def paths_file(path):
    """Reuse an existing user file, including the former checkout paths."""
    if path == "configs/paths.yaml" and not Path(path).exists():
        return ROOT / path
    return resource_path(path, moved={"data/gam/paths.yaml": DEFAULT_PATHS}).resolve()


def load_paths(path, *, keys=("pretrained_model", "data_root", "output_root")):
    """configs/data/gam.yaml: ``pretrained_model``, ``data_root`` and ``output_root``.
    A relative entry is resolved against the folder of the yaml file."""
    path = paths_file(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing GAM data.paths file: {path}")
    values = read_yaml(path)
    # A wheel's copy of the template must never send data or runs into site-packages.
    base = path.parent
    if path == GAM_PATHS and not (ROOT / "pyproject.toml").is_file():
        base = Path.cwd() / Path(DEFAULT_PATHS).parent
    for key in keys:
        if not isinstance(values, dict) or not values.get(key):
            raise ValueError(f"{path}: {key} is not set")
        p = Path(os.path.expandvars(os.path.expanduser(str(values[key]))))
        values[key] = str(p if p.is_absolute() else (base / p).resolve())
    return values


def manifest_dir(paths, name):
    return Path(paths["output_root"]) / "manifests" / name


def scope_files(paths, folder, scope):
    """Annotation, mapping and decode plans of one scope: the manifest's subset if it wrote one."""
    data = Path(paths["data_root"])
    objects = folder / f"{scope}.objects.jsonl"
    assert objects.is_file(), f"No manifest for {scope}: run python -m vlm_grounding.tools.gam.prepare_data ({objects})"
    subset = folder / f"{scope}.annotations.jsonl"
    if subset.is_file():
        return str(subset), str(folder / f"{scope}.mapping"), str(objects)
    return str(data / "annotations" / f"{scope}.jsonl"), str(data / "mappings" / scope), str(objects)


def check_scope(annotations, mapping, objects, stat_videos):
    import numpy as np

    ids = [str(json.loads(line)["sample_id"]) for line in open(annotations) if line.strip()]
    assert ids and len(ids) == len(set(ids)), "Empty annotations or duplicate sample_id"
    side = json.loads(Path(mapping + ".json").read_text())
    digest = sha(annotations)
    if side.get("annotation_sha256"):
        assert digest == side["annotation_sha256"], f"Annotation checksum differs from mapping: {annotations}"
    with np.load(mapping + ".npz", allow_pickle=False) as x:
        row = {s.decode(): i for i, s in enumerate(x["sample_id"].tolist())}
        assert all(s in row for s in ids), "Annotations have unmapped sample_id"
        object_ids = x["object_id"]  # NpzFile decompresses on every access: read once
        needed = {object_ids[row[s]].decode() for s in ids}
    plans = {}
    for line in open(objects):
        record = json.loads(line)
        if record["object_id"] in needed:
            plans[record["object_id"]] = record
    assert set(plans) == needed, f"{len(needed - set(plans))} mapped objects have no decode plan"
    if stat_videos:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(32) as pool:
            exists = list(pool.map(lambda r: os.path.exists(r["path"]), plans.values()))
        missing = [r["path"] for r, ok in zip(plans.values(), exists) if not ok]
        assert not missing, f"{len(missing)} local videos missing, e.g. {missing[:3]}"
    tokens = [r["T"] * (r["resized_height"] // 32) * (r["resized_width"] // 32) for r in plans.values()]
    return {
        "records": len(ids),
        "annotation_sha256": digest,
        "source_mapping": mapping,
        "objects": len(plans),
        "videos_checked": bool(stat_videos),
        "visual_tokens_max": max(tokens),
        "modes": {m: sum(r.get("mode") == m for r in plans.values()) for m in ("exact", "replanned")},
    }


def localize_mapping(annotations, mapping, destination, check):
    """Give the run its own copy of the small mapping side file; the index itself is linked."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    source = Path(mapping)
    side = json.loads(Path(str(source) + ".json").read_text())
    side.update(
        annotation_path=str(Path(annotations).resolve()),
        annotation_sha256=check["annotation_sha256"],
        num_records=check["records"],
        relocated_from=str(source),
    )
    link = Path(str(destination) + ".npz")
    target = Path(str(source) + ".npz").resolve()
    if link.is_symlink():
        if link.resolve() != target:
            link.unlink()
            link.symlink_to(target)
    else:
        link.symlink_to(target)
    Path(str(destination) + ".json").write_text(json.dumps(side, indent=2) + "\n")
    return str(destination)
