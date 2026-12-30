# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Where the data lives on this machine.

The released annotation files and the source media are downloaded separately
(`docs/DATA.md`). A data-paths YAML file names their locations:

    annotations: /data/ConCor-2-Data        # folder of the released annotation files
    media:                                   # one folder per media source
      coco: /data/coco
      sav: /data/sa-v

Dataset classes read `annotations/<file>` and resolve the media of a row under the media
root of their source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict

from vlm_grounding.engine.resources import resource_path
from vlm_grounding.engine.settings import read_yaml

_MOVED = {"data/concor/paths.yaml": "configs/data/paths.yaml"}


@dataclass
class DataPaths:
    """Locations of the annotation files and of the media of every source."""

    annotations: str
    media: Dict[str, str] = field(default_factory=dict)
    source: str = "<data paths>"

    def annotation_file(self, relative_path: str) -> str:
        """Absolute path of a released annotation file, e.g. `train/coco.parquet`."""
        return os.path.join(self.annotations, relative_path)

    def media_root(self, key: str) -> str:
        """Folder of the media source `key`."""
        root = self.media.get(key)
        if not root:
            raise KeyError(
                f"No media folder is set for {key!r} in {self.source}. Download the media of this source "
                f"(docs/DATA.md) and add `{key}: /path/to/folder` under `media`."
            )
        return root


def load_data_paths(path: str) -> DataPaths:
    """Read a data-paths YAML file. Environment variables and `~` in the paths are expanded."""
    path = str(resource_path(path, moved=_MOVED))
    spec = read_yaml(path) or {}
    unknown = sorted(set(spec) - {"annotations", "media"})
    if unknown:
        raise ValueError(f"{path}: unknown keys {unknown}; expected `annotations` and `media`.")
    if not spec.get("annotations"):
        raise ValueError(f"{path}: `annotations` (the folder of the released annotation files) is not set.")

    def expand(value: str) -> str:
        return os.path.expanduser(os.path.expandvars(str(value)))

    media = {str(key): expand(value) for key, value in (spec.get("media") or {}).items() if value}
    return DataPaths(annotations=expand(spec["annotations"]), media=media, source=path)


__all__ = ["DataPaths", "load_data_paths"]
