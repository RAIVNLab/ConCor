"""GAM field-of-view and frame sampling using the pinned release implementation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from vlm_grounding.data.gam.manifest import sha

VENDORED_EXTRACTOR_SHA256 = "08f93e9e09b7dc6127b41c258d34d6d80b867ab7c21e4415fd4027e043b81c04"


def _load_reference_extractor():
    """Import the vendored copy after proving it matches the frozen original.

    Semantic equivalence with the historical cache is the whole point of this
    experiment, so a silently edited local copy is a correctness failure, not a
    convenience.  Only the packaged copy is read; no original-workspace dependency exists.
    """

    import importlib.util

    vendored = Path(__file__).resolve().parent / "vendor" / "qwen35_adaptive512eq.py"
    if not vendored.is_file():
        raise FileNotFoundError(f"vendored reference extractor missing: {vendored}")
    local_digest = sha(vendored)
    if local_digest != VENDORED_EXTRACTOR_SHA256:
        raise RuntimeError(
            f"vendored extractor sha256 {local_digest} != pinned "
            f"{VENDORED_EXTRACTOR_SHA256}: refusing to run with unknown semantics"
        )
    specification = importlib.util.spec_from_file_location(
        "vtg_vendored_adaptive512eq", vendored
    )
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


REFERENCE = _load_reference_extractor()

PIXELS_PER_FRAME = REFERENCE.PIXELS_PER_FRAME
SECONDS_PER_TOKEN = REFERENCE.SECONDS_PER_TOKEN
MIN_TOTAL_PIXELS = REFERENCE.MIN_TOTAL_PIXELS
TEMPORAL_PATCH_SIZE = REFERENCE.TEMPORAL_PATCH_SIZE
PATCH_SIZE = REFERENCE.PATCH_SIZE
SPATIAL_MERGE_SIZE = REFERENCE.SPATIAL_MERGE_SIZE
ALIGN = REFERENCE.ALIGN


def indices_digest(indices: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(indices.astype(np.int64))
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def build_global_indices(
    source_frame_start: int,
    source_frame_end_exclusive: int,
    num_frames: int,
) -> np.ndarray:
    """The one global sampling decision, honouring an integer source window.

    For a full video the window is ``[0, native_total_frames)`` and this reduces
    to the reference ``uniform_indices(total_frames, num_frames)`` exactly.  For
    a clip row the window is the historical ``[grid_lo_frame, grid_hi_frame + 1)``
    taken from provenance -- never re-derived from float clip seconds.
    """

    span = int(source_frame_end_exclusive) - int(source_frame_start)
    if span < 1:
        raise ValueError(
            f"empty source frame window [{source_frame_start}, {source_frame_end_exclusive})"
        )
    relative = REFERENCE.uniform_indices(span, int(num_frames))
    return (relative + int(source_frame_start)).astype(np.int64)
