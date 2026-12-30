"""Repeatable selection and strict tar range checks without network access."""

import hashlib
import tarfile

import httpx
import numpy as np
import pytest
from huggingface_hub import utils

from vlm_grounding.tools.gam.training_subset import fetch_member, training_rows


def test_training_rows_by_length_object_and_stable_ties():
    mapping = {"T": np.array([3, 2, 2, 2]), "object_id": np.array([b"a", b"b", b"a", b"a"])}
    assert training_rows(mapping, 0, 4).tolist() == [2, 3, 1, 0]
    assert training_rows(mapping, 1, 3).tolist() == [3, 1]
    for invalid in ((-1, 1), (1, 1), (0, 5)):
        with pytest.raises(ValueError):
            training_rows(mapping, *invalid)


@pytest.mark.parametrize("fault", [None, "status", "offset", "name", "data", "existing"])
def test_benchmark_subset_only_publishes_verified_new_files(tmp_path, monkeypatch, fault):
    data = b"sample" * 180000
    row = {
        "shard": "video_shards/shard.tar",
        "video": "videos/demo.mp4",
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    info = tarfile.TarInfo(row["video"] if fault != "name" else "videos/other.mp4")
    info.size = len(data)
    offset, end = 1024, 1024 + len(data) + 511

    def handle(request):
        assert request.headers["Range"] == f"bytes={offset}-{end}"
        header = f"bytes {offset if fault != 'offset' else 0}-{end}/{end + 512}"
        contents = data if fault != "data" else data[:-1] + b"x"
        return httpx.Response(
            200 if fault == "status" else 206, headers={"Content-Range": header}, content=info.tobuf() + contents
        )

    target = tmp_path / "demo.mp4"
    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        monkeypatch.setattr(utils, "get_session", lambda: client)
        monkeypatch.setattr(utils, "build_hf_headers", lambda headers: headers)
        if fault is None:
            fetch_member("local/test", target, row, offset)
            assert target.read_bytes() == data
        elif fault == "existing":
            target.write_bytes(b"untouched")
            with pytest.raises(FileExistsError):
                fetch_member("local/test", target, row, offset)
            assert target.read_bytes() == b"untouched"
        else:
            with pytest.raises((ValueError, RuntimeError)):
                fetch_member("local/test", target, row, offset)
            assert not list(tmp_path.iterdir())


def test_exact_training_ids(tmp_path):
    from vlm_grounding.tools.gam.training_subset import select_training_ids
    annotations = [{"sample_id": name} for name in "abc"]
    ids = tmp_path / "ids"
    ids.write_text("c\na\n")
    assert select_training_ids(annotations, ids) == annotations[::2]
    for content in ("", "a\na", "a\n\nb", "d"):
        ids.write_text(content)
        with pytest.raises(ValueError):
            select_training_ids(annotations, ids)
