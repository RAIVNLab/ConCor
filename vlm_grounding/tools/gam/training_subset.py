"""Fetch only the files needed to reproduce a GAM training benchmark.

This particular release stores uncompressed tar members in the same order
as train_videos.jsonl. Require matching indices, an exact range response,
the expected member header and the whole-file checksum before publishing.
"""

from __future__ import annotations

import hashlib
import json
import os
import tarfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

REVISION = "3fe461688f63bd4adc70dd30c81bab792e6694e1"
INDEX = {
    "annotations/train.jsonl": "6a3da4116c7f3b8c533d341762dc05081dd2ff034fcbfa5f1349d77a98961388",
    "mappings/train.npz": "c25ecc3478ec9b005969dedf375d6ccb66c116d6e1f60239a72d9682558c8a08",
    "mappings/train.json": "5a4926414e7cfcdb99900a2f5d04e9d5d0953abcc456bbab92436056def51fab",
    "objects/train.jsonl": "fb1b29bb225b08033efc4283b4fc67473736a4995d5b3d99d189ecb916bbf8f0",
    "train_videos.jsonl": "b78c44eef05d311fe038e316f4aaa6f6d2e61a933d593e498d91eb8863d01526",
}


def select_training_ids(annotations, file):
    """Keep a fixed set in release order. Reject duplicate or missing sample IDs."""
    requested = file.read_text().splitlines()
    selected = set(requested)
    if not selected or len(selected) != len(requested) or "" in selected:
        raise ValueError("Expected non-empty unique training IDs")
    keep = [a for a in annotations if str(a["sample_id"]) in selected]
    if len(keep) != len(selected) or {str(a["sample_id"]) for a in keep} != selected:
        raise ValueError("Incomplete or ambiguous annotation coverage for --train-ids")
    return keep


def training_rows(mapping, start, stop):
    lengths, objects = mapping["T"], mapping["object_id"]
    if not 0 <= start < stop <= len(lengths):
        raise ValueError("Expected 0 <= START < STOP <= number of training samples")
    return np.lexsort((objects, lengths))[start:stop]


def check_file(path, expected):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected checksum at {path}. Use a separate data_root for this revision.")


def shard_members(data, selection):
    with np.load(data / "mappings/train.npz", allow_pickle=False) as mapping:
        rows = training_rows(mapping, *selection)
        wanted = set(mapping["object_id"][rows].astype(str))
    with (data / "objects/train.jsonl").open() as f:
        videos = {r["plan"]["video"] for r in map(json.loads, f) if r["object_id"] in wanted}
    offsets = defaultdict(int)
    with (data / "train_videos.jsonl").open() as f:
        for row in map(json.loads, f):
            shard = row["shard"]
            if row["video"] in videos:
                videos.remove(row["video"])
                yield row, offsets[shard]
            offsets[shard] += 512 + ((row["bytes"] + 511) // 512) * 512
    if videos:
        raise ValueError(f"{len(videos)} selected videos unavailable in the training archives")


def fetch_member(repo, target, row, offset):
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers, get_session

    url = hf_hub_url(repo, row["shard"], repo_type="dataset", revision=REVISION)
    end = offset + 511 + row["bytes"]
    headers = build_hf_headers(headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
    with get_session().stream("GET", url, headers=headers, follow_redirects=True, timeout=90) as response:
        if response.status_code != 206 or not response.headers.get("Content-Range", "").startswith(
            f"bytes {offset}-{end}/"
        ):
            raise RuntimeError(f"Expected exact byte range from {row['shard']}, got HTTP {response.status_code}")
        blocks = response.iter_bytes(chunk_size=1024**2)
        first = next(blocks, b"")
        info = tarfile.TarInfo.frombuf(first[:512], "utf-8", "strict")
        if not info.isfile() or info.name != row["video"] or info.size != row["bytes"]:
            raise ValueError("Training archive does not match its video index")
        target.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=target.parent) as tmp:
            tmp.write(first[512:])
            for block in blocks:
                tmp.write(block)
                if tmp.tell() > info.size:
                    raise ValueError("Oversized range response")
            tmp.flush()
            check_file(Path(tmp.name), row["sha256"])
            os.link(tmp.name, target)  # Atomic publication, never replace an existing file.


def download_subset(repo, data, selection, workers, dry_run):
    from huggingface_hub import hf_hub_download

    for name, checksum in INDEX.items():
        if not (data / name).exists():
            hf_hub_download(repo, name, repo_type="dataset", local_dir=data, revision=REVISION)
        check_file(data / name, checksum)

    missing = []
    for row, offset in shard_members(data, selection):
        target = data / row["video"]
        if not target.resolve().is_relative_to((data / "videos").resolve()):
            raise ValueError("Expected a file inside the project video directory")
        if target.exists():
            check_file(target, row["sha256"])
        else:
            missing.append((repo, target, row, offset))
    size = sum(row["bytes"] for _, _, row, _ in missing)
    print(f"Training range {selection}, {len(missing)} missing videos ({size / 1e6:.1f} MB)", flush=True)
    if not dry_run:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(lambda item: fetch_member(*item), missing))
        print("All selected training videos verified.")
    return 0
