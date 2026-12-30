#!/usr/bin/env python3
"""Download the base model, the checkpoints and the datasets from the Hugging Face Hub.

    python -m vlm_grounding.tools.gam.download base-model                 # Qwen/Qwen3.5-0.8B  -> pretrained_model
    python -m vlm_grounding.tools.gam.download checkpoints [--epochs 3]   # checkpoint_epoch{N}.pt -> checkpoints/
    python -m vlm_grounding.tools.gam.download eval [--datasets omtg_bench ...]        # evaluation sets -> data_root
    python -m vlm_grounding.tools.gam.download train [--folders videos/soccer_gmr ...] # training set    -> data_root
    python -m vlm_grounding.tools.gam.download train --train-range 0 256  # benchmark subset from the pinned release

``pretrained_model`` and ``data_root`` are read from configs/data/gam.yaml.  The checkpoint repository is
private and the dataset repositories are gated: log in first (``hf auth login``) or set HF_TOKEN.

The dataset repositories hold annotations, frame-sampling plans, the list of every video and the
videos: single files in the evaluation repository, ~10 GB tar shards in the training repository.
vlm_grounding.tools.gam.fetch_videos downloads them (shards go to ``<data_root>/_archives``, ``--archives`` to change),
writes the videos to ``<data_root>/videos`` and checks byte size and fingerprint of every video.
Videos a repository does not store are taken from the public source datasets on the Hub.
``--dry-run`` shows what would be downloaded.

Sizes: base model 1.7 GB, one checkpoint 5.4 GB, evaluation sets 140 GB of videos (7,911 files),
training set 1.19 TB of videos (102,060 files in 127 shards).  ``--delete-archives`` removes each
shard after it was read.  A download can be interrupted and started again.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
from huggingface_hub import snapshot_download  # noqa: E402

from vlm_grounding.data.gam.manifest import DEFAULT_PATHS, load_paths
from vlm_grounding.evaluation.gam import EVAL_SCOPES
from vlm_grounding.tools.gam import fetch_videos

BASE_MODEL = "Qwen/Qwen3.5-0.8B"
CHECKPOINTS = "King477/GAM_0.8B_high"
EVAL_DATA = "King477/GAM_eval_dataset"
TRAIN_DATA = "King477/GAM_train_dataset"


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["base-model", "checkpoints", "eval", "train"])
    parser.add_argument("--paths", default=DEFAULT_PATHS)
    parser.add_argument("--epochs", type=int, nargs="+", default=[1, 2, 3], help="checkpoints: which epochs")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--datasets", nargs="+", help="eval: only these evaluation sets")
    parser.add_argument("--folders", nargs="+", help="train: only these video folders (e.g. videos/omtg56k/sft)")
    parser.add_argument("--train-range", nargs=2, type=int, metavar=("START", "STOP"),
                        help="train: fetch a benchmark range sorted by (T, object ID), stop excluded")
    parser.add_argument(
        "--archives", help="eval/train: folder for shards and source archives (default: <data_root>/_archives)"
    )
    parser.add_argument(
        "--delete-archives", action="store_true", help="eval/train: remove each shard or archive after it was read"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="eval/train: only show what is missing and what would be downloaded"
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.train_range is not None and (
        args.what != "train" or args.folders or args.datasets or args.archives or args.delete_archives
        or not 0 <= args.train_range[0] < args.train_range[1]
    ):
        parser.error("--train-range requires train and 0 <= START < STOP, without folder or archive options")
    if args.what == "checkpoints":
        target = Path(args.checkpoint_dir)
        files = [f"checkpoint_epoch{epoch}.pt" for epoch in args.epochs] + ["training_config.json", "README.md"]
        snapshot_download(CHECKPOINTS, repo_type="model", local_dir=str(target), allow_patterns=files)
        log("checkpoints:", target)
        return 0
    paths = load_paths(args.paths)
    if args.what == "base-model":
        snapshot_download(BASE_MODEL, local_dir=paths["pretrained_model"])
        log("base model:", paths["pretrained_model"])
        return 0
    data = Path(paths["data_root"])
    data.mkdir(parents=True, exist_ok=True)
    if args.train_range is not None:
        from vlm_grounding.tools.gam.training_subset import download_subset
        return download_subset(TRAIN_DATA, data, args.train_range, args.workers, args.dry_run)
    repo, name = (EVAL_DATA, "eval") if args.what == "eval" else (TRAIN_DATA, "train")
    if args.datasets:
        assert args.what == "eval" and set(args.datasets) <= set(EVAL_SCOPES), f"evaluation sets: {EVAL_SCOPES}"
    # annotations, mappings, objects, index, video list (everything except the videos themselves)
    snapshot_download(
        repo,
        repo_type="dataset",
        local_dir=str(data),
        ignore_patterns=["videos/*", "video_shards/*", "README.md", "download.sh"],
    )
    command = [
        "--data-root",
        str(data),
        "--repo",
        repo,
        "--lists",
        f"{name}_videos.jsonl",
        "--workers",
        str(args.workers),
    ]
    if args.datasets:
        command += ["--scopes", *args.datasets]
    if args.folders:
        command += ["--folders", *args.folders]
    if args.archives:
        command += ["--archives", args.archives]
    if args.delete_archives:
        command += ["--delete-archives"]
    if args.dry_run:
        command += ["--dry-run"]
    sys.argv = ["fetch_videos.py", *command]
    return fetch_videos.main()


if __name__ == "__main__":
    sys.exit(main())
