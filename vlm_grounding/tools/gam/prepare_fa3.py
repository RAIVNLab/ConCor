#!/usr/bin/env python3
"""Check or stage the ConCor-2 FlashAttention-3 build used by GAM.

Run this once, outside torchrun. By default it only checks the local files.
The optional download retrieves the build for this PyTorch/CUDA ABI at the
ConCor-2 release revision. GAM never downloads extensions in a worker.
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from vlm_grounding.models.gam.vtg import flash_backend as backend


def prepare(download=False):
    variant = backend.fa3_variant()
    if download:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=backend.FA3_REPO,
            revision=backend.FA3_REVISION,
            allow_patterns=[f"build/{variant}/*"],
            local_dir=backend.fa3_snapshot() if os.environ.get("VTG_FA3_KERNEL_DIR") else None,
        )
    function, path = backend._load_fa3()
    packed = backend.load_varlen_fa3()
    if not callable(function) or not callable(packed):
        raise RuntimeError("The selected FA3 build must provide both regular and variable-length attention")
    return {
        "kernel": backend.FA3_REPO,
        "pinned_revision": backend.FA3_REVISION,
        "loaded_from": path,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "interfaces": ["flash_attn_func", "flash_attn_varlen_func"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="download the pinned build from Hugging Face first")
    args = parser.parse_args()
    try:
        info = prepare(args.download)
    except (OSError, RuntimeError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
