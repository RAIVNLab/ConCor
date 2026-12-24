#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Train ConCor-1 or ConCor-2.

    # one GPU
    python train.py --model concor2 --config configs/concor2/train_0.8b.yaml

    # eight GPUs
    torchrun --nproc-per-node 8 train.py --model concor2 --config configs/concor2/train_0.8b.yaml

    # override any setting of the YAML file
    python train.py --model concor1 --config configs/concor1/train.yaml optim.max_steps=1000

A run resumes automatically from the newest complete checkpoint in `run.output_dir`.
"""

from __future__ import annotations

import argparse
import os

# Allocator hints that must be set before NumPy and Arrow are imported: on hosts that compact
# transparent huge pages on demand, large array and table allocations can otherwise stall
# data-loader workers for seconds. They do not change any value.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import logging  # noqa: E402

from concor.engine.distributed import init_distributed, shutdown_distributed  # noqa: E402
from concor.engine.settings import load_train_settings  # noqa: E402
from concor.engine.trainer import Trainer  # noqa: E402

DEFAULT_CONFIGS = {
    "concor1": "configs/concor1/train.yaml",
    "concor2": "configs/concor2/train_0.8b.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(DEFAULT_CONFIGS), required=True, help="model family to train")
    parser.add_argument("--config", default=None, help="training YAML file (default: the model's standard recipe)")
    parser.add_argument("overrides", nargs="*", help="settings to override, as section.key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_train_settings(args.config or DEFAULT_CONFIGS[args.model], args.overrides)
    if settings.model.name != args.model:
        raise SystemExit(
            f"--model {args.model} does not match model.name={settings.model.name!r} in the config file; "
            "each model has its own training recipes under configs/."
        )
    context = init_distributed()
    # Progress is logged by the main process; the other processes report warnings and errors only.
    logging.basicConfig(
        level=logging.INFO if context.is_main else logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    Trainer(settings, context).train()
    shutdown_distributed(context)


if __name__ == "__main__":
    main()
