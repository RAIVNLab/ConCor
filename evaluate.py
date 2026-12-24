#!/usr/bin/env python3
# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
r"""Evaluate a ConCor-1 or ConCor-2 checkpoint on the correspondence benchmarks.

    python evaluate.py --model concor2 --config configs/concor2/eval_0.8b.yaml --checkpoint UWGZQ/ConCor-2-0.8B
    python evaluate.py --model concor1 --config configs/concor1/eval.yaml --checkpoint UWGZQ/ConCor-1

    # a checkpoint of your own run, two benchmarks, four GPUs
    torchrun --nproc-per-node 4 evaluate.py --model concor2 --config configs/concor2/eval_0.8b.yaml \
        --checkpoint outputs/concor2_0.8b/step40000 --datasets vicas coco/vocabulary

The evaluation file lists the benchmarks and the inference thresholds; any of its settings
can be overridden as `section.key=value` (e.g. `image.score_threshold=0.05`). Results are
written to `output_dir`: `metrics.json` per benchmark and `summary.md`.
"""

from __future__ import annotations

import argparse
import os

# See train.py: allocator hints that must be set before NumPy and Arrow are imported.
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import logging  # noqa: E402

from concor.engine.distributed import init_distributed, shutdown_distributed  # noqa: E402
from concor.engine.evaluation import Evaluation  # noqa: E402
from concor.engine.settings import load_eval_settings  # noqa: E402

DEFAULT_CONFIGS = {
    "concor1": "configs/concor1/eval.yaml",
    "concor2": "configs/concor2/eval_0.8b.yaml",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(DEFAULT_CONFIGS), required=True, help="model family to evaluate")
    parser.add_argument("--config", default=None, help="evaluation YAML file (default: the model's standard file)")
    parser.add_argument("--checkpoint", default=None, help="Hub id or checkpoint folder (default: model.checkpoint)")
    parser.add_argument("--datasets", nargs="+", default=None, help="evaluate only these benchmarks of the file")
    parser.add_argument("--output_dir", default=None, help="where to write the results (default: output_dir)")
    parser.add_argument("overrides", nargs="*", help="settings to override, as section.key=value")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = load_eval_settings(args.config or DEFAULT_CONFIGS[args.model], args.overrides)
    if settings.model.name != args.model:
        raise SystemExit(
            f"--model {args.model} does not match model.name={settings.model.name!r} in the config file; "
            "each model has its own evaluation files under configs/."
        )
    if args.checkpoint is not None:
        settings.model.checkpoint = args.checkpoint
    if args.output_dir is not None:
        settings.output_dir = args.output_dir
    context = init_distributed()
    # Progress is logged by the main process; the other processes report warnings and errors only.
    logging.basicConfig(
        level=logging.INFO if context.is_main else logging.WARNING, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    Evaluation(settings, context).run(only=args.datasets)
    shutdown_distributed(context)


if __name__ == "__main__":
    main()
