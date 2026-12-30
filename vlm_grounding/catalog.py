"""Train, evaluate or predict with a registered grounding model."""

from __future__ import annotations

import argparse
import os
from functools import partial

from vlm_grounding.engine import cli
from vlm_grounding.engine.registry import RECIPES, Registry
from vlm_grounding.models import concor, concor2, gam

registry = Registry(
    concor.plugin,
    concor2.plugin,
    gam.plugin,
    default=concor2.plugin.name,
)
TRAIN_CONFIGS = registry.configs("train")
EVAL_CONFIGS = registry.configs("evaluate")
PREDICT_CONFIGS = registry.configs("predict")
load_train_settings = partial(registry.load, "train")
load_eval_settings = partial(registry.load, "evaluate")
load_predict_settings = partial(registry.load, "predict")
parse_recipe = partial(cli.parse_recipe, registry)


def run(operation, description=None, argv=None):
    # Set allocator hints before importing NumPy or Arrow in model workers.
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
    return cli.run(registry, operation, description, argv)


def main(argv=None):
    """Shared entry point for vlm-grounding and python -m vlm_grounding."""
    parser = argparse.ArgumentParser(
        prog="vlm-grounding",
        description=__doc__,
        allow_abbrev=False,
        epilog="Use vlm-grounding <operation> --model <name> --help for model-specific flags.",
    )
    cli.add_catalog_options(parser, registry)
    parser.add_argument("operation", nargs="?", choices=tuple(RECIPES))
    parser.add_argument("options", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.list and args.options:
        parser.error("place --list and its filters together after the operation")
    if cli.handle_listing(parser, registry, args.operation, args):
        return
    if not args.operation:
        parser.error("choose an operation or use --list")
    if args.model or args.variant:
        parser.error("place --model and --variant after the operation")
    run(args.operation, argv=args.options)
