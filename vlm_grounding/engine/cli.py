"""Resolve commands, YAML and overrides once before starting any model workers."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import fields

import yaml

from vlm_grounding.engine.registry import Registry
from vlm_grounding.engine.settings import to_dict


def add_catalog_options(parser: argparse.ArgumentParser, registry: Registry) -> None:
    parser.add_argument("--list", action="store_true", help="list available commands, recipes and model variants")
    parser.add_argument("--task", choices=registry.task_families, help="filter --list by task family (discovery only)")
    parser.add_argument("--model", choices=registry.names, help="model family")
    parser.add_argument("--variant", help="recipe size (see --list)")


def handle_listing(
    parser: argparse.ArgumentParser, registry: Registry, operation: str | None, args: argparse.Namespace
) -> bool:
    """Keep discovery separate from recipe execution at both CLI entry points."""
    if not args.list:
        if args.task:
            parser.error("--task requires --list and cannot change an execution recipe")
        return False
    try:
        list_models(registry, operation, args.model, args.task, args.variant)
    except ValueError as exc:
        parser.error(str(exc))
    return True


def _split_overrides(parser, argv):
    # --datasets consumes a variable number of words. Separate assignments first,
    # preserving --flag=value syntax and the explicit --extra worker passthrough.
    # Keep single-value flag arguments verbatim, including queries like --text "a=b".
    value_flags = {flag for action in parser._actions if action.nargs is None for flag in action.option_strings}
    flags, overrides = [], []
    for i, item in enumerate(argv):
        if item == "--extra":
            flags.extend(argv[i:])
            break
        if i and argv[i - 1] in value_flags:
            flags.append(item)
        elif re.match(r"^[a-zA-Z_]\w*(?:\.\w+)*=", item):
            overrides.append(item)
        else:
            flags.append(item)
    return flags, overrides


def parse_recipe(registry: Registry, operation, description, argv=None):
    """Resolve the model first, then apply YAML, dotted assignments and finally named flags."""
    argv = list(sys.argv[1:] if argv is None else argv)

    parser = argparse.ArgumentParser(
        prog=f"vlm-grounding {operation}",
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
        argument_default=argparse.SUPPRESS,
        epilog="Override YAML settings with section.key=value. Explicit flags take precedence.",
    )
    selector = argparse.ArgumentParser(prog=parser.prog, add_help=False, allow_abbrev=False)
    selector.add_argument("--config")
    add_catalog_options(selector, registry)
    selection, rest = selector.parse_known_args(argv[: argv.index("--extra")] if "--extra" in argv else argv)
    add_catalog_options(parser, registry)
    parser.add_argument("--config", help="YAML recipe (can infer the model from model.name)")
    parser.add_argument(
        "--print-config",
        "--dry-run",
        action="store_true",
        help="print resolved settings before accessing data or GPUs",
    )
    if operation in ("evaluate", "predict"):
        parser.add_argument("--checkpoint", dest="model.checkpoint", help="override model.checkpoint")
        parser.add_argument("--output_dir", "--output-dir", help="where to write the results")
    if selection.list and (rest or selection.config or "--extra" in argv):
        parser.error("--list accepts only --model, --task and --variant filters")
    if handle_listing(parser, registry, operation, selection):
        parser.exit()
    try:
        path = registry.recipe_path(selection.config, selection.variant) if selection.config else None
        tree = registry.read(path) if path else None
        name = selection.model or (tree or {}).get("model", {}).get("name")
        if not name:
            if "--help" in argv or "-h" in argv:
                parser.print_help()
                parser.exit()
            parser.error("provide --model or a --config with model.name")
        plugin = registry.get(name)
        command = plugin.command(operation)
        if command.add_options:
            command.add_options(parser)
        flags, overrides = _split_overrides(parser, argv)
        args = parser.parse_args(flags)
        args.model = plugin.name
        args.explicit_config = path is not None
        root_options = {f.name for f in fields(command.schema)} - {"model", "config", "variant"}
        for key, value in list(vars(args).items()):
            if "." in key or key in root_options:
                overrides.append(f"{key}={json.dumps(value)}")
                delattr(args, key)
        args.config = str(path or registry.root / plugin.default_config(operation, selection.variant, overrides))
        if tree is None:
            tree = registry.read(args.config)
        args.overrides = {item.partition("=")[0] for item in overrides}
        plugin.overrides(args, overrides, operation)
        settings = registry.resolve(
            operation, tree, args.config, overrides, selected=plugin.name, variant=selection.variant
        )
        if command.check_options:
            command.check_options(settings, args)
        plugin.validate_launch(settings, operation)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    if getattr(args, "print_config", False):
        if os.environ.get("RANK", "0") == "0":
            print(yaml.safe_dump(to_dict(settings), sort_keys=False), end="")
        parser.exit()
    return args, settings


def list_models(
    registry: Registry,
    operation: str | None = None,
    model: str | None = None,
    task: str | None = None,
    variant: str | None = None,
) -> None:
    """Report exactly the operations and recipes declared by the catalog."""
    rows = []
    for plugin, op, command in registry.iter_commands(operation, model):
        names = [cap.name for cap in command.capabilities if cap.family == task]
        if task and not names:
            continue
        detail = f"  {', '.join(names)}" if task else ""
        for size in plugin.variants or (None,):
            if variant is not None and size != variant:
                continue
            flag = f"  --variant {size}" if size else ""
            rows.append(f"{plugin.name:12} {op:10} {plugin.config(op, size)}{flag}{detail}")
    if not rows:
        filters = dict(operation=operation, model=model, task=task, variant=variant)
        raise ValueError("No matching recipe for " + ", ".join(f"{k}={v}" for k, v in filters.items() if v))
    print(*rows, sep="\n")


def run(registry: Registry, operation, description, argv=None):
    args, settings = parse_recipe(registry, operation, description, argv)
    return registry.get(args.model).command(operation).run(settings, args)
