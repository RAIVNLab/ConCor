"""Bind a model's supported operations to typed recipes and lazy runtime handlers."""

from __future__ import annotations

import logging
from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from vlm_grounding.engine.resources import ROOT, resource_path
from vlm_grounding.engine.settings import apply_override, apply_variant, from_dict, read_yaml

RECIPES = {"train": "train.yaml", "evaluate": "eval.yaml", "predict": "predict.yaml"}


@dataclass(frozen=True)
class Capability:
    """A task family for discovery and the specific input/output convention it groups."""

    family: str
    name: str


@dataclass(frozen=True)
class Command:
    """One operation. Import its runtime only inside run(), after resolving settings."""

    schema: type
    run: Callable[[Any, Namespace], Any]
    add_options: Callable[[ArgumentParser], None] | None = None
    capabilities: tuple[Capability, ...] = ()
    check_options: Callable[[Any, Namespace], None] | None = None  # CLI-only flags against resolved YAML.
    checkpoint_variant: Callable[[str], str | None] | None = None


@dataclass(frozen=True)
class ModelPlugin:
    name: str
    train: Command | None = None
    evaluate: Command | None = None
    predict: Command | None = None
    aliases: tuple[str, ...] = ()
    config_dir: str | None = None
    variants: tuple[str, ...] = ()  # Ordered file suffixes. The first is the default.

    def command(self, operation: str) -> Command:
        command = getattr(self, operation) if operation in RECIPES else None
        if command is None:
            raise ValueError(f"{self.name} does not support {operation}")
        return command

    def config(self, operation: str, variant: str | None = None) -> str:
        """Select a complete recipe, including its checkpoint and task-specific thresholds."""
        self.command(operation)
        filename = RECIPES[operation]
        if variant is not None and variant not in self.variants:
            raise ValueError(f"{self.name}: unknown variant {variant!r}, available: {list(self.variants)}")
        if self.variants:
            filename = f"{Path(filename).stem}_{variant or self.variants[0]}.yaml"
        return f"configs/{self.config_dir or self.name}/{filename}"

    def default_config(self, operation: str, variant: str | None, overrides: list[str]) -> str:
        """Use the requested checkpoint's recipe unless the caller chose a size or file."""
        infer = self.command(operation).checkpoint_variant
        if variant is None and infer:
            values = {}
            for item in overrides:
                if item.partition("=")[0] in {"model", "model.checkpoint"}:
                    apply_override(values, item)
            model = values.get("model")
            if isinstance(model, dict) and model.get("checkpoint"):
                variant = infer(model["checkpoint"])
                if variant is None:
                    logging.getLogger(__name__).warning(
                        "Unknown size for %s. Using %s. Set --variant or --config to choose a different recipe.",
                        model["checkpoint"],
                        self.config(operation),
                    )
        return self.config(operation, variant)

    def legacy_recipe(self, tree: dict, path: Path) -> dict | None:
        """Optionally recognize a recipe predating the model.name field."""
        return None

    def overrides(self, args: Namespace, assignments: list[str], operation: str) -> None:
        """Normalize coupled CLI settings before validation."""

    def validate_launch(self, settings: Any, operation: str) -> None:
        """Check launch constraints before touching model or dataset files."""


class Registry:
    """Only registered operations are callable. Never import code named in YAML."""

    def __init__(self, *plugins: ModelPlugin, default: str, root: Path = ROOT):
        self.root = root
        self.plugins = plugins
        self._index = {}
        for plugin in plugins:
            if not any(getattr(plugin, op) for op in RECIPES):
                raise ValueError(f"{plugin.name} has no commands")
            for name in (plugin.name, *plugin.aliases):
                if name in self._index:
                    raise ValueError(f"Duplicate model name or alias: {name!r}")
                self._index[name] = plugin
        self.default = self.get(default)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._index)

    def iter_commands(
        self, operation: str | None = None, model: str | None = None
    ) -> Iterator[tuple[ModelPlugin, str, Command]]:
        """Iterate once per registered command, even for models with aliases or several sizes."""
        if operation is not None and operation not in RECIPES:
            raise ValueError(f"Unknown operation {operation!r}")
        plugins = (self.get(model),) if model is not None else self.plugins
        for plugin in plugins:
            for op in (operation,) if operation else RECIPES:
                if command := getattr(plugin, op):
                    yield plugin, op, command

    @property
    def task_families(self) -> list[str]:
        return sorted({cap.family for _, _, command in self.iter_commands() for cap in command.capabilities})

    def configs(self, operation: str) -> dict[str, str]:
        return {p.name: p.config(op) for p, op, _ in self.iter_commands(operation)}

    def get(self, name: str) -> ModelPlugin:
        if not isinstance(name, str) or name not in self._index:
            raise ValueError(f"Unknown model.name {name!r}, choose from {self.names}")
        return self._index[name]

    def recipe_path(self, path: str | Path, variant: str | None = None) -> Path:
        """Existing files win. Resolve earlier unsuffixed names and registered directory aliases."""
        path = resource_path(path, root=self.root)
        relative = path.relative_to(self.root) if path.is_relative_to(self.root) else path
        if not path.exists() and len(relative.parts) == 3 and relative.parts[0] == "configs":
            plugin = self._index.get(relative.parent.name)
            for operation, filename in RECIPES.items():
                if plugin and filename == relative.name:
                    return self.root / plugin.config(operation, variant)
        return path

    def read(self, path: str | Path) -> dict:
        path = self.recipe_path(path)
        tree = read_yaml(path)
        if tree is None:
            tree = {}
        if not isinstance(tree, dict) or not isinstance(tree.get("model", {}), dict):
            raise ValueError(f"{path}: expected a YAML mapping with a model section")
        if "name" not in tree.get("model", {}):
            for plugin in self.plugins:
                upgraded = plugin.legacy_recipe(tree, path)
                if upgraded is not None:
                    return upgraded
        return tree

    def resolve(self, operation: str, tree: dict, path, overrides=(), *, selected=None, variant=None):
        """Validate schema identity before and after overrides, including model aliases."""
        tree = deepcopy(tree)
        name = tree.setdefault("model", {}).get("name", selected or self.default.name)
        plugin = self.get(name)
        if selected and self.get(selected) is not plugin:
            raise ValueError(f"--model {selected} does not match model.name={name!r} in {path}")
        tree["model"]["name"] = plugin.name
        # A file-based size is selected before reading YAML. Older custom files can still use inline variants.
        if variant is not None and "variants" not in tree:
            expected = Path(plugin.config(operation, variant)).name
            if Path(path).name != expected:
                raise ValueError(f"{path} conflicts with --variant {variant}, use {expected} or omit --variant")
            variant = None
        apply_variant(tree, variant, path)
        for assignment in overrides:
            apply_override(tree, assignment)
        model = tree.get("model")
        if not isinstance(model, dict):
            raise ValueError("model must be a mapping")
        final = self.get(model.get("name"))
        command = final.command(operation)
        if command.schema is not plugin.command(operation).schema or (selected and final is not plugin):
            raise ValueError("Choose a matching recipe instead of changing the model.name schema")
        model["name"] = final.name
        if command.checkpoint_variant and model.get("checkpoint"):
            # A custom YAML owns its thresholds. Protect the size-specific bundled recipes.
            recipes = {(self.root / final.config(operation, size)).resolve(): size for size in final.variants}
            size = recipes.get(Path(path).resolve())
            expected = command.checkpoint_variant(model["checkpoint"]) if size else None
            if expected and expected != size:
                raise ValueError(
                    f"{model['checkpoint']} needs --variant {expected}, but {Path(path).name} selects {size}. "
                    f"Use {final.config(operation, expected)}."
                )
        return from_dict(command.schema, tree, str(path))

    def load(self, operation, path, overrides=(), *, variant=None):
        path = self.recipe_path(path, variant)
        return self.resolve(operation, self.read(path), path, overrides, variant=variant)
