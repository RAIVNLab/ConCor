# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Parse YAML, apply dotted overrides and validate a plugin's settings dataclass."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional, Type, TypeVar

import yaml

T = TypeVar("T")


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects a repeated key instead of keeping the last value."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_yaml(path: str) -> Any:
    with open(path, encoding="utf-8") as handle:
        return yaml.load(handle, Loader=_UniqueKeyLoader)


def from_dict(cls: Type[T], values: Optional[dict], where: str) -> T:
    """Build a settings dataclass from a mapping, recursing into nested dataclasses."""
    if values is None:
        values = {}
    if not isinstance(values, dict):
        raise ValueError(f"{where}: expected a mapping, got {values!r}")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known), key=str)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(known)}")
    kwargs = {}
    for name, value in values.items():
        default_factory = known[name].default_factory
        nested = default_factory() if default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(nested):
            if not isinstance(value, dict):
                raise ValueError(f"{where}.{name}: expected a mapping, got {value!r}")
            kwargs[name] = from_dict(type(nested), value, f"{where}.{name}")
        else:
            kwargs[name] = value
    instance = cls(**kwargs)
    if hasattr(instance, "validate"):
        instance.validate()
    return instance


def apply_override(tree: dict, assignment: str) -> None:
    """Apply one `section.key=value` override; the value is parsed as YAML."""
    path, separator, raw_value = assignment.partition("=")
    if not separator or not path:
        raise ValueError(f"Override must look like section.key=value, got {assignment!r}")
    _set_field(tree, path, yaml.load(raw_value, Loader=_UniqueKeyLoader))


def _set_field(tree: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    node = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot override {path!r}: {key!r} is not a section")
    node[keys[-1]] = value


def apply_variant(tree: dict, selected: str | None, path: str) -> None:
    """A named preset only overrides fields within this recipe. No file inheritance."""
    default = tree.pop("variant", None)
    variants = tree.pop("variants", {})
    if not isinstance(variants, dict) or any(
        not isinstance(k, str) or not isinstance(v, dict) for k, v in variants.items()
    ):
        raise ValueError(f"{path}: variants must map names to field overrides")
    name = selected if selected is not None else default
    if name is None and not variants:
        return
    if not isinstance(name, str) or name not in variants:
        raise ValueError(f"{path}: unknown variant {name!r}, available: {list(variants)}")
    for key, value in variants[name].items():
        if not isinstance(key, str) or key in {"model", "model.name", "variant", "variants"}:
            raise ValueError(f"{path}: invalid variant override {key!r}")
        _set_field(tree, key, value)


def to_dict(settings: Any) -> dict:
    """Plain nested dict of a settings object (for logging and checkpoints)."""
    return dataclasses.asdict(settings)
