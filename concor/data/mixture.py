# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training mixtures: which datasets a model trains on and how often each one is drawn.

A mixture is a YAML file. Datasets are organized in *groups*. A group has a weight, and
every dataset of a group has a sampling rate:

    groups:
      coco:                                  # group name
        weight: 0.2                          # the weights of all groups are normalized together
        datasets:
          coco/vocabulary: 0.2               # dataset name: sampling rate
          coco/vocabulary/collage: 0.8
      coconut_pancap:
        weight: 0.15
        datasets:
          coconut_pancap:                    # empty = sampling rate 1
      sa1b:
        weight: 0.05
        datasets:
          sa1b/present: {sampling_rate: 0.5, max_examples: 1000}    # max_examples keeps the first rows only

Inside a group a dataset with `n` examples weighs `sampling_rate * sqrt(n)`. These weights
are normalized within the group and multiplied by the group weight, and the results are
normalized over all groups (`sampling_probabilities`).

A file can also combine parts with fixed shares, each with its own groups:

    parts:
      image:
        share: 0.5               # the group weights of a part are rescaled to sum to its share
        groups:
          coco:
            weight: 0.2
            datasets:
              coco/vocabulary: 1.0
      video:
        share: 0.5
        groups:
          vicas:
            weight: 1.0
            datasets:
              vicas:

Groups and datasets are drawn in file order: reordering them changes the training stream
even when the probabilities stay the same. A repeated key, an unknown key and a group name
that is used twice are errors. Write small numbers with a dot (`1.0e-5`), because YAML
reads `1e-5` as text.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import yaml


@dataclass
class DatasetEntry:
    """One dataset of a mixture group.

    Attributes:
        name: dataset name.
        sampling_rate: multiplies `sqrt(number of examples)`; `None` = 1.
        max_examples: keep only the first rows of the dataset; `None` = all.
    """

    name: str
    sampling_rate: Optional[float] = None
    max_examples: Optional[int] = None


@dataclass
class MixtureGroup:
    """Datasets that share one sampling weight."""

    name: str
    datasets: List[DatasetEntry]
    weight: float


class UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects a repeated key instead of silently keeping the last value."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


# ── parsing ───────────────────────────────────────────────────────────────────


def _mapping(spec, where: str) -> dict:
    if not isinstance(spec, dict):
        raise ValueError(f"{where}: expected a mapping, got {spec!r}")
    return spec


def _check_keys(spec, allowed: Sequence[str], where: str) -> None:
    unknown = set(_mapping(spec, where)) - set(allowed)
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {sorted(unknown)}; allowed: {list(allowed)}")


def _number(value, where: str):
    # A bool is an int in Python, and YAML reads `1e-5` (no dot) as a string.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        hint = " (YAML reads 1e-5 as text: write 1.0e-5)" if isinstance(value, str) else ""
        raise ValueError(f"{where}: expected a non-negative number, got {value!r}{hint}")
    return value


def _parse_entry(name: str, value, where: str) -> DatasetEntry:
    if value is None:
        return DatasetEntry(name)
    if not isinstance(value, dict):
        return DatasetEntry(name, sampling_rate=_number(value, where))
    _check_keys(value, ("sampling_rate", "max_examples"), where)
    rate = value.get("sampling_rate")
    max_examples = value.get("max_examples")
    if max_examples is not None and (
        isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples <= 0
    ):
        raise ValueError(f"{where}.max_examples: expected a positive integer, got {max_examples!r}")
    return DatasetEntry(
        name,
        sampling_rate=None if rate is None else _number(rate, f"{where}.sampling_rate"),
        max_examples=max_examples,
    )


def _parse_datasets(spec, where: str) -> List[DatasetEntry]:
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"{where}: expected a non-empty mapping of dataset name -> sampling rate")
    return [_parse_entry(name, value, f"{where}.{name}") for name, value in spec.items()]


def _parse_group(name: str, spec, where: str) -> MixtureGroup:
    _check_keys(spec, ("weight", "datasets"), where)
    if "weight" not in spec:
        raise ValueError(f"{where}: missing 'weight'")
    return MixtureGroup(
        name=name,
        datasets=_parse_datasets(spec.get("datasets"), f"{where}.datasets"),
        weight=_number(spec["weight"], f"{where}.weight"),
    )


def _parse_groups(spec, where: str) -> List[MixtureGroup]:
    groups = _mapping(spec, where)
    if not groups:
        raise ValueError(f"{where}: no groups")
    return [_parse_group(name, group, f"{where}.{name}") for name, group in groups.items()]


def load_mixture(path: Union[str, os.PathLike]) -> List[MixtureGroup]:
    """Read a mixture file.

    Returns:
        The groups of the mixture in sampling order.
    """
    path = os.fspath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Mixture file not found: {path}")
    with open(path) as handle:
        spec = yaml.load(handle, Loader=UniqueKeyLoader)
    where = os.path.basename(path)

    if isinstance(spec, dict) and "parts" in spec:
        # The group weights of every part are rescaled to sum to the share of the part.
        _check_keys(spec, ("parts",), where)
        groups = []
        for part_name, part in _mapping(spec["parts"], f"{where}.parts").items():
            part_where = f"{where}.parts.{part_name}"
            _check_keys(part, ("share", "groups"), part_where)
            share = _number(part.get("share"), f"{part_where}.share")
            part_groups = _parse_groups(part.get("groups"), f"{part_where}.groups")
            total = sum(group.weight for group in part_groups)
            if total <= 0:
                raise ValueError(f"{part_where}: group weights sum to 0")
            groups += [
                MixtureGroup(name=group.name, datasets=group.datasets, weight=share * group.weight / total)
                for group in part_groups
            ]
    else:
        _check_keys(spec, ("groups",), where)
        groups = _parse_groups(spec.get("groups"), f"{where}.groups")

    names = [group.name for group in groups]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{where}: group name(s) used more than once: {duplicates}")
    return groups


# ── sampling probabilities ────────────────────────────────────────────────────


def mixture_dataset_names(groups: Sequence[MixtureGroup]) -> List[str]:
    """Names of the dataset entries of a mixture, in file order (a name can repeat)."""
    return [entry.name for group in groups for entry in group.datasets]


def sampling_probabilities(groups: Sequence[MixtureGroup], sizes: Sequence[int]) -> List[Optional[float]]:
    """Probability of drawing each dataset entry of a mixture.

    Args:
        groups: the mixture.
        sizes: number of examples of every dataset entry in file order (the order of
            `mixture_dataset_names`), after `max_examples` has been applied.

    Returns:
        One probability per entry, in the same order. The entries of a group whose
        datasets all weigh zero get `None`: such a group is not part of the training stream.
    """
    sizes = list(sizes)
    num_entries = len(mixture_dataset_names(groups))
    if len(sizes) != num_entries:
        raise ValueError(f"Got {len(sizes)} sizes for {num_entries} dataset entries.")
    rates: List[Optional[float]] = []
    position = 0
    for group in groups:
        group_rates = []
        for entry in group.datasets:
            size = sizes[position]
            position += 1
            group_rates.append(
                math.sqrt(size) if entry.sampling_rate is None else entry.sampling_rate * math.sqrt(size)
            )
        group_total = sum(group_rates)
        if group_total == 0:
            rates.extend([None] * len(group_rates))
            continue
        rates.extend(group.weight * (rate / group_total) for rate in group_rates)

    total = sum(rate for rate in rates if rate is not None)
    if total <= 0:
        raise ValueError("The mixture has no dataset with a positive sampling weight.")
    return [None if rate is None else rate / total for rate in rates]


__all__ = [
    "DatasetEntry",
    "MixtureGroup",
    "UniqueKeyLoader",
    "load_mixture",
    "mixture_dataset_names",
    "sampling_probabilities",
]
