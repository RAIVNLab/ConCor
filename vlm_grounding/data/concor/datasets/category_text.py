# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Text of category-list samples.

A sample annotated with one category name per instance becomes a grounding sample by
writing a list of category names as its text, for example `"person . frisbee . dog"`. Every
instance then corresponds to the span of its category name. Which categories the text lists
is the *text mode* of a dataset:

    present      the categories of the sample, in order of first appearance
    vocabulary   every category of the dataset, shuffled for each sample
    pos_neg      a random subset of the sample's categories plus random absent ones, shuffled

Evaluation lists the vocabulary in alphabetical order (`sorted_vocabulary_text`).

Every builder returns the text and the character span `(start, end)` of each listed
category, end exclusive. All randomness comes from the `numpy.random.RandomState` of the
sample. The number and the order of the draws are part of a dataset's definition: a builder
that draws differently changes every later random choice of the sample.
"""

from __future__ import annotations

import bisect
import itertools
import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Separators between two category names and their probabilities. A single separator is in
# use; `join_categories` still draws one per gap when it is given a generator.
SEPARATORS: List[str] = [" . "]
SEPARATOR_PROBABILITIES: List[float] = [1.0]

NEGATIVE_COUNT_RULES = ("balanced", "large_vocabulary")

CategorySpans = Dict[str, Tuple[int, int]]


def first_appearance(names: Iterable[str]) -> List[str]:
    """The distinct names in the order in which they first appear."""
    return list(dict.fromkeys(names))


def join_categories(
    categories: Sequence[str], rng: Optional[np.random.RandomState] = None
) -> Tuple[str, CategorySpans]:
    """Join category names with a separator.

    Without `rng` every gap gets the first of `SEPARATORS`. With `rng` the separator of
    every gap is drawn from `SEPARATORS`, which consumes one draw of `rng` per gap.

    Returns:
        `(text, spans)` with `spans[category] = (start, end)` into `text`.
    """
    spans: CategorySpans = {}
    parts: List[str] = []
    position = 0
    for index, category in enumerate(categories):
        if index > 0:
            if rng is None:
                separator = SEPARATORS[0]
            else:
                separator = str(rng.choice(SEPARATORS, p=SEPARATOR_PROBABILITIES))
            parts.append(separator)
            position += len(separator)
        spans[category] = (position, position + len(category))
        parts.append(category)
        position += len(category)
    return "".join(parts), spans


def present_text(names: Iterable[str], rng: Optional[np.random.RandomState] = None) -> Tuple[str, CategorySpans]:
    """The distinct category names of a sample in order of first appearance.

    Args:
        names: category name of every instance, in the order of the instances.
        rng: when given, the separators are drawn from it (see `join_categories`).

    Returns:
        `(text, spans)` as `join_categories`.
    """
    return join_categories(first_appearance(names), rng)


def vocabulary_text(vocabulary: Sequence[str], rng: np.random.RandomState) -> Tuple[str, CategorySpans]:
    """The whole vocabulary in random order (one shuffle, then one draw per gap).

    Returns:
        `(text, spans)` as `join_categories`.
    """
    shuffled = list(vocabulary)
    rng.shuffle(shuffled)
    return join_categories(shuffled, rng)


def sorted_vocabulary_text(vocabulary: Iterable[str]) -> Tuple[str, CategorySpans]:
    """The whole vocabulary in alphabetical order: the text of evaluation samples.

    Returns:
        `(text, spans)` as `join_categories`.
    """
    return join_categories(sorted(vocabulary))


def pos_neg_text(
    present: Sequence[str],
    vocabulary: Sequence[str],
    rng: np.random.RandomState,
    negative_count: str = "balanced",
) -> Tuple[str, CategorySpans, List[str]]:
    """A random subset of the present categories mixed with random absent ones.

    With `P` present and `A` absent categories, the text lists `k` positives, `k` uniform in
    `[1, P]`, and `m` negatives drawn without replacement from the absent categories:

        balanced           `m` uniform in `[0, min(P, A)]`
        large_vocabulary   `m` uniform in `[P, A // 3 - 1]` (many more negatives than
                           positives; requires `P < A // 3`)

    The selected categories are shuffled together and joined without separator draws.

    Args:
        present: categories of the sample, without repetition, in the order that the
            dataset defines (the draw of the positives depends on it).
        vocabulary: all categories of the dataset; the absent ones keep its order.
        negative_count: `"balanced"` or `"large_vocabulary"`.

    Returns:
        `(text, spans, positives)`: `spans` as `join_categories`, `positives` the selected
        present categories. Instances of other categories are not part of the sample.
    """
    if negative_count not in NEGATIVE_COUNT_RULES:
        raise ValueError(f"negative_count must be one of {NEGATIVE_COUNT_RULES}, got {negative_count!r}.")
    present = list(present)
    present_set = set(present)
    num_present = len(present)

    num_positives = int(rng.randint(1, num_present + 1))
    positives = [str(name) for name in rng.choice(present, size=num_positives, replace=False)]

    absent = [category for category in vocabulary if category not in present_set]
    if negative_count == "balanced":
        num_negatives = int(rng.randint(0, min(num_present, len(absent)) + 1))
    else:
        num_negatives = int(rng.randint(num_present, len(absent) // 3))
    negatives = (
        [str(name) for name in rng.choice(absent, size=num_negatives, replace=False)] if num_negatives > 0 else []
    )

    listed = positives + negatives
    rng.shuffle(listed)
    text, spans = join_categories(listed)
    return text, spans, positives


# ── mirrored samples ──────────────────────────────────────────────────────────

# "left" / "right" as a direction word. "right side up" and "right angle" are not directions.
_LEFT_RIGHT_WORD = re.compile(r"\b(left|right)\b(?![\s-]+(?:side[\s-]+up|angle[sd]?)\b)", re.IGNORECASE)


def _swap_left_right_word(word: str) -> str:
    swapped = "right" if word.lower() == "left" else "left"
    if word.isupper():
        return swapped.upper()
    if word[0].isupper():
        return swapped.capitalize()
    return swapped


def mirror_left_right(text: str) -> Tuple[str, Callable[[int], int]]:
    """Swap the words "left" and "right" in `text`, keeping their case.

    A text that names a side ("left shoe", "arrow pointing right") stays true of a
    horizontally flipped sample after the swap.

    Returns:
        `(mirrored_text, shift)`. `shift(position)` maps a character position of `text`
        that is not inside a swapped word (such as the boundary of a category span) to the
        same position in `mirrored_text`.
    """
    match_ends: List[int] = []
    length_changes: List[int] = []

    def swap(match: re.Match) -> str:
        swapped = _swap_left_right_word(match.group(0))
        match_ends.append(match.end())
        length_changes.append(len(swapped) - len(match.group(0)))
        return swapped

    mirrored_text = _LEFT_RIGHT_WORD.sub(swap, text)
    offsets = [0] + list(itertools.accumulate(length_changes))

    def shift(position: int) -> int:
        return position + offsets[bisect.bisect_right(match_ends, position)]

    return mirrored_text, shift


__all__ = [
    "NEGATIVE_COUNT_RULES",
    "SEPARATORS",
    "SEPARATOR_PROBABILITIES",
    "first_appearance",
    "join_categories",
    "mirror_left_right",
    "pos_neg_text",
    "present_text",
    "sorted_vocabulary_text",
    "vocabulary_text",
]
