# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Ground truth of the action bridge tokens.

An annotated action is a dict

    {"text_spans": [(start, end), ...],      character spans in the text, end exclusive
     "frame_spans": [(first, last), ...]}    inclusive positions in the clip's frame list;
                                             several spans = the action stops and resumes

The model sees the sampled frames only, so every temporal label lives on the sampled-frame
axis `t = 0 .. T - 1`: a sampled frame is positive for an action iff its position in the
frame list lies inside one of the action's frame spans.

Actions become *units*, one per action bridge token (`ACTION_TOKEN_UNITS`):

* `action`: one unit per action; its temporal mask is the union of all its segments.
* `segment`: one unit per maximal run of consecutive positive sampled frames; the
  segments of one action share its text spans.

The action bridge tokens form a multi-scale temporal layout: level `k` has `k` positions
and position `j` covers `[j / k, (j + 1) / k)` of the clip, with one or more tokens (copies)
per position. `vlm_grounding.data.concor.assignment` matches units to tokens on this layout.
"""

from __future__ import annotations

from typing import List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from vlm_grounding.models.shared.hf.configuration_concor import ACTION_TOKEN_UNITS

# ── token layout ──────────────────────────────────────────────────────────────


def _resolve_level_copies(levels: Sequence[int], copies: Optional[Sequence[int]]) -> List[int]:
    """Tokens per position of every level (`None` = one token per position)."""
    levels = list(levels)
    if copies is None:
        return [1] * len(levels)
    copies = [int(count) for count in copies]
    if len(copies) != len(levels) or any(count < 1 for count in copies):
        raise ValueError(f"action_level_copies {copies} must give one count >= 1 per level {levels}")
    return copies


def action_token_intervals(levels: Sequence[int], copies: Optional[Sequence[int]] = None) -> np.ndarray:
    """Normalized time interval `[start, end)` of every action token, in token order.

    Tokens are ordered by level (in the given order), then by position, with the copies
    of one position next to each other.

    Returns:
        `(num_action_tokens, 2)` float64.
    """
    intervals = []
    for level, count in zip(levels, _resolve_level_copies(levels, copies)):
        level = int(level)
        for position in range(level):
            for _ in range(count):
                intervals.append((position / level, (position + 1) / level))
    return np.asarray(intervals, dtype=np.float64).reshape(-1, 2)


def action_token_positions(levels: Sequence[int], copies: Optional[Sequence[int]] = None) -> np.ndarray:
    """Index of the level position of every action token.

    Tokens with the same index are the copies of one position.

    Returns:
        `(num_action_tokens,)` int64.
    """
    positions = []
    position_index = 0
    for level, count in zip(levels, _resolve_level_copies(levels, copies)):
        for _ in range(int(level)):
            positions.extend([position_index] * count)
            position_index += 1
    return np.asarray(positions, dtype=np.int64)


# ── temporal labels ───────────────────────────────────────────────────────────


def build_action_temporal_labels(actions: Sequence[dict], frame_positions: Sequence[int]) -> np.ndarray:
    """Which sampled frames show each action.

    Args:
        actions: annotated actions (see the module docstring).
        frame_positions: `(T,)` positions of the sampled frames in the frame list.

    Returns:
        `(num_actions, T)` float32 of 0 / 1. An action without frame spans gets a zero row.
    """
    positions = np.asarray(frame_positions, dtype=np.int64)
    labels = np.zeros((len(actions), len(positions)), dtype=np.float32)
    if len(actions) == 0 or len(positions) == 0:
        return labels
    for index, action in enumerate(actions):
        for span in action.get("frame_spans") or []:
            first, last = int(span[0]), int(span[1])
            if last < first:
                continue
            labels[index, (positions >= first) & (positions <= last)] = 1.0
    return labels


def split_into_segments(temporal_labels: np.ndarray) -> List[Tuple[int, int, int]]:
    """Maximal runs of consecutive positive frames of every row.

    Returns:
        `[(row, first, last)]` with `last` inclusive, ordered by row and then by `first`.
    """
    segments = []
    positive = np.asarray(temporal_labels) > 0.5
    for row_index in range(positive.shape[0]):
        row = positive[row_index]
        num_frames = len(row)
        frame = 0
        while frame < num_frames:
            if row[frame]:
                first = frame
                while frame + 1 < num_frames and row[frame + 1]:
                    frame += 1
                segments.append((row_index, first, frame))
            frame += 1
    return segments


# ── units ─────────────────────────────────────────────────────────────────────


class ActionUnits(NamedTuple):
    """Ground-truth units of the action tokens, ordered by first frame and then by action.

    Attributes:
        temporal_labels: `(num_units, T)` float32 of 0 / 1 over the sampled frames.
        action_indices: `(num_units,)` int64 index of the annotated action of every unit.
        first_frames: `(num_units,)` int64 first positive sampled frame of every unit.
        text_spans: per unit, the character spans `[start, end]` (end exclusive) of its action.
    """

    temporal_labels: np.ndarray
    action_indices: np.ndarray
    first_frames: np.ndarray
    text_spans: List[List[List[int]]]

    def select(self, rows: np.ndarray) -> "ActionUnits":
        """The units at `rows`, in that order."""
        return ActionUnits(
            self.temporal_labels[rows],
            self.action_indices[rows],
            self.first_frames[rows],
            [self.text_spans[int(row)] for row in rows],
        )


def build_action_units(
    actions: Sequence[dict], frame_positions: Sequence[int], token_unit: str = "action"
) -> ActionUnits:
    """Turn the annotated actions of a sample into units on the sampled frames.

    An action that is positive on no sampled frame yields no unit.

    Args:
        actions: annotated actions (see the module docstring).
        frame_positions: `(T,)` positions of the sampled frames in the frame list.
        token_unit: `"action"` or `"segment"` (`ACTION_TOKEN_UNITS`).
    """
    if token_unit not in ACTION_TOKEN_UNITS:
        raise ValueError(f"token_unit must be one of {ACTION_TOKEN_UNITS}, got {token_unit!r}")
    action_labels = build_action_temporal_labels(actions, frame_positions)
    num_frames = action_labels.shape[1]

    rows, action_indices, first_frames = [], [], []
    if token_unit == "action":
        for action_index in np.flatnonzero(action_labels.sum(axis=1) > 0):
            rows.append(action_labels[action_index])
            action_indices.append(int(action_index))
            first_frames.append(int(np.flatnonzero(action_labels[action_index] > 0)[0]))
    else:
        for action_index, first, last in split_into_segments(action_labels):
            row = np.zeros(num_frames, dtype=np.float32)
            row[first : last + 1] = 1.0
            rows.append(row)
            action_indices.append(int(action_index))
            first_frames.append(first)

    if not rows:
        empty = np.zeros((0,), dtype=np.int64)
        return ActionUnits(np.zeros((0, num_frames), dtype=np.float32), empty, empty.copy(), [])
    units = ActionUnits(
        np.stack(rows).astype(np.float32),
        np.asarray(action_indices, dtype=np.int64),
        np.asarray(first_frames, dtype=np.int64),
        [
            [[int(start), int(end)] for start, end in (actions[index].get("text_spans") or [])]
            for index in action_indices
        ],
    )
    # Primary key: first frame; secondary key: action index.
    return units.select(np.lexsort((units.action_indices, units.first_frames)))


__all__ = [
    "ActionUnits",
    "action_token_intervals",
    "action_token_positions",
    "build_action_temporal_labels",
    "build_action_units",
    "split_into_segments",
]
