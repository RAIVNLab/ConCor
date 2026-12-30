# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Assignment of ground-truth instances and actions to bridge tokens.

Every bridge token has a fixed place, and the ground truth is matched to the tokens before
training:

* **Object bridge tokens** form a multi-scale spatial grid. Level `s` has `s * s` tokens;
  the token at `(row, column)` owns one cell of the `s x s` partition of the frame, over
  the full duration of the clip. Instances are matched one-to-one to tokens by the
  Hungarian algorithm on the soft IoU between the instance masks and the token's cell
  (`compute_multiscale_grid_assignment`). An image is the one-frame case.
* **Action bridge tokens** form a multi-scale temporal layout (`vlm_grounding.data.concor.actions`).
  Action units are matched to tokens on the temporal IoU between the unit's frames and
  the token's interval (`compute_temporal_multiscale_assignment`), and the copies of one
  position are filled in chronological order (`order_level_copies`). The `chronological`
  alternative ignores the layout: the unit of chronological rank `r` takes token `r`
  (`compute_chronological_assignment`).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from vlm_grounding.data.concor.actions import action_token_intervals, action_token_positions

# How action units are assigned to the action bridge tokens.
ACTION_ASSIGNMENT_MODES: Tuple[str, ...] = ("temporal_multiscale", "chronological")

# `presence_iou` head: an unassigned bridge token whose cell IoU with an instance reaches
# this value also learns the head's IoU targets for that instance.
PRESENCE_IOU_CANDIDATE_THRESHOLD = 0.4

# Weight of the centroid distance, the tie-breaker of the IoU in the matching costs.
CENTROID_DISTANCE_WEIGHT = 1e-4

# ── object bridge tokens ──────────────────────────────────────────────────────


def compute_multiscale_grid_assignment(
    occupancy: np.ndarray,
    grid_levels: Sequence[int],
    grid_height: int,
    grid_width: int,
    num_frames: int = 1,
    candidate_iou_threshold: Optional[float] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Match instances to the multi-scale grid of object bridge tokens.

    The cost of giving a token to an instance is `-IoU + 1e-4 * distance`, where IoU is
    the soft IoU between the instance's occupancy and the token's cell extended over all
    frames, and `distance` is the squared distance between the instance centroid and the
    centre of that volume, in normalized space and time (a tie-breaker). Tokens are
    numbered level by level, each level in row-major order.

    Args:
        occupancy: `(num_instances, num_frames * grid_height * grid_width)` float cell
            occupancy on the grid of visual tokens, frames in order and cells row-major.
        grid_levels: grid sizes of the bridge levels, e.g. `[1, 2, 3, 4, 5, 6, 8, 15]`.
        grid_height, grid_width: size of the visual-token grid of one frame.
        num_frames: number of frames (1 for an image).
        candidate_iou_threshold: if given, also return the IoU candidates: every token
            the matching left unused whose IoU with some instance reaches the threshold.

    Returns:
        `bridge_assignment`: `(num_instances,)` int64 token of every instance; -1 for an
        instance with empty occupancy, or without a token when there are more instances
        than tokens.
        `candidates`: `(num_bridge_tokens,)` int16 with the highest-IoU instance of every
        candidate token and -1 elsewhere; `None` without `candidate_iou_threshold`.
    """
    num_instances = occupancy.shape[0]
    num_bridge_tokens = sum(level * level for level in grid_levels)

    bridge_assignment = np.full(num_instances, -1, dtype=np.int64)
    no_candidates = np.full(num_bridge_tokens, -1, dtype=np.int16)
    unmatched = (bridge_assignment, None if candidate_iou_threshold is None else no_candidates)
    if num_instances == 0:
        return unmatched

    # (num_instances, num_frames, grid_height, grid_width), non-negative
    volumes = occupancy.reshape(num_instances, num_frames, grid_height, grid_width).clip(min=0)
    footprints = volumes.sum(axis=1)

    cell_rows = np.arange(grid_height * grid_width) // grid_width
    cell_columns = np.arange(grid_height * grid_width) % grid_width

    valid_instances = []
    instance_mass = np.zeros(num_instances, dtype=np.float64)
    centroid_x = np.zeros(num_instances, dtype=np.float64)
    centroid_y = np.zeros(num_instances, dtype=np.float64)
    centroid_t = np.full(num_instances, 0.5, dtype=np.float64)
    for index in range(num_instances):
        weights = footprints[index].reshape(-1)
        mass = weights.sum()
        if mass < 1e-8:
            continue
        valid_instances.append(index)
        instance_mass[index] = mass
        centroid_x[index] = np.average(cell_columns, weights=weights) / max(grid_width - 1, 1)
        centroid_y[index] = np.average(cell_rows, weights=weights) / max(grid_height - 1, 1)
        if num_frames > 1:
            temporal_profile = volumes[index].sum(axis=(1, 2))
            centroid_t[index] = np.average(np.arange(num_frames), weights=temporal_profile) / (num_frames - 1)

    if len(valid_instances) == 0:
        return unmatched

    valid_index = np.asarray(valid_instances)
    num_valid = len(valid_instances)
    valid_volumes = volumes[valid_index]
    valid_mass = instance_mass[valid_index]
    valid_x, valid_y, valid_t = centroid_x[valid_index], centroid_y[valid_index], centroid_t[valid_index]

    iou = np.zeros((num_valid, num_bridge_tokens), dtype=np.float64)
    centroid_distance = np.zeros((num_valid, num_bridge_tokens), dtype=np.float64)

    first_token = 0
    for level in grid_levels:
        row_bounds = np.round(np.linspace(0, grid_height, level + 1)).astype(int)
        column_bounds = np.round(np.linspace(0, grid_width, level + 1)).astype(int)

        intersections = np.empty((num_valid, level * level), dtype=np.float64)
        for row, (top, bottom) in enumerate(zip(row_bounds[:-1], row_bounds[1:])):
            for column, (left, right) in enumerate(zip(column_bounds[:-1], column_bounds[1:])):
                profile = valid_volumes[:, :, top:bottom, left:right].sum(axis=(2, 3))
                if num_frames == 1:
                    intersections[:, row * level + column] = profile[:, 0]
                else:
                    intersections[:, row * level + column] = np.cumsum(profile, axis=1)[:, -1]

        tokens = slice(first_token, first_token + level * level)
        cell_volumes = np.outer(np.diff(row_bounds), np.diff(column_bounds)).ravel() * num_frames
        unions = valid_mass[:, None] + cell_volumes - intersections
        np.divide(intersections, unions, out=iou[:, tokens], where=unions > 1e-8)
        centers = (np.arange(level) + 0.5) / level
        centroid_distance[:, tokens] = (
            (valid_x[:, None] - np.tile(centers, level)) ** 2
            + (valid_y[:, None] - np.repeat(centers, level)) ** 2
            + (valid_t[:, None] - 0.5) ** 2
        )
        first_token += level * level

    cost = -iou + CENTROID_DISTANCE_WEIGHT * centroid_distance
    matched_rows, matched_tokens = linear_sum_assignment(cost)
    for row, token in zip(matched_rows, matched_tokens):
        bridge_assignment[valid_instances[row]] = token

    if candidate_iou_threshold is None:
        return bridge_assignment, None

    unused = np.ones(num_bridge_tokens, dtype=bool)
    unused[bridge_assignment[bridge_assignment >= 0]] = False
    best_row = iou.argmax(axis=0)
    best_iou = iou[best_row, np.arange(num_bridge_tokens)]
    is_candidate = unused & (best_iou >= candidate_iou_threshold)
    candidates = no_candidates.copy()
    candidates[is_candidate] = valid_index[best_row[is_candidate]]
    return bridge_assignment, candidates


def keep_assigned_instances(
    bridge_assignment: np.ndarray, candidates: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Drop the instances without a bridge token (a sample with more instances than tokens).

    Args:
        bridge_assignment: `(num_instances,)` token of every instance, -1 = none.
        candidates: `(num_bridge_tokens,)` instance of every IoU candidate token, or `None`.

    Returns:
        `kept`: rows of the instances that keep a token.
        `bridge_assignment[kept]`.
        `candidates` re-indexed to the kept rows (a candidate always points at an
        assigned instance), or `None`.
    """
    kept = np.where(bridge_assignment >= 0)[0]
    if candidates is not None:
        new_row = np.full(len(bridge_assignment), -1, dtype=np.int64)
        new_row[kept] = np.arange(len(kept))
        candidates = np.where(candidates >= 0, new_row[np.maximum(candidates, 0)], -1).astype(np.int16)
    return kept, bridge_assignment[kept], candidates


# ── action bridge tokens ──────────────────────────────────────────────────────


def temporal_iou_matrix(
    temporal_labels: np.ndarray, levels: Sequence[int], copies: Optional[Sequence[int]] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Temporal IoU and centroid distance between action units and action tokens.

    Sampled frame `t` of `T` stands for the normalized interval `[t / T, (t + 1) / T)`.

    Args:
        temporal_labels: `(num_units, T)` 0 / 1 labels over the sampled frames.
        levels, copies: temporal layout of the action tokens.

    Returns:
        `(iou, centroid_distance)`, both `(num_units, num_action_tokens)` float64.
    """
    labels = (np.asarray(temporal_labels, dtype=np.float64) > 0.5).astype(np.float64)
    num_units, num_frames = labels.shape
    intervals = action_token_intervals(levels, copies)
    num_tokens = intervals.shape[0]
    if num_units == 0 or num_frames == 0:
        return np.zeros((num_units, num_tokens)), np.zeros((num_units, num_tokens))
    frame_start = np.arange(num_frames, dtype=np.float64) / num_frames
    frame_end = (np.arange(num_frames, dtype=np.float64) + 1) / num_frames
    # overlap of every frame with every token interval: (T, num_tokens)
    overlap = np.clip(
        np.minimum(frame_end[:, None], intervals[None, :, 1]) - np.maximum(frame_start[:, None], intervals[None, :, 0]),
        0.0,
        None,
    )
    intersection = labels @ overlap
    unit_length = labels.sum(axis=1, keepdims=True) / num_frames
    token_length = (intervals[:, 1] - intervals[:, 0])[None, :]
    union = unit_length + token_length - intersection
    iou = np.where(union > 1e-12, intersection / np.maximum(union, 1e-12), 0.0)
    frame_centers = (frame_start + frame_end) / 2
    mass = labels.sum(axis=1)
    unit_centers = np.where(mass > 0, (labels @ frame_centers) / np.maximum(mass, 1e-12), 0.5)
    token_centers = intervals.mean(axis=1)
    centroid_distance = np.abs(unit_centers[:, None] - token_centers[None, :])
    return iou, centroid_distance


def compute_temporal_multiscale_assignment(
    temporal_labels: np.ndarray, levels: Sequence[int], copies: Optional[Sequence[int]] = None
) -> np.ndarray:
    """Match action units to the multi-scale temporal layout of the action tokens.

    Hungarian matching with cost `-IoU + 1e-4 * centroid distance` (`temporal_iou_matrix`).
    Which copy of a position a unit receives is arbitrary here; `order_level_copies`
    fixes it.

    Returns:
        `(num_units,)` int64 token of every unit; -1 for a unit without positive frame, or
        without a token when there are more units than tokens.
    """
    labels = np.asarray(temporal_labels)
    action_assignment = np.full(labels.shape[0], -1, dtype=np.int64)
    if labels.shape[0] == 0:
        return action_assignment
    valid = np.flatnonzero((labels > 0.5).sum(axis=1) > 0)
    if len(valid) == 0:
        return action_assignment
    iou, centroid_distance = temporal_iou_matrix(labels[valid], levels, copies)
    cost = -iou + CENTROID_DISTANCE_WEIGHT * centroid_distance
    matched_rows, matched_tokens = linear_sum_assignment(cost)
    action_assignment[valid[matched_rows]] = matched_tokens.astype(np.int64)
    return action_assignment


def order_level_copies(
    action_assignment: np.ndarray, levels: Sequence[int], copies: Optional[Sequence[int]], sort_keys: np.ndarray
) -> np.ndarray:
    """Fix which copy of a level position every matched unit takes.

    The `m` units matched to one position take its first `m` copies in ascending order of
    `sort_keys`. The copies share one interval, so the matching cost does not change.

    Args:
        action_assignment: `(num_units,)` token of every unit, -1 = none.
        sort_keys: `(num_units, K)` keys compared lexicographically, first column first.

    Returns:
        New `(num_units,)` int64 assignment.
    """
    ordered = np.asarray(action_assignment, dtype=np.int64).copy()
    positions = action_token_positions(levels, copies)
    keys = np.asarray(sort_keys, dtype=np.float64).reshape(len(ordered), -1)
    matched = np.flatnonzero(ordered >= 0)
    for position in np.unique(positions[ordered[matched]]):
        tokens = np.flatnonzero(positions == position)
        if len(tokens) < 2:
            continue
        units = matched[positions[ordered[matched]] == position]
        order = np.lexsort(keys[units].T[::-1])
        ordered[units[order]] = tokens[: len(units)]
    return ordered


def compute_chronological_assignment(sort_keys: np.ndarray, num_tokens: int) -> np.ndarray:
    """Give action token `r` to the unit of rank `r`.

    Args:
        sort_keys: `(num_units, K)` keys compared lexicographically, first column first.
        num_tokens: number of action tokens.

    Returns:
        `(num_units,)` int64 token of every unit; -1 for the units of rank `num_tokens`
        and beyond (the latest ones).
    """
    keys = np.asarray(sort_keys, dtype=np.float64)
    num_units = keys.shape[0]
    action_assignment = np.full(num_units, -1, dtype=np.int64)
    if num_units == 0:
        return action_assignment
    keys = keys.reshape(num_units, -1)
    order = np.lexsort(keys.T[::-1])
    rank = np.empty(num_units, dtype=np.int64)
    rank[order] = np.arange(num_units, dtype=np.int64)
    kept = rank < int(num_tokens)
    action_assignment[kept] = rank[kept]
    return action_assignment


__all__ = [
    "ACTION_ASSIGNMENT_MODES",
    "PRESENCE_IOU_CANDIDATE_THRESHOLD",
    "compute_chronological_assignment",
    "compute_multiscale_grid_assignment",
    "compute_temporal_multiscale_assignment",
    "keep_assigned_instances",
    "order_level_copies",
    "temporal_iou_matrix",
]
