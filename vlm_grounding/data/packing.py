# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Select a high-value subset under two integer budgets."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

# The knapsack divides every budget into at most this many cells.
NUM_BUDGET_CELLS = 512


# ══════════════════════════════════════════════════════════════════════════════
# Knapsack
# ══════════════════════════════════════════════════════════════════════════════


def select_subset_2d_knapsack(
    first_costs: Sequence[int],
    second_costs: Sequence[int],
    first_capacity: int,
    second_capacity: int,
    values: Sequence[float],
) -> List[int]:
    """Exact 0/1 knapsack with two integer capacities.

    Chooses the items that maximize `sum(values)` subject to `sum(first_costs) <=
    first_capacity` and `sum(second_costs) <= second_capacity`. Between subsets of equal
    value the one of earlier items wins.

    Returns:
        Positions of the chosen items, ascending.
    """
    # Capacity beyond the total cost of all items cannot change the optimum.
    first_capacity = min(first_capacity, sum(first_costs))
    second_capacity = min(second_capacity, sum(second_costs))
    scores = np.zeros((first_capacity + 1, second_capacity + 1), dtype=np.float32)
    decisions = []
    for first_cost, second_cost, value in zip(first_costs, second_costs, values):
        if first_cost > first_capacity or second_cost > second_capacity:
            decisions.append(None)
            continue
        # Build the scores with the item before overwriting the overlapping score table.
        with_item = scores[: first_capacity + 1 - first_cost, : second_capacity + 1 - second_cost] + value
        without_item = scores[first_cost:, second_cost:]
        np.maximum(without_item, with_item, out=with_item)
        with_item = with_item.astype(np.float32, copy=False)
        decisions.append(with_item != without_item)
        without_item[:] = with_item

    selected = []
    first_left, second_left = first_capacity, second_capacity
    for item in range(len(decisions) - 1, -1, -1):
        first_after = first_left - first_costs[item]
        second_after = second_left - second_costs[item]
        if first_after >= 0 and second_after >= 0 and decisions[item][first_after, second_after]:
            selected.append(item)
            first_left, second_left = first_after, second_after
    return selected[::-1]
