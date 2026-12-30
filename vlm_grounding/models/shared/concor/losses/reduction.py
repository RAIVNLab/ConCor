# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Reductions shared by the loss terms.

Every loss function of this package takes a `per_sample` flag that selects one of the two
loss normalizations of `ConCorCriterion`:

* `per_sample=True` (normalization `sample`): every sample contributes the mean over its
  own tokens, and the function returns the *sum* of these per-sample means. The criterion
  later divides the sum by the number of samples of the optimizer step that carry the
  term.
* `per_sample=False` (normalization `instance`): the mean over all tokens of the
  micro-batch.
"""

from __future__ import annotations

import torch


def masked_mean(values: torch.Tensor, mask: torch.Tensor, per_sample: bool) -> torch.Tensor:
    """Mean of `values` over the positions where `mask` is 1.

    Args:
        values: `(B, Q)` per-token losses.
        mask: `(B, Q)` float weights, 0 for a token that is not supervised.
        per_sample: sum of the per-sample means if True, the mean over the batch otherwise.

    A sample (or batch) without supervised tokens contributes 0.
    """
    if per_sample:
        return ((values * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)).sum()
    return (values * mask).sum() / mask.sum().clamp(min=1.0)
