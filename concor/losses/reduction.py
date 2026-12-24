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

from typing import Optional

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


def per_sample_mean_sum(
    values: torch.Tensor,
    sample_index: torch.Tensor,
    num_samples: int,
    sample_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum over the samples of the mean of each sample's values.

    Args:
        values: `(M,)` float32 losses.
        sample_index: `(M,)` sample that every value belongs to.
        num_samples: number of samples `B`.
        sample_weights: `(B,)` weight of every sample's mean (default 1).

    Samples without values contribute 0.
    """
    if values.numel() == 0:
        return values.sum() * 0.0
    totals = torch.zeros(num_samples, device=values.device, dtype=values.dtype).index_add_(0, sample_index, values)
    counts = torch.zeros(num_samples, device=values.device, dtype=values.dtype).index_add_(
        0, sample_index, torch.ones_like(values)
    )
    means = totals / counts.clamp(min=1.0)
    if sample_weights is not None:
        means = means * sample_weights.to(means.dtype)
    return means.sum()


__all__ = ["masked_mean", "per_sample_mean_sum"]
