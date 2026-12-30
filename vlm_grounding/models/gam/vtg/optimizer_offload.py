"""Optional single-GPU AdamW staging for local full-gradient training on small cards.

Use GAM's fused optimizer on the same CUDA parameters. Only the lifetime of the
device-side AdamW state changes. The checkpoint keeps the original parameter groups.
"""

from __future__ import annotations

import torch


def _buckets(parameters, max_bytes):
    bucket, size = [], 0
    for param in parameters:
        if param.grad is None:
            continue
        nbytes = param.numel() * param.element_size()
        if bucket and size + nbytes > max_bytes:
            yield bucket
            bucket, size = [], 0
        bucket.append(param)
        size += nbytes
    if bucket:
        yield bucket


def move_states(optimizer, parameters, device):
    for param in parameters:
        state = optimizer.state.get(param, {})
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def step_with_offload(optimizer, max_bytes=64 * 2**20):
    """After global norm clipping, update each parameter once, then release its grad.

    The scheduler still advances once per global update. Each bucket uses its
    original group's learning rate, betas and weight decay. A large tensor such
    as the input embedding can occupy a bucket by itself.
    """
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("Optimizer staging is defined only for GAM's AdamW")
    groups = optimizer.param_groups
    try:
        for group in groups:
            for bucket in _buckets(group["params"], max_bytes):
                optimizer.param_groups = [dict(group, params=bucket)]
                move_states(optimizer, bucket, bucket[0].device)
                optimizer.step()
                move_states(optimizer, bucket, "cpu")
                for param in bucket:
                    param.grad = None
    finally:
        optimizer.param_groups = groups
