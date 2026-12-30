"""Schedules may run before or after the update, even on skips."""
from unittest.mock import Mock

import pytest
import torch

from vlm_grounding.engine.update import accumulation_context, finish_update


@pytest.mark.parametrize("invalid", [False, True])
@pytest.mark.parametrize("staged", [False, True])
def test_update_boundary(invalid, staged):
    param = torch.nn.Parameter(torch.tensor([3., 4.]))
    opt = torch.optim.AdamW([param], lr=0.25, weight_decay=0)
    param.grad = torch.tensor([3., float("nan") if invalid else 4.])
    events = []

    def before():
        events.append("before")
        opt.param_groups[0]["lr"] = 0.5

    def step():
        events.append("staged")
        torch.testing.assert_close(param.grad, torch.tensor([0.6, 0.8]))
        opt.step()

    def after():
        events.append("after")
        assert bool(opt.state) == (not invalid)

    result = finish_update([param], opt, 1., before_step=before, after_step=after,
                           optimizer_step=step if staged else None)
    assert result.skipped == invalid
    assert param.grad is None
    assert events == (["before", "staged", "after"] if staged and not invalid else ["before", "after"])
    if invalid:
        assert torch.isnan(result.grad_norm)
        torch.testing.assert_close(param, torch.tensor([3., 4.]))
    else:
        assert result.grad_norm == 5.
        torch.testing.assert_close(param, torch.tensor([2.5, 3.5]))


def test_sync_only_final_chunk():
    from contextlib import nullcontext
    ddp = Mock()
    ddp.no_sync.return_value = nullcontext()
    for k in range(3):
        with accumulation_context(ddp, last=k == 2):
            assert ddp.no_sync.call_count == min(k + 1, 2)
    with accumulation_context(None, last=False):
        pass
