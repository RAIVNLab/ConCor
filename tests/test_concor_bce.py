"""Check the optional backend against GAM including gradients through presence."""

from copy import deepcopy
from dataclasses import replace

import pytest
import torch

from vlm_grounding.models.gam.vtg.config import ExperimentConfig, TrainingConfig, online_defaults
from vlm_grounding.models.gam.vtg.loss import HungarianIntervalCriterion
from vlm_grounding.models.gam.vtg.model import BoundaryMembershipHead


def recipe():
    return online_defaults().loss


def test_backend_contract():
    c = ExperimentConfig("test", None, None, recipe(), TrainingConfig(output_dir="test"), None)
    assert "frame_bce_backend" not in c.to_dict()["loss"]
    assert c.to_dict()["loss"]["boundary_loss_type"] == "one_hot_bce"
    c.loss.frame_bce_backend = "concor2"
    assert c.to_dict()["loss"]["frame_bce_backend"] == "concor2"
    for override in (
        dict(boundary_loss_type="cross_entropy"),
        dict(v36_membership_pos_weight=2),
        dict(frame_bce_backend="unknown"),
    ):
        with pytest.raises(ValueError):
            HungarianIntervalCriterion(replace(c.loss, **override))


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("empty", [False, True])
def test_head_update(device, empty):
    torch.manual_seed(417)
    head = BoundaryMembershipHead(32, 16, 0.1, 1.0, 4, -2.0).to(device)
    moments = torch.randn(4, 32, 32, device=device)
    video = torch.randn(4, 101, 32, device=device)
    lengths = torch.tensor([100, 7, 1, 15], device=device)
    mask = torch.arange(video.size(1), device=device) < lengths[:, None]
    rows = [[], [], [], []] if empty else [[[0.13, 0.67], [0.81, 1.0]], [[0.2, 0.21]], [[0.0, 1.0]], []]
    targets = [torch.tensor(r, device=device).reshape(-1, 2) for r in rows]

    def step(backend):
        model = deepcopy(head)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        criterion = HungarianIntervalCriterion(replace(recipe(), frame_bce_backend=backend))
        out = model(moments, video, mask, "hard_argmax")
        result = criterion(
            out.pop("intervals"),
            out.pop("presence_membership"),
            targets,
            ["complete_set", "positive_only", "complete_single", "complete_set"],
            **out,
        )
        result.loss.backward()
        optimizer.step()
        assert torch.isfinite(result.loss)
        if not empty:
            assert result.positive_slots > 4
            assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        return vars(result), [p.grad for p in model.parameters()], model.state_dict()

    expected = step("gam")
    actual = step("concor2")
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_microbatch_reduction():
    """A positive-only batch and an empty batch still have different denominators."""
    from vlm_grounding.data.gam.frame_grid import constrained_frame_decode
    from vlm_grounding.models.gam.multigpu_common import weighted_loss

    torch.manual_seed(10)
    fields = [torch.randn(3, 32, 37, requires_grad=True) for _ in range(3)]
    presence = torch.randn(3, 32, requires_grad=True)
    lengths = torch.tensor([37, 12, 6])
    mask = torch.arange(37) < lengths[:, None]
    start, end = constrained_frame_decode(fields[1], fields[2], mask)
    intervals = torch.stack([start, end + 1], dim=-1) / lengths[:, None, None]
    targets = [torch.tensor([[0.1, 0.3], [0.53, 0.92]]), torch.tensor([[0.2, 0.7]]), torch.empty(0, 2)]

    def objective(backend, slices):
        criterion = HungarianIntervalCriterion(replace(recipe(), frame_bce_backend=backend))
        total = 0
        for sl in slices:
            part = criterion(
                intervals[sl],
                presence[sl],
                targets[sl],
                membership_logits=fields[0][sl],
                start_logits=fields[1][sl],
                end_logits=fields[2][sl],
                pred_start_idx=start[sl],
                pred_end_idx=end[sl],
                temporal_mask=mask[sl],
            )
            total = total + weighted_loss(part, {"targets": targets[sl]}, 3, 2)
        return total.detach(), torch.autograd.grad(total, [presence, *fields])

    expected = objective("gam", [slice(None)])
    for slices in ([slice(None)], [slice(2), slice(2, 3)], [slice(1), slice(1, 3)]):
        actual = objective("concor2", slices)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        for grad in actual[1][1:]:
            assert torch.count_nonzero(grad[2]) == 0
            assert torch.count_nonzero(grad[1, :, 12:]) == 0
