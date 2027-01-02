"""Equivalence and invariants of GAM's use of ConCor sequence packing."""

import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

from vlm_grounding.data.gam.online_video import select_online_batch, slice_online_batch
from vlm_grounding.models.gam.train_online import physical_chunks
from vlm_grounding.models.gam.vtg.config import ExperimentConfig, LossConfig, TrainingConfig
from vlm_grounding.models.gam.vtg.optimizer_offload import step_with_offload
from vlm_grounding.models.gam.vtg.sequence_packing import Layout, plan_rows, row_cost, segmented_attention

ROOT = Path(__file__).resolve().parents[1]


def test_native_contract_unchanged():
    from vlm_grounding.models.gam.vtg.config import omit_execution_defaults

    cfg = ExperimentConfig("test", None, None, LossConfig(), TrainingConfig(output_dir="test"), None)
    native = cfg.to_dict()
    assert "packing" not in native["training"] and "packing_row_tokens" not in native["training"]
    explicit = {"training": {"packing": False, "packing_row_tokens": None}, "loss": {"frame_bce_backend": "gam"}}
    assert omit_execution_defaults(explicit) == {"training": {}, "loss": {}}
    assert explicit["training"]["packing"] is False
    cfg.training.packing = True
    cfg.training.packing_row_tokens = 1000
    assert cfg.to_dict()["model"] == native["model"]
    assert cfg.to_dict()["training"] == dict(native["training"], packing=True, packing_row_tokens=1000)


@pytest.mark.parametrize("budget", [11, 513, 4096, 384000])
def test_pack_drains_once_within_budget(budget):
    # Includes the rounded knapsack grid and an exact full-capacity item.
    costs = [budget, 1, budget - 1, budget // 2, budget // 2, 1, 2, 1]
    for limit in (1, 2, 8):
        rows = plan_rows(costs, budget, limit)
        assert rows == plan_rows(costs, budget, limit)
        assert sorted(i for row in rows for i in row) == list(range(len(costs)))
        assert all(0 < len(row) <= limit and sum(costs[i] for i in row) <= budget for row in rows)
    rows = plan_rows(costs, budget, 8, row_tokens=budget // 2)
    assert all(len(row) == 1 or sum(costs[i] for i in row) <= budget // 2 for row in rows)
    assert plan_rows([], budget, 8) == []
    with pytest.raises(ValueError):
        plan_rows([budget + 1], budget, 8)


def example_unit():
    return {
        "input_ids": torch.arange(24).view(4, 6),
        "attention_mask": torch.tensor([[1] * 6, [0, 0, 1, 1, 1, 1], [1] * 6, [0, 1, 1, 1, 1, 1]]),
        "spatial_video_frames": ["a", "b", "c"],
        "spatial_object_ids": ["A", "B", "C"],
        "spatial_video_steps": torch.tensor([2, 5, 4]),
        "spatial_video_lengths": torch.tensor([20, 100, 17]),
        "spatial_video_grids": torch.arange(9).view(3, 3),
        "spatial_video_index": torch.tensor([0, 1, 0, 2]),
        "spatial_pad_steps": 9,
        "spatial_pad_tokens": 512,
        "targets": [torch.zeros(1, 2), torch.empty(0, 2), torch.ones(1, 2), torch.empty(0, 2)],
        "sample_id": ["a0", "b0", "a1", "c0"],
        "_logical_samples": 8,
        "_logical_positives": 3,
        "_rank_examples": 4,
    }


def test_partition_and_remap():
    opts = {"world": 4, "active": 3, "budget": 600, "limit": 16, "max_sequence": 600}
    native = list(physical_chunks(example_unit(), **opts))
    assert [ch.indices for ch in native] == [[0], [1], [2], [3]]
    chunks = list(physical_chunks(example_unit(), packing_kernel=4, **opts))
    assert sorted(i for ch in chunks for i in ch.indices) == list(range(4))
    assert len(chunks) < len(native)
    assert all((ch.logical_n, ch.positives, ch.scale, ch.width) == (8, 3, 4 / 3, 518) for ch in chunks)
    assert all(ch.tokens <= 600 for ch in chunks)
    batch = chunks[0].unit
    gathered = select_online_batch(batch, [3, 2, 0])
    assert gathered["spatial_video_index"].tolist() == [0, 1, 1]
    assert gathered["spatial_video_frames"] == ["c", "a"]
    assert gathered["spatial_video_steps"].tolist() == [4, 2]
    assert gathered["sample_id"] == ["c0", "a1", "a0"]
    assert gathered["input_ids"][:, 0].tolist() == [18, 12, 0]
    assert (gathered["spatial_pad_steps"], gathered["spatial_pad_tokens"]) == (9, 512)
    contiguous = select_online_batch(batch, [1, 2])
    reference = slice_online_batch(batch, 1, 3)
    for name, item in contiguous.items():
        if isinstance(item, list) and isinstance(item[0], str):
            assert item == reference[name]
        else:
            torch.testing.assert_close(item, reference[name])
    dummy = example_unit()
    dummy["_rank_examples"] = 0
    assert all(ch.scale == 0 for ch in physical_chunks(dummy, packing_kernel=4, **opts))
    with pytest.raises(RuntimeError):
        list(physical_chunks(example_unit(), **dict(opts, max_sequence=517)))


@pytest.mark.parametrize("gap", [0, 1, 3, 4, 5, 63, 64, 65, 137, 1777, 380000])
def test_rotary_positions_and_padding_decay(gap):
    v, t = 61, 39
    width = v + gap + t
    layout = Layout.build([v], [t], width, 4, "cpu")
    kept = layout.positions[0, layout.key_indices]
    assert kept.tolist() == [*range(v), *range(v + gap, width)]
    assert layout.repeats.sum().item() == gap
    assert torch.equal(layout.repeats[0, layout.key_indices], torch.zeros_like(kept))
    assert layout.lengths[0] == row_cost(v, t, width, 4)
    assert layout.lengths[0] <= v + t + 4 + 126
    assert (width - layout.lengths[0]) % 64 == 0
    for index in (layout.repeats[0] > 1).nonzero().flatten().tolist():
        assert index >= v + 3 and (index + 1) % 64 == 0
    with pytest.raises(ValueError):
        row_cost(v, t, v + t - 1, 4)


def test_noncausal_attention_matches_block_mask_and_gradients():
    torch.manual_seed(11)
    layout = Layout.build([7, 11, 53], [6, 7, 10], 230, 4, "cpu")
    size = sum(layout.lengths)
    q, k, v = [torch.randn(1, n, size, 8, dtype=torch.float64, requires_grad=True) for n in (4, 2, 2)]
    ids = layout.sample_ids
    mask = (ids[..., None] == ids[:, None, :]) & (layout.repeats[:, None, :] == 0)
    expected = F.scaled_dot_product_attention(q, k, v, mask[:, None], scale=0.23, enable_gqa=True).transpose(1, 2)
    actual = segmented_attention(q, k, v, layout, None, 0.23)
    torch.testing.assert_close(actual, expected)
    weight = torch.randn_like(expected)

    def grads(out):
        return torch.autograd.grad((out * weight).sum(), (q, k, v), retain_graph=True)

    torch.testing.assert_close(grads(actual), grads(expected))
    isolated = torch.autograd.grad(actual[:, : layout.lengths[0]].sum(), (q, k, v))
    assert all(g[:, :, layout.lengths[0] :].count_nonzero() == 0 for g in isolated)


@pytest.fixture
def reference_kernels(monkeypatch):
    """Replace only the GPU-only causal convolution and delta rule with dense CPU math."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    def conv(x, weight, bias, activation, seq_idx):
        assert activation == "silu" and bias is None
        parts = (
            [x]
            if seq_idx is None
            else x.split(torch.unique_consecutive(seq_idx[0], return_counts=True)[1].tolist(), -1)
        )
        return torch.cat([F.silu(F.conv1d(F.pad(z, (3, 0)), weight[:, None], groups=z.size(1))) for z in parts], -1)

    def delta(q, k, v, g, beta, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs):
        if cu_seqlens is None:
            return qwen.torch_recurrent_gated_delta_rule(q, k, v, g, beta, **kwargs)
        if cu_seqlens_cpu is not None:
            assert torch.equal(cu_seqlens, cu_seqlens_cpu)
        parts = [x.split(cu_seqlens.diff().tolist(), 1) for x in (q, k, v, g, beta)]
        return torch.cat([qwen.torch_recurrent_gated_delta_rule(*piece, **kwargs)[0] for piece in zip(*parts)], 1), None

    monkeypatch.setattr(qwen, "FusedRMSNormGated", None)
    monkeypatch.setattr(qwen, "is_fast_path_available", True)
    monkeypatch.setattr(qwen, "causal_conv1d_fn", conv)
    monkeypatch.setattr(qwen, "chunk_gated_delta_rule", delta)


def test_qwen_delta_forward_and_backward_against_padded_recurrence(reference_kernels):
    """Exercise the shared decoder with CPU reference kernels at each segment boundary."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from vlm_grounding.models.shared.hf.modeling_concor import ConCorGatedDeltaNet

    torch.manual_seed(10)
    cfg = Qwen3_5TextConfig(
        hidden_size=16, linear_key_head_dim=4, linear_value_head_dim=4, linear_num_key_heads=2, linear_num_value_heads=2
    )
    layer = ConCorGatedDeltaNet(cfg, 0)
    # A small decay makes wrong gap lengths visible far beyond the convolution.
    with torch.no_grad():
        layer.A_log.fill_(-2.0)
        layer.dt_bias.fill_(-3.0)

    width = 301
    layout = Layout.build([13, 77, 288], [10, 13, 11], width, 4, "cpu")
    x = torch.randn(3, width, 16, requires_grad=True)
    mask = torch.zeros(3, width, dtype=torch.bool)
    positions = layout.positions[0]
    ids = layout.sample_ids[0].long()
    mask[ids[layout.key_indices], positions[layout.key_indices]] = True
    dense = layer(x, attention_mask=mask)[mask]
    offsets = torch.tensor(layout.kwargs()["packed_cu_seqlens"])
    packed = layer(
        x[ids, positions][None],
        seq_idx=layout.sample_ids,
        cu_seqlens=offsets,
        cu_seqlens_cpu=offsets,
        pad_repeats=layout.repeats,
    )[0, layout.key_indices]
    torch.testing.assert_close(packed, dense, rtol=2e-4, atol=1e-5)
    weights = torch.randn_like(dense)

    def grads(z):
        return torch.autograd.grad((z * weights).sum(), (x, *layer.parameters()))

    torch.testing.assert_close(grads(packed), grads(dense), rtol=5e-4, atol=1e-4)


def test_native_concor_packed_rows_still_match_independent_encodings(reference_kernels):
    """The original ConCor path uses a separate tail segment, without GAM's gap adapter."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

    from vlm_grounding.models.shared.hf.modeling_concor import ConCorBackbone

    torch.manual_seed(19)
    config = Qwen3_5TextConfig(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
    )
    model = Qwen3_5TextModel(config).train()
    ConCorBackbone.adopt_text(model)
    with pytest.raises(ValueError, match="installed layout adapter"):
        model(inputs_embeds=torch.randn(1, 4, 32), packed_cu_seqlens=[0, 2, 4],
              packed_attention_kwargs={}, use_cache=False)
    lengths = [11, 19, 3]
    x = torch.randn(1, sum(lengths), 32, requires_grad=True)
    separate = torch.cat(
        [model(inputs_embeds=part, use_cache=False).last_hidden_state for part in x.split(lengths, dim=1)], dim=1
    )
    combined = model(
        inputs_embeds=x,
        use_cache=False,
        packed_sample_ids=torch.tensor([[0] * 11 + [1] * 19 + [-1] * 3]),
        position_ids=torch.cat([torch.arange(n) for n in lengths])[None],
        packed_cu_seqlens=[0, 11, 30, 33],
        packed_max_seqlen=19,
    ).last_hidden_state
    torch.testing.assert_close(combined, separate, atol=1e-5, rtol=1e-4)
    grad = torch.autograd.grad(combined[:, 11:30].sum(), x)[0]
    assert not grad[:, :11].count_nonzero() and not grad[:, 30:].count_nonzero()


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_staged_adamw_preserves_updates_and_checkpoint(device, dtype):
    torch.manual_seed(12)
    a = torch.nn.Sequential(torch.nn.Linear(11, 8), torch.nn.Linear(8, 1)).to(device=device, dtype=dtype)
    b = deepcopy(a)

    def make_opt(net):
        return torch.optim.AdamW(
            [{"params": net[0].parameters(), "lr": 0.003}, {"params": net[1].parameters(), "lr": 0.0002}],
            fused=device == "cuda",
        )

    opt, staged = make_opt(a), make_opt(b)
    for _ in range(3):
        x = torch.randn(4, 11, device=device, dtype=dtype)
        for model in (a, b):
            model.zero_grad(set_to_none=True)
            model(x).square().mean().backward()
        opt.step()
        step_with_offload(staged, max_bytes=32)
        torch.testing.assert_close(a.state_dict(), b.state_dict(), atol=0, rtol=0)
        torch.testing.assert_close(opt.state_dict(), staged.state_dict(), atol=0, rtol=0, check_device=False)
        assert all(value.device.type == "cpu" for state in staged.state.values() for value in state.values())


@pytest.mark.parametrize("operation", ["train", "evaluate", "predict"])
def test_shared_entry_points(operation, tmp_path):
    for model in ("gam", "concor1", "concor2"):
        help_text = subprocess.check_output(
            [sys.executable, "-m", "vlm_grounding", operation, "--model", model, "--help"],
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])},
            cwd=tmp_path,
            text=True,
        )
        if model == "gam":
            assert {"train": "--packing", "evaluate": "--manifest", "predict": "--max-visual-tokens"}[
                operation
            ] in help_text
        else:
            assert "--model" in help_text


def test_singleton_without_removable_padding_and_invalid_masks():
    from types import SimpleNamespace

    from vlm_grounding.models.gam.vtg.sequence_packing import packed_features

    model = SimpleNamespace(num_slots=2, packing_kernel=4)
    args = [
        model,
        torch.randn(1, 5, 8),
        torch.tensor([[0, 1, 1, 1, 1]]),
        torch.tensor([[False, False, False, True, True]]),
        [torch.randn(3, 7, 8)],
        [7],
        None,
        24,
        3,
    ]
    assert packed_features(*args) is None
    with pytest.raises(ValueError, match="left-padded"):
        packed_features(*args[:2], torch.tensor([[1, 0, 1, 1, 1]]), *args[3:])
    with pytest.raises(ValueError, match="moment"):
        packed_features(*args[:3], args[3].roll(-1, 1), *args[4:])
    with pytest.raises(ValueError, match="truncate"):
        packed_features(*args[:-2], 20, 3)


def check_isolation(model, batch, device):
    from vlm_grounding.evaluation.gam.predictions import move_model_inputs

    inputs = move_model_inputs(batch, device)

    def scores():
        out = model(**inputs, return_hidden=True)
        return torch.cat((out.moment_hidden.flatten(1), out.presence_logits), dim=1).float()

    # Give only query 0 a different video. Even another query using the same
    # original clip must retain its own query-conditioned outputs. Give both
    # calls identical indices and gradient settings so only token values change.
    slots = inputs["spatial_video_index"].clone()
    i = int(slots[0])
    slots[0] = len(inputs["spatial_video_tokens"])
    inputs["spatial_video_index"] = slots
    lengths = inputs["spatial_video_lengths"]
    inputs["spatial_video_lengths"] = torch.cat((lengths, lengths[i : i + 1]))
    video = inputs["spatial_video_tokens"][i].detach()
    inputs["spatial_video_tokens"].append(video.clone().requires_grad_())
    original = scores().detach()
    probe = (-video).requires_grad_()
    inputs["spatial_video_tokens"][-1] = probe
    changed = scores()
    if torch.equal(original[0], changed[0]):
        raise AssertionError("The intervention did not affect the selected query")
    torch.testing.assert_close(original[1:], changed[1:], rtol=0, atol=0)
    other_grad = torch.autograd.grad(changed[1:].sum(), probe, retain_graph=True)[0]
    own_grad = torch.autograd.grad(changed[0].sum(), probe)[0]
    if not torch.isfinite(own_grad).all() or not own_grad.count_nonzero():
        raise AssertionError("Selected query has no finite signal back to its own video")
    if other_grad.count_nonzero():
        raise AssertionError("Another query's gradient crossed a packed boundary")
    return len(slots) - 1


@pytest.mark.parametrize("efficient", ["0", "1"])
def test_packed_gam_training_and_eval_on_tiny_qwen(monkeypatch, reference_kernels, efficient):
    """Check the complete FP32 path with the GAM pooler, head and training objective."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    from vlm_grounding.models.gam.multigpu_common import TrainingObjective
    from vlm_grounding.models.gam.vtg.config import ModelConfig, online_defaults
    from vlm_grounding.models.gam.vtg.loss import HungarianIntervalCriterion
    from vlm_grounding.models.gam.vtg.model import Qwen35MomentGrounder
    from vlm_grounding.models.gam.vtg.sequence_packing import _attach_packed_encoder

    torch.manual_seed(126)
    monkeypatch.setenv("VTG_BROADCAST_MASK", "1")
    monkeypatch.setenv("VTG_EFFICIENT_SDPA", efficient)
    defaults = (qwen.Qwen3_5TextModel.forward, qwen.apply_mask_to_padding_states, ALL_ATTENTION_FUNCTIONS["sdpa"])
    # Restore dynamic registrations when the test finishes.
    monkeypatch.setattr(qwen.Qwen3_5TextModel, "forward", qwen.Qwen3_5TextModel.forward)
    monkeypatch.setattr(qwen, "apply_mask_to_padding_states", qwen.apply_mask_to_padding_states)
    monkeypatch.setattr(
        type(ALL_ATTENTION_FUNCTIONS), "_global_mapping", ALL_ATTENTION_FUNCTIONS._global_mapping.copy()
    )
    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 512,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention", "full_attention"] * 2,
        },
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "out_hidden_size": 32},
    )
    monkeypatch.setattr(
        Qwen3_5ForConditionalGeneration,
        "from_pretrained",
        lambda *a, **k: Qwen3_5ForConditionalGeneration(cfg),
    )
    recipe = online_defaults().to_dict()
    recipe["model"].update(
        head_dim=16,
        spatial_pooler_num_queries=4,
        spatial_pooler_num_heads=4,
        spatial_pooler_ffn_dim=64,
        spatial_pooler_compute_dtype="float32",
    )
    model = Qwen35MomentGrounder(ModelConfig(**recipe["model"])).train()
    objective = TrainingObjective(model, HungarianIntervalCriterion(LossConfig(**recipe["loss"])))
    weights = list(model.state_dict())
    # Unequal text lengths and a second query on video 0. The shorter video
    # has over two whole FLA blocks of padding, followed by text and moments.
    batch = {
        "input_ids": torch.randint(0, 512, (3, 40)),
        "attention_mask": (torch.arange(40)[None] >= torch.tensor([[4], [0], [2]])).long(),
        "moment_mask": (torch.arange(40)[None] >= 8).expand(3, -1),
        "spatial_video_tokens": [torch.randn(3, 4, 32), torch.randn(7, 31, 32)],
        "spatial_video_lengths": torch.tensor([4, 31]),
        "spatial_video_index": torch.tensor([0, 1, 0]),
        "spatial_pad_steps": 8,
        "spatial_pad_tokens": 217,
    }
    labels = {
        "targets": [torch.tensor([[0.1, 0.4]]), torch.tensor([[0.2, 0.6]]), torch.empty(0, 2)],
        "annotation_scope": ["complete_set", "positive_only", "complete_set"],
    }

    def train():
        model.zero_grad(set_to_none=True)
        loss, components = objective({**batch, **labels}, 3, 2, 1.0)
        loss.backward()
        grads = {k: v.grad.detach().clone() for k, v in model.named_parameters() if v.grad is not None}
        return loss.detach(), components, grads

    expected = train()
    with torch.no_grad():
        reference = model.eval()(**batch)
    _attach_packed_encoder(model.train(), 4, None, None)
    assert defaults == (qwen.Qwen3_5TextModel.forward, qwen.apply_mask_to_padding_states,
                        ALL_ATTENTION_FUNCTIONS["sdpa"])
    assert list(model.state_dict()) == weights
    actual = train()
    torch.testing.assert_close(actual[:2], expected[:2], atol=2e-5, rtol=1e-4)
    assert "moment_tokens" in actual[2] and any("linear_attn" in key for key in actual[2])
    torch.testing.assert_close(actual[2], expected[2], atol=3e-5, rtol=2e-3)
    assert check_isolation(model, batch, torch.device("cpu")) == 2
    with torch.no_grad():
        after = model.eval()(**batch)
    for name in ("presence_logits", "membership_logits", "start_logits", "end_logits", "intervals"):
        torch.testing.assert_close(getattr(after, name), getattr(reference, name), rtol=0, atol=0)
