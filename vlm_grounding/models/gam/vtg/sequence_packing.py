"""GAM's logical batch on the shared segmented Qwen encoder.

A GAM sequence is [video, right video padding, left text padding, text + moments].
Padding affects both rotary positions and the decay of the causal linear layers.
Keep the convolution's flush steps and fold subsequent zero steps into one decay.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass
from itertools import accumulate

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .post_backbone_pooling import pool_visual_outputs

# FLA's chunk_gated_delta_rule accumulates log-gates over 64-token chunks.
# Fold only whole empty chunks so a very large decay cannot erase precision
# from the gates of the text tokens later in the same cumulative sum.
DELTA_CHUNK = 64


def _flush_end(visual: int, kernel: int) -> int:
    return ((visual + kernel + DELTA_CHUNK - 1) // DELTA_CHUNK) * DELTA_CHUNK


def row_cost(visual: int, text: int, logical_width: int, kernel: int) -> int:
    """Physical length of this sample, including convolution flush tokens."""
    if min(visual, text, kernel) < 1 or visual + text > logical_width:
        raise ValueError("Invalid visual/text lengths or padding would truncate a sample")
    last_empty = (logical_width - text) // DELTA_CHUNK * DELTA_CHUNK
    return logical_width - max(0, last_empty - _flush_end(visual, kernel))


def plan_rows(costs: list[int], budget: int, max_samples: int, row_tokens: int | None = None) -> list[list[int]]:
    """Drain one fixed GAM rank unit. Never buffer across updates or skip a query.

    The two budget axes here are physical sequence length and query count.
    The frozen vision encoder processes each distinct video separately, before the LM.
    """
    from vlm_grounding.data.packing import NUM_BUDGET_CELLS, select_subset_2d_knapsack

    if max_samples < 1 or budget < 1 or any(c < 1 or c > budget for c in costs):
        raise ValueError("A sample cannot fit the packing budget")
    if row_tokens is not None and not 0 < row_tokens <= budget:
        raise ValueError("Row target must be positive and within the token budget")
    # A smaller row target only constrains grouping, never the video preprocessing.
    budget = row_tokens or budget
    remaining = [i for i, c in enumerate(costs) if c <= budget]
    rows = [[i] for i, c in enumerate(costs) if c > budget]
    # Round costs up on the bounded grid, then fill any real spare capacity.
    cell = max(1, budget // NUM_BUDGET_CELLS)
    while remaining:
        if len(remaining) <= max_samples and sum(costs[i] for i in remaining) <= budget:
            rows.append(remaining)
            break
        sizes = [costs[i] for i in remaining]
        positions = select_subset_2d_knapsack(
            [(s + cell - 1) // cell for s in sizes],
            [1] * len(sizes),
            budget // cell,
            max_samples,
            sizes,
        )
        row = [remaining[j] for j in positions]
        space = budget - sum(costs[i] for i in row)
        for i in remaining:
            if len(row) < max_samples and i not in row and costs[i] <= space:
                row.append(i)
                space -= costs[i]
        rows.append(sorted(row))
        remaining = [i for i in remaining if i not in row]
    return rows


def padded_capacity(width: int, budget: int, limit: int) -> int:
    """Original GAM batches use power-of-two capacities to reuse FLA kernel shapes."""
    capacity = max(1, min(limit, budget // width))
    return 1 << (capacity.bit_length() - 1)


@dataclass
class Layout:
    """Small host-side offsets and per-token tensors shared by all decoder layers."""

    lengths: list[int]
    key_lengths: list[int]
    positions: torch.Tensor
    repeats: torch.Tensor
    key_indices: torch.Tensor
    cu_keys: torch.Tensor
    sample_ids: torch.Tensor

    @classmethod
    def build(cls, visuals, texts, width, kernel, device):
        if not visuals or len(visuals) != len(texts):
            raise ValueError("Packing requires one visual sequence per text")
        lengths = [row_cost(v, t, width, kernel) for v, t in zip(visuals, texts)]
        keys = [v + t for v, t in zip(visuals, texts)]
        # Generate a linear-size layout, without a dense attention mask or a
        # token-by-token host loop. Duplicated video IDs still get distinct rows.
        offsets = list(accumulate(lengths, initial=0))
        key_offsets = list(accumulate(keys, initial=0))
        meta = torch.tensor(
            [
                lengths,
                offsets[:-1],
                visuals,
                [n - t for n, t in zip(lengths, texts)],
                [width - n for n in lengths],
                [_flush_end(v, kernel) for v in visuals],
            ],
            device=device,
        )
        sample_ids = torch.repeat_interleave(
            torch.arange(len(lengths), device=device, dtype=torch.int32),
            meta[0],
            output_size=offsets[-1],
        )
        base, start, end, omitted, flush = meta[1:].index_select(1, sample_ids)
        local = torch.arange(offsets[-1], device=device) - base
        positions = local + (local >= flush) * omitted
        gap = (local >= start) & (local < end)
        repeats = gap.long() + (local == flush - 1) * omitted
        # Keep the key selection independent of the values of embeddings.
        key_indices = torch.cat(
            [
                torch.cat((torch.arange(o, o + v, device=device), torch.arange(o + n - t, o + n, device=device)))
                for o, n, v, t in zip(offsets, lengths, visuals, texts)
            ]
        )
        return cls(
            lengths,
            keys,
            positions[None],
            repeats[None],
            key_indices,
            torch.tensor(key_offsets, dtype=torch.int32, device=device),
            sample_ids[None],
        )

    def kwargs(self):
        return {
            "packed_cu_seqlens": list(accumulate(self.lengths, initial=0)),
            "packed_max_seqlen": max(self.lengths),
            "packed_sample_ids": self.sample_ids,
            "packed_pad_repeats": self.repeats,
            "packed_attention_kwargs": {"gam_layout": self},
            "position_ids": self.positions,
        }


def segmented_attention(q, k, v, layout, cu_queries, scaling, varlen=None):
    """Noncausal attention over each sample's own valid keys. Linear mask storage."""
    k = k.index_select(2, layout.key_indices)
    v = v.index_select(2, layout.key_indices)
    if varlen is not None:
        return varlen(
            q[0].transpose(0, 1),
            k[0].transpose(0, 1),
            v[0].transpose(0, 1),
            cu_queries,
            layout.cu_keys,
            max(layout.lengths),
            max(layout.key_lengths),
            softmax_scale=scaling,
            causal=False,
        ).unsqueeze(0)
    # As in GAM's efficient_sdpa, prevent quadratic fallback on long videos.
    use_flash = q.is_cuda and max(layout.lengths) > 2048
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION) if use_flash else nullcontext():
        parts = [
            F.scaled_dot_product_attention(
                qi, ki, vi, scale=scaling, is_causal=False, enable_gqa=qi.size(1) != ki.size(1)
            )
            for qi, ki, vi in zip(
                q.split(layout.lengths, 2), k.split(layout.key_lengths, 2), v.split(layout.key_lengths, 2)
            )
        ]
    return torch.cat(parts, 2).transpose(1, 2).contiguous()


def _check_varlen(varlen, module, kernel, device):
    """Check the installed FA2/FA3 varlen ABI, grouped KV heads, masks and backward."""
    from .flash_backend import SELF_CHECK_TOLERANCE

    layout = Layout.build([11, 101, 288], [17, 19, 15], 307, kernel, device)
    offsets = torch.tensor(layout.kwargs()["packed_cu_seqlens"], dtype=torch.int32, device=device)
    generator = torch.Generator().manual_seed(947)
    size, dim = sum(layout.lengths), module.head_dim
    heads = module.config.num_attention_heads
    kv = module.config.num_key_value_heads
    inputs = [
        torch.randn(1, h, size, dim, generator=generator).to(device, torch.bfloat16).requires_grad_()
        for h in (heads, kv, kv)
    ]
    weight = torch.randn(1, size, heads, dim, generator=generator, device="cpu").to(device)

    def run(function):
        output = segmented_attention(*inputs, layout, offsets, module.scaling, function)
        grads = torch.autograd.grad((output.float() * weight).sum(), inputs)
        return [output.detach().float(), *(g.float() for g in grads)]

    reference, actual = run(None), run(varlen)
    errors = {
        key: float((a - b).norm() / b.norm().clamp_min(1e-12))
        for key, a, b in zip(("output", "grad_q", "grad_k", "grad_v"), actual, reference)
    }
    if any(not math.isfinite(x) or x >= SELF_CHECK_TOLERANCE for x in errors.values()):
        raise RuntimeError(f"Segmented FlashAttention disagrees with the per-sample reference: {errors}")
    return errors


def enable_packing(model, attention="sdpa"):
    """Adapt existing classes like GroundingBackbone.adopt. Keep all GAM state dict keys."""
    from vlm_grounding.models.shared.hf.qwen import packed_rows_supported

    from . import flash_backend

    if not (
        model.config.bidirectional_full_attention
        and model.config.spatial_pooler_position == "post_backbone"
        and model.spatial_pooler is not None
        and model.v36_boundary_head is not None
        and model.set_decoder is None
    ):
        raise ValueError("Packing requires GAM post_backbone pooling and its bidirectional boundary head")
    if not next(model.parameters()).is_cuda or not packed_rows_supported():
        raise RuntimeError("Packing requires CUDA, flash-linear-attention and causal-conv1d")
    lm = model.backbone.model.language_model
    delta = [layer.linear_attn for layer in lm.layers if layer.layer_type == "linear_attention"]
    kernels = {m.conv_kernel_size for m in delta}
    if len(kernels) != 1 or any(
        m.conv1d.bias is not None
        or m.in_proj_qkv.bias is not None
        or m.in_proj_a.bias is not None
        or m.causal_conv1d_fn is None
        for m in delta
    ):
        raise ValueError("Compression requires uniform bias-free Qwen3.5 linear layers")
    kind = flash_backend.resolve_kind(attention, next(model.parameters()).device)
    varlen = None
    if kind == "fa2":
        from flash_attn import flash_attn_varlen_func

        varlen = flash_attn_varlen_func
    elif kind == "fa3":
        varlen = flash_backend.load_varlen_fa3()

    kernel = kernels.pop()
    module = next(layer.self_attn for layer in lm.layers if layer.layer_type == "full_attention")
    report = _check_varlen(varlen, module, kernel, next(model.parameters()).device) if varlen else {}
    _attach_packed_encoder(model, kernel, kind, varlen)
    return report


def _attach_packed_encoder(model, kernel, kind, varlen):
    """Install the per-encoder adapter after validating the kernel support."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from vlm_grounding.models.shared.hf.qwen import GroundingBackbone

    from .flash_backend import record_attention

    lm = model.backbone.model.language_model
    name = "gam_packed_" + (kind or "sdpa")
    native_name = next(layer.self_attn.config._attn_implementation for layer in lm.layers
                       if layer.layer_type == "full_attention")
    original = ALL_ATTENTION_FUNCTIONS[native_name]
    name += "_" + native_name

    def attend(module, q, k, v, attention_mask, dropout=0.0, scaling=None, **kwargs):
        layout = kwargs.pop("gam_layout", None)
        if layout is None:
            return original(module, q, k, v, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
        if attention_mask is not None or dropout or kwargs.get("is_causal") is not False:
            raise ValueError("GAM packed attention requires noncausal self-attention without dropout")
        if varlen is not None:
            record_attention(module, "packed_varlen")
        return segmented_attention(q, k, v, layout, kwargs["cu_seq_lens_q"], scaling, varlen), None

    ALL_ATTENTION_FUNCTIONS.register(name, attend)
    GroundingBackbone.adopt_text(lm, packed_only=True)
    lm._packed_layout_key = "gam_layout"
    for layer in lm.layers:
        if layer.layer_type == "full_attention":
            # The vision model and other GAM instances keep their own backend.
            layer.self_attn.config = copy(layer.self_attn.config)
            layer.self_attn.config._attn_implementation = name
    model.packing_kernel = kernel


def packed_features(model, text, attention_mask, moment_mask, videos, lengths, index_map, pad_tokens, pad_steps):
    """Restore query-local features, or return None for an unchanged singleton."""
    slots = index_map.tolist() if index_map is not None else list(range(len(videos)))
    if len(slots) != text.size(0) or any(i < 0 or i >= len(videos) for i in slots):
        raise ValueError("Invalid packed video index")
    if lengths is not None and len(lengths) != len(videos):
        raise ValueError("Missing spatial video length")
    layouts = [(videos[i].size(0), lengths[i] if lengths is not None else videos[i].size(1)) for i in slots]
    if any(t < 1 or not 0 < s <= videos[i].size(1) for (t, s), i in zip(layouts, slots)):
        raise ValueError("Invalid spatial length")
    visuals = [t * s for t, s in layouts]
    texts = attention_mask.sum(1).tolist()
    if min(texts) < model.num_slots or (pad_tokens is not None and pad_tokens < max(visuals)):
        raise ValueError("Packing cannot truncate a video or mask a moment token")
    width = (max(visuals) if pad_tokens is None else pad_tokens) + text.size(1)
    columns = torch.arange(text.size(1), device=text.device)[None]
    if not torch.equal(
        attention_mask.bool(), columns >= text.size(1) - torch.tensor(texts, device=text.device)[:, None]
    ):
        raise ValueError("Packing expects GAM's left-padded text")
    if not torch.equal(moment_mask.bool(), (columns >= text.size(1) - model.num_slots).expand_as(moment_mask)):
        raise ValueError("GAM moment tokens must be the last tokens")
    # The same-width singleton needs no segmentation, packing or change of
    # numerical kernels. Leave it on the original GAM path, as in evaluation.
    if len(slots) == 1 and row_cost(visuals[0], texts[0], width, model.packing_kernel) == width:
        return None
    layout = Layout.build(visuals, texts, width, model.packing_kernel, text.device)
    pieces = []
    for b, (i, (_, s), n, v, t) in enumerate(zip(slots, layouts, layout.lengths, visuals, texts)):
        flat = videos[i][:, :s].reshape(v, -1).to(text.dtype)
        pieces.extend((flat, text.new_zeros((n - v - t, text.size(-1))), text[b, -t:]))
    result = model.backbone.model.language_model(
        inputs_embeds=torch.cat(pieces)[None],
        use_cache=False,
        **layout.kwargs(),
    )
    rows = result.last_hidden_state[0].split(layout.lengths)
    pooled, mask = pool_visual_outputs(model.spatial_pooler, rows, layouts, pad_steps)
    moments = torch.stack([row[-model.num_slots :] for row in rows])
    return moments, pooled, mask
