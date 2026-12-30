# coding=utf-8
# Copyright 2026 The ConCor authors.
# Modified for GAM: shared text-backbone adoption, compressed padding and variable-length attention.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3.5 bidirectional and segmented execution, shared by grounding tasks."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5GatedDeltaNet,
    Qwen3_5Model,
    Qwen3_5ModelOutputWithPast,
    Qwen3_5TextModel,
    Qwen3_5VisionPatchEmbed,
)

# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Backbone
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# ConCor uses Qwen3.5 as a contextual encoder of the visual tokens, the text and the bridge
# tokens, not as a generator. Three things differ from the stock model, all implemented as
# subclasses that share the pretrained weights and parameter names:
#
# * `GroundingTextModel`: the full-attention layers attend bidirectionally (the linear-attention
#   layers keep their causal recurrence), and a *packed row* is supported: several samples
#   laid end to end in one sequence, isolated from each other in every layer.
# * `SegmentedDecoderLayer` / `SegmentedGatedDeltaNet`: pass the packed-row segment boundaries to
#   the linear-attention kernels.
# * `VisionPatchEmbed`: computes the patch embedding with one matrix product, since its
#   3-D convolution has a kernel equal to its stride.
#
# A packed row is described by `packed_cu_seqlens` (the segment boundaries, including the
# padding tail as its own segment), `packed_max_seqlen` and `packed_sample_ids`. On the
# full-attention layers the samples are separated by flash-attention's variable-length
# interface (or, with other attention backends, by a same-sample attention mask); on the
# linear-attention layers by `cu_seqlens` of the gated delta rule and `seq_idx` of the
# causal convolution.


def packed_rows_supported() -> bool:
    """Packed rows need the `flash-linear-attention` and `causal-conv1d` kernels."""
    return bool(qwen3_5.is_fast_path_available)


def same_sample_mask_function(sample_ids: torch.Tensor):
    """Mask function that lets a query attend only to keys of its own packed sample.

    `sample_ids` is `(1, L)` with -1 on the padding tail; padding attends to padding, so
    no query row is fully masked.
    """

    def allowed(batch_index, head_index, query_index, key_index):
        return sample_ids[batch_index, query_index] == sample_ids[batch_index, key_index]

    return allowed


class SegmentedGatedDeltaNet(Qwen3_5GatedDeltaNet):
    """Gated delta-net layer that resets its state at packed-row segment boundaries."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params=None,
        cache_position: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        seq_idx: Optional[torch.Tensor] = None,
        pad_repeats: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if pad_repeats is None:
            hidden_states = qwen3_5.apply_mask_to_padding_states(hidden_states, attention_mask)
        else:
            # The hidden states of GAM's internal gap are masked before *every*
            # linear layer, including physical batches of one packed row.
            hidden_states = hidden_states.masked_fill((pad_repeats > 0).unsqueeze(-1), 0)
        batch_size, seq_len, _ = hidden_states.shape

        if cu_seqlens is not None:
            if cache_params is not None:
                raise ValueError("A packed row cannot be combined with a cache.")
            if batch_size != 1:
                raise ValueError("A packed row must be passed as a batch of one sequence.")
            if not qwen3_5.is_fast_path_available or self.causal_conv1d_fn is None:
                raise RuntimeError(
                    "Packed rows need the flash-linear-attention and causal-conv1d kernels; "
                    "the pure-PyTorch fallback cannot separate packed samples."
                )

        use_precomputed_states = (
            cache_params is not None and cache_params.has_previous_state and seq_len == 1 and cache_position is not None
        )
        if cache_params is not None:
            conv_state = cache_params.conv_states[self.layer_idx]
            recurrent_state = cache_params.recurrent_states[self.layer_idx]

        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        if use_precomputed_states:
            mixed_qkv = self.causal_conv1d_update(
                mixed_qkv,
                conv_state,
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                self.activation,
            )
        else:
            if cache_params is not None:
                conv_state = F.pad(mixed_qkv, (self.conv_kernel_size - mixed_qkv.shape[-1], 0))
                cache_params.conv_states[self.layer_idx] = conv_state
            if self.causal_conv1d_fn is not None:
                mixed_qkv = self.causal_conv1d_fn(
                    x=mixed_qkv,
                    weight=self.conv1d.weight.squeeze(1),
                    bias=self.conv1d.bias,
                    activation=self.activation,
                    seq_idx=seq_idx,
                )
            else:
                mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)
        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

        beta = b.sigmoid()
        # Computed in float32: in half precision exp(A_log) can overflow.
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if pad_repeats is not None:
            # Only a fully flushed, bias-free convolution has zero q/k/v.
            # At that point r identical steps are pure decay exp(r * g).
            g = g * pad_repeats.clamp_min(1).unsqueeze(-1)
        if self.num_v_heads // self.num_k_heads > 1:
            query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

        if not use_precomputed_states:
            segment_kwargs = {"cu_seqlens": cu_seqlens} if cu_seqlens is not None else {}
            if cu_seqlens_cpu is not None:
                segment_kwargs["cu_seqlens_cpu"] = cu_seqlens_cpu
            core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
                **segment_kwargs,
            )
        else:
            core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache_params is not None,
                use_qk_l2norm_in_kernel=True,
            )

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = last_recurrent_state

        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)


class SegmentedDecoderLayer(Qwen3_5DecoderLayer):
    """Decoder layer that forwards packed-row segment boundaries to its linear attention."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values=None,
        cache_position: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        cu_seqlens = kwargs.pop("cu_seqlens", None)
        seq_idx = kwargs.pop("seq_idx", None)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                cache_position=cache_position,
                attention_mask=attention_mask,
                cu_seqlens=cu_seqlens,
                seq_idx=seq_idx,
                pad_repeats=kwargs.pop("pad_repeats", None),
                cu_seqlens_cpu=kwargs.pop("cu_seqlens_cpu", None),
            )
        elif self.layer_type == "full_attention":
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states


class GroundingTextModel(Qwen3_5TextModel):
    """Qwen3.5 text model with bidirectional full-attention layers and packed rows.

    Identical to `Qwen3_5TextModel` except that:

    * with `bidirectional_full_attention` (the default) the full-attention layers get a
      bidirectional mask and `is_causal=False`;
    * the text position ids are passed to every layer (the stock forward passes the
      3-D position ids, which the attention layers do not expect);
    * with `packed_cu_seqlens` the samples of a packed row are isolated in every layer.

    Bidirectional attention and packed rows are defined for full-sequence forward passes
    only, so caching and incremental decoding are rejected.
    """

    @qwen3_5.merge_with_config_defaults
    @qwen3_5.capture_outputs
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> Qwen3_5ModelOutputWithPast:
        bidirectional = kwargs.pop("bidirectional_full_attention", True)
        packed_cu_seqlens = kwargs.pop("packed_cu_seqlens", None)
        packed_max_seqlen = kwargs.pop("packed_max_seqlen", None)
        packed_sample_ids = kwargs.pop("packed_sample_ids", None)
        packed_pad_repeats = kwargs.pop("packed_pad_repeats", None)
        packed_attention_kwargs = kwargs.pop("packed_attention_kwargs", None)
        packed = packed_cu_seqlens is not None
        if packed_attention_kwargs is not None:
            key = getattr(self, "_packed_layout_key", None)
            if (not packed or key is None or not isinstance(packed_attention_kwargs, dict)
                    or set(packed_attention_kwargs) != {key} or packed_attention_kwargs[key] is None):
                raise ValueError("Custom packed attention requires an installed layout adapter")
        if bidirectional:
            use_cache = False

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if bidirectional or packed:
            if past_key_values is not None or use_cache:
                raise ValueError(
                    "ConCor runs full-sequence forward passes only: `past_key_values`, "
                    "`use_cache=True` and `generate()` are not supported."
                )

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = qwen3_5.Qwen3_5DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                device=inputs_embeds.device,
            )

        # Multimodal rotary positions: text, temporal, height, width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        linear_layer_kwargs = {}
        full_layer_kwargs = {}
        if not packed:
            # Transformers 5.3 takes cache positions here, 5.6 takes a cache.
            # Full-sequence encoding starts at zero under either API.
            if past_key_values is None:
                linear_attn_mask = None if attention_mask is None or torch.all(attention_mask == 1) else attention_mask
            else:
                linear_attn_mask = self._update_linear_attn_mask(attention_mask, cache_position)
            if bidirectional:
                full_attn_mask = create_bidirectional_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                )
            else:
                full_attn_mask = qwen3_5.create_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    cache_position=cache_position,
                    past_key_values=past_key_values,
                    position_ids=text_position_ids,
                )
        else:
            if inputs_embeds.shape[0] != 1:
                raise ValueError("A packed row must be passed as a batch of one sequence.")
            if attention_mask is not None:
                raise ValueError(
                    "A packed row must be passed with attention_mask=None: its padding tail is "
                    "a segment of its own, and a padding mask would make flash-attention drop "
                    "the segment boundaries."
                )
            if packed_max_seqlen is None or packed_sample_ids is None:
                raise ValueError("packed_cu_seqlens needs packed_max_seqlen and packed_sample_ids")
            row_length = inputs_embeds.shape[1]
            # The boundaries may arrive as a NumPy array (kept on the host through
            # DistributedDataParallel's input scattering) or as a tensor.
            packed_cu_seqlens = torch.as_tensor(packed_cu_seqlens)
            last_offset = int(packed_cu_seqlens[-1].item())
            if last_offset != row_length:
                raise ValueError(f"cu_seqlens[-1]={last_offset} != sequence length {row_length}")
            # flash-attention and the causal convolution read 32-bit boundaries, the gated
            # delta rule 64-bit ones.
            cu_seqlens = packed_cu_seqlens.to(device=inputs_embeds.device, dtype=torch.int32, non_blocking=True)
            linear_cu_seqlens = cu_seqlens.to(torch.long)
            linear_attn_mask = None
            linear_layer_kwargs = {"cu_seqlens": linear_cu_seqlens}
            if packed_pad_repeats is not None:
                if (packed_pad_repeats.shape != (1, row_length) or packed_attention_kwargs is None
                        or packed_sample_ids.shape != (1, row_length)):
                    raise ValueError("Compressed padding requires a row mask and a matching attention adapter")
                linear_layer_kwargs["pad_repeats"] = packed_pad_repeats
                linear_layer_kwargs["seq_idx"] = packed_sample_ids.to(dtype=torch.int32, device=cu_seqlens.device)
                linear_layer_kwargs["cu_seqlens_cpu"] = packed_cu_seqlens.to(device="cpu", dtype=torch.long)
            else:
                segment_lengths = linear_cu_seqlens[1:] - linear_cu_seqlens[:-1]
                linear_layer_kwargs["seq_idx"] = torch.repeat_interleave(
                    torch.arange(segment_lengths.numel(), device=cu_seqlens.device, dtype=torch.int32),
                    segment_lengths,
                    output_size=row_length,
                ).view(1, -1)

            if packed_attention_kwargs is not None:
                full_attn_mask = None
                full_layer_kwargs = dict(packed_attention_kwargs, cu_seq_lens_q=cu_seqlens)
            elif "flash" in str(self.config._attn_implementation):
                full_attn_mask = None
                full_layer_kwargs = {
                    "cu_seq_lens_q": cu_seqlens,
                    "cu_seq_lens_k": cu_seqlens,
                    "max_length_q": int(packed_max_seqlen),
                    "max_length_k": int(packed_max_seqlen),
                }
            elif bidirectional:
                full_attn_mask = create_bidirectional_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=None,
                    and_mask_function=same_sample_mask_function(packed_sample_ids),
                )
            else:
                full_attn_mask = qwen3_5.create_causal_mask(
                    config=self.config,
                    inputs_embeds=inputs_embeds,
                    attention_mask=None,
                    cache_position=cache_position,
                    past_key_values=None,
                    position_ids=text_position_ids,
                    and_mask_function=same_sample_mask_function(packed_sample_ids),
                )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            layer_kwargs = dict(kwargs)
            if decoder_layer.layer_type == "linear_attention":
                layer_mask = linear_attn_mask
                layer_kwargs.update(linear_layer_kwargs)
            else:
                layer_mask = full_attn_mask
                layer_kwargs.update(full_layer_kwargs)
                if bidirectional:
                    # Keep the attention backend from falling back to causal attention.
                    layer_kwargs["is_causal"] = False

            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=layer_mask,
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **layer_kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class PackedTextModel(GroundingTextModel):
    """Only use ConCor's row execution when a host task supplies segment offsets."""

    def forward(self, *args, **kwargs):
        if kwargs.get("packed_cu_seqlens") is None:
            return self._unpacked_forward(*args, **kwargs)
        return super().forward(*args, **kwargs)


class VisionPatchEmbed(Qwen3_5VisionPatchEmbed):
    """Patch embedding that is computed as one matrix product during training.

    The layer is a 3-D convolution whose kernel equals its stride, i.e. a linear map of the
    flattened patch. In training mode it is evaluated as a matrix product, which avoids
    building a cuDNN plan for every new number of patches (the dominant cost when the
    resolution varies from step to step). In evaluation mode the convolution itself runs.

    Both compute the same function but round differently in bfloat16. ConCor was trained
    with the matrix product and evaluated with the convolution, and the two modes keep
    exactly these numerics.
    """

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        weight = self.proj.weight  # (embed_dim, channels, temporal_patch, patch, patch)
        if not self.training:
            patches = hidden_states.view(
                -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
            )
            return self.proj(patches.to(dtype=weight.dtype)).view(-1, self.embed_dim)
        patch_values = self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
        patches = hidden_states.view(-1, patch_values)
        embeddings = F.linear(patches.to(dtype=weight.dtype), weight.view(self.embed_dim, -1), self.proj.bias)
        return embeddings.view(-1, self.embed_dim)


class GroundingBackbone(Qwen3_5Model):
    """Qwen3.5 vision-language model with ConCor's text model and patch embedding."""

    def __init__(self, config):
        super().__init__(config)
        self.adopt(self)

    @staticmethod
    def adopt(model: Qwen3_5Model) -> "GroundingBackbone":
        """Turn a loaded `Qwen3_5Model` into a `GroundingBackbone` in place.

        Only the classes change: the modules keep their weights and parameter names, so
        pretrained Qwen3.5 weights load unchanged.
        """
        model.__class__ = GroundingBackbone
        GroundingBackbone.adopt_text(model.language_model)
        model.visual.patch_embed.__class__ = VisionPatchEmbed
        return model

    @staticmethod
    def adopt_text(text_model: Qwen3_5TextModel, *, packed_only: bool = False) -> None:
        """Share the packed encoder without changing another task's vision tower."""
        if packed_only:
            if isinstance(text_model, PackedTextModel):
                raise ValueError("Packed text adapter already installed")
            text_model._unpacked_forward = text_model.forward
            # An instance-specific method must not shadow the packed dispatcher.
            text_model.__dict__.pop("forward", None)
        text_model.__class__ = PackedTextModel if packed_only else GroundingTextModel
        for layer in text_model.layers:
            layer.__class__ = SegmentedDecoderLayer
            if layer.layer_type == "linear_attention":
                layer.linear_attn.__class__ = SegmentedGatedDeltaNet
