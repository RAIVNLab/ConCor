from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vlm_grounding.data.gam.frame_grid import constrained_frame_decode

from .config import ModelConfig
from .post_backbone_pooling import pack_visual_tokens, pool_visual_outputs
from .spatial_pooler import (
    SpatialAttentionPooler,
    flatten_pooled_to_lm,
    unflatten_lm_to_temporal,
)

MOMENT_VIDEO_ATTENTION_TEMPERATURE = 0.1
INTERVAL_VIDEO_PARAMETER_NAMES = frozenset(
    {
        "interval_head.video_gate_proj.weight",
        "interval_head.video_up_proj.weight",
        "interval_head.correspondence_video_gate_proj.weight",
        "interval_head.correspondence_video_up_proj.weight",
        "interval_head.correspondence_video_norm.weight",
        "interval_head.correspondence_bilinear.weight",
    }
)
TEMPORAL_ANCHOR_PARAMETER_NAMES = frozenset(
    {"temporal_anchor_binding.projection.weight"}
)
INTERVAL_COMPATIBLE_INITIALIZATION_KEYS = (
    INTERVAL_VIDEO_PARAMETER_NAMES | TEMPORAL_ANCHOR_PARAMETER_NAMES
)
INTERVAL_ZERO_INITIALIZATION_KEYS = frozenset(
    {
        "interval_head.video_gate_proj.weight",
        "interval_head.video_up_proj.weight",
        "interval_head.correspondence_bilinear.weight",
        "temporal_anchor_binding.projection.weight",
    }
)
PRESENCE_CONTEXT_PARAMETER_NAMES = frozenset(
    {
        "presence_head.video_gate_proj.weight",
        "presence_head.video_up_proj.weight",
        "presence_head.anchor_gate_proj.weight",
        "presence_head.anchor_up_proj.weight",
        "presence_head.interval_gate_proj.weight",
        "presence_head.interval_up_proj.weight",
        "presence_head.global_gate_proj.weight",
        "presence_head.global_gate_proj.bias",
        "presence_head.global_up_proj.weight",
        "presence_head.global_up_proj.bias",
        "presence_head.global_norm.weight",
        "presence_head.global_scale",
    }
)
INTERVAL_COMPATIBLE_INITIALIZATION_KEYS = (
    INTERVAL_COMPATIBLE_INITIALIZATION_KEYS | PRESENCE_CONTEXT_PARAMETER_NAMES
)


@dataclass
class GroundingOutput:
    intervals: torch.Tensor
    presence_logits: torch.Tensor
    moment_hidden: Optional[torch.Tensor] = None
    temporal_attention: Optional[torch.Tensor] = None
    presence_global_scale: Optional[torch.Tensor] = None
    presence_local_global_cosine: Optional[torch.Tensor] = None
    # --- v36 gated boundary/membership head outputs. Every field defaults to
    # None; the v32 forward path never sets them, so a v32-mode GroundingOutput
    # is byte-identical to before v36 scaffolding (criterion/evaluator treat
    # None as "absent" and take the v32 branch). ---
    membership_logits: Optional[torch.Tensor] = None
    start_logits: Optional[torch.Tensor] = None
    end_logits: Optional[torch.Tensor] = None
    # Frame-version/v1: sub-bin offsets are removed. The fields stay as compat
    # placeholders (always None) so any historical consumer that references them
    # does not crash; nothing populates or reads them for training/decoding.
    start_offsets: Optional[torch.Tensor] = None
    end_offsets: Optional[torch.Tensor] = None
    temporal_mask: Optional[torch.Tensor] = None
    # Frame-version/v1 discrete decode outputs: the integer closed frame span
    # [pred_start_idx, pred_end_idx] per slot from the constrained argmax, and the
    # per-sample valid feature length T used to build the frame grid. These are
    # the authoritative predictions; ``intervals`` is the same span re-expressed
    # in normalized time [start/T, (end+1)/T] for the seconds submission files.
    pred_start_idx: Optional[torch.Tensor] = None
    pred_end_idx: Optional[torch.Tensor] = None
    temporal_valid_lengths: Optional[torch.Tensor] = None
    # --- Qwen-HC2F outputs (None on the non-HC2F path) ---
    aux_intervals: Optional[list] = None            # per-decoder-layer [B,K,2]
    local_start_logits: Optional[torch.Tensor] = None
    local_end_logits: Optional[torch.Tensor] = None
    local_start_positions: Optional[torch.Tensor] = None
    local_end_positions: Optional[torch.Tensor] = None


def configure_gam_text_model(text_model) -> None:
    """Make only Qwen3.5 full-attention layers bidirectional.

    Gated DeltaNet/linear-attention layers retain their pretrained causal path.
    Keep the native model and the Transformers registry defaults untouched.
    """
    import os
    from types import MethodType

    from transformers.masking_utils import create_bidirectional_mask

    from .efficient_sdpa import install

    if (os.environ.get("VTG_EFFICIENT_SDPA", "0") == "1"
            and text_model.config._attn_implementation == "sdpa"):
        install(text_model)

    def mask_singleton(module, args, kwargs):
        # The native kernel skips masking when B=1, even with logical padding.
        mask = kwargs.get("attention_mask")
        if mask is not None and mask.shape[0] == 1 and mask.shape[1] > 1:
            hidden = kwargs["hidden_states"]
            kwargs["hidden_states"] = (hidden * mask[:, :, None]).to(hidden.dtype)
        return args, kwargs

    for layer in text_model.layers:
        if layer.layer_type == "linear_attention":
            layer.linear_attn.register_forward_pre_hook(mask_singleton, with_kwargs=True)
    original_forward = type(text_model).forward
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    def patched_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        bidirectional = bool(kwargs.pop("bidirectional_full_attention", True))
        if not bidirectional:
            return original_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if past_key_values is not None or use_cache:
            raise ValueError(
                "Bidirectional full-attention is defined only for full-sequence forward passes; "
                "past_key_values/use_cache are unsupported."
            )
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if position_ids is None:
            position_ids = torch.arange(
                inputs_embeds.shape[1], device=inputs_embeds.device
            )
            position_ids = position_ids.view(1, 1, -1).expand(
                4, inputs_embeds.shape[0], -1
            )
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        # Full-sequence, no cache. The private 5.3 mask helper expects cache
        # positions, while 5.6 expects a cache object. Neither is needed here.
        linear_attention_mask = None if attention_mask is None or torch.all(attention_mask == 1) else attention_mask
        if os.environ.get("VTG_BROADCAST_MASK", "0") == "1" and self.config._attn_implementation == "sdpa" and (
            attention_mask is None or attention_mask.ndim == 2
        ):
            # Non-causal self attention only masks KEYS. Broadcasting [B,1,1,L]
            # is exactly the same mask as [B,1,L,L], without quadratic storage.
            # Keep the no-padding fast path eligible for Flash SDPA.
            full_attention_mask = (
                None if attention_mask is None or bool(attention_mask.bool().all())
                else attention_mask[:, None, None, :].bool()
            )
        else:
            full_attention_mask = create_bidirectional_mask(
                config=self.config,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_index, decoder_layer in enumerate(
            self.layers[: self.config.num_hidden_layers]
        ):
            is_linear = self.config.layer_types[layer_index] == "linear_attention"
            layer_kwargs = kwargs if is_linear else {**kwargs, "is_causal": False}
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=(
                    linear_attention_mask if is_linear else full_attention_mask
                ),
                position_ids=text_position_ids,
                past_key_values=None,
                use_cache=False,
                **layer_kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return qwen.Qwen3_5ModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )

    text_model.forward = MethodType(patched_forward, text_model)


class SwiGLUHead(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.norm = nn.RMSNorm(hidden_dim)
        self.output = nn.Linear(hidden_dim, output_dim, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        projected = F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        return self.output(self.norm(projected))


class PresenceContextHead(SwiGLUHead):
    """Two-head-compatible presence classifier with multimodal slot context.

    This remains the single Presence/Existence Head.  It consumes the moment
    hidden state, the exact per-slot video context used by the Interval Head,
    fixed anchor geometry and detached predicted interval geometry.  A pooled
    set feature is injected through a zero-initialized scalar residual so the
    first forward pass is strictly local while the global path can learn.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        anchor_features: torch.Tensor,
        *,
        use_video_context: bool,
        use_interval_geometry: bool,
        use_global_context: bool,
    ) -> None:
        super().__init__(input_dim, hidden_dim, output_dim)
        self.use_video_context = bool(use_video_context)
        self.use_interval_geometry = bool(use_interval_geometry)
        self.use_global_context = bool(use_global_context)
        self.register_buffer(
            "anchor_features",
            anchor_features.detach().float().clone(),
            persistent=False,
        )
        self.video_gate_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.video_up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.anchor_gate_proj = nn.Linear(2, hidden_dim, bias=False)
        self.anchor_up_proj = nn.Linear(2, hidden_dim, bias=False)
        self.interval_gate_proj = nn.Linear(2, hidden_dim, bias=False)
        self.interval_up_proj = nn.Linear(2, hidden_dim, bias=False)
        self.global_gate_proj = nn.Linear(2 * hidden_dim, hidden_dim, bias=True)
        self.global_up_proj = nn.Linear(2 * hidden_dim, hidden_dim, bias=True)
        self.global_norm = nn.RMSNorm(hidden_dim)
        self.global_scale = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        moment_hidden: torch.Tensor,
        video_context: torch.Tensor,
        predicted_intervals: torch.Tensor,
        *,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if moment_hidden.ndim != 3:
            raise ValueError("moment_hidden must be [B, K, H]")
        if video_context.shape != moment_hidden.shape:
            raise ValueError("video_context must match moment_hidden")
        if predicted_intervals.shape != (*moment_hidden.shape[:2], 2):
            raise ValueError("predicted_intervals must be [B, K, 2]")
        if moment_hidden.shape[1] != self.anchor_features.shape[0]:
            raise ValueError("slot count does not match the fixed anchor table")

        gate = self.gate_proj(moment_hidden)
        up = self.up_proj(moment_hidden)
        if self.use_video_context:
            gate = gate + self.video_gate_proj(video_context)
            up = up + self.video_up_proj(video_context)

        anchor = self.anchor_features.to(
            device=moment_hidden.device,
            dtype=moment_hidden.dtype,
        ).unsqueeze(0)
        gate = gate + self.anchor_gate_proj(anchor)
        up = up + self.anchor_up_proj(anchor)
        if self.use_interval_geometry:
            interval_geometry = torch.stack(
                (
                    predicted_intervals.detach().mean(dim=-1),
                    predicted_intervals.detach()[..., 1]
                    - predicted_intervals.detach()[..., 0],
                ),
                dim=-1,
            )
            gate = gate + self.interval_gate_proj(interval_geometry)
            up = up + self.interval_up_proj(interval_geometry)

        local_feature = self.norm(F.silu(gate) * up)
        global_feature = local_feature.new_zeros(local_feature.shape[0], local_feature.shape[-1])
        if self.use_global_context:
            pooled = torch.cat(
                (local_feature.amax(dim=1), local_feature.mean(dim=1)),
                dim=-1,
            )
            global_feature = self.global_norm(
                F.silu(self.global_gate_proj(pooled)) * self.global_up_proj(pooled)
            )
            fused_feature = local_feature + self.global_scale * global_feature[:, None, :]
        else:
            fused_feature = local_feature
        logits = self.output(fused_feature)
        if not return_diagnostics:
            return logits

        local_mean = local_feature.mean(dim=1)
        cosine = F.cosine_similarity(local_mean, global_feature, dim=-1).mean()
        diagnostics = {
            "global_scale": self.global_scale.detach().float(),
            "local_global_cosine": cosine.detach().float(),
        }
        return logits, diagnostics


class TemporalAnchorBinding(nn.Module):
    """Inject a fixed temporal identity into every moment/bridge token.

    The cells use the same coarse-to-fine ordering as the fixed-anchor loss:
    every level ``L`` contributes ``L`` uniform cells, followed by global
    ``[0, 1]`` cells when ``num_slots`` exceeds the pyramid size.  Each cell is
    represented by normalized ``[center, width]`` coordinates.

    Only the 2-to-H projection is learned.  It is deliberately zero initialized
    so a v24 checkpoint has bit-identical moment-token inputs immediately after
    loading; the explicit anchor identity becomes active through training.  The
    deterministic anchor table is non-persistent and therefore does not create
    a checkpoint compatibility key.
    """

    def __init__(
        self,
        hidden_size: int,
        num_slots: int,
        pyramid_levels: list[int] | tuple[int, ...],
    ) -> None:
        super().__init__()
        anchor_features = self.build_anchor_features(num_slots, pyramid_levels)
        self.register_buffer(
            "anchor_features",
            anchor_features,
            persistent=False,
        )
        self.projection = nn.Linear(2, hidden_size, bias=False)
        nn.init.zeros_(self.projection.weight)

    @staticmethod
    def build_anchor_features(
        num_slots: int,
        pyramid_levels: list[int] | tuple[int, ...],
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return fixed normalized ``[center, width]`` features with shape Kx2."""

        if num_slots < 1:
            raise ValueError("num_slots must be positive")
        levels = tuple(pyramid_levels)
        if not levels or any(
            not isinstance(level, int) or isinstance(level, bool) or level < 1
            for level in levels
        ):
            raise ValueError("pyramid_levels must contain positive integers")
        if len(set(levels)) != len(levels):
            raise ValueError("pyramid_levels must not contain duplicates")

        anchors: list[tuple[float, float]] = []
        for level in levels:
            anchors.extend((cell / level, (cell + 1) / level) for cell in range(level))
        if len(anchors) > num_slots:
            raise ValueError(
                f"Temporal anchor pyramid defines {len(anchors)} cells but "
                f"num_slots={num_slots}"
            )
        anchors.extend([(0.0, 1.0)] * (num_slots - len(anchors)))
        intervals = torch.tensor(anchors, device=device, dtype=dtype)
        centers = intervals.mean(dim=-1)
        widths = intervals[:, 1] - intervals[:, 0]
        return torch.stack((centers, widths), dim=-1)

    def forward(self, moment_tokens: torch.Tensor) -> torch.Tensor:
        if moment_tokens.ndim < 2 or moment_tokens.shape[-2:] != (
            self.anchor_features.shape[0],
            self.projection.out_features,
        ):
            raise ValueError(
                "moment_tokens must end in [num_slots, hidden_size], got "
                f"{tuple(moment_tokens.shape)}"
            )
        anchor_delta = self.projection(self.anchor_features)
        return moment_tokens + anchor_delta.to(
            device=moment_tokens.device,
            dtype=moment_tokens.dtype,
        )


class VideoConditionedSwiGLUHead(SwiGLUHead):
    """Interval head over both moment tokens and all output video tokens.

    The head first learns a dense ``[K, T]`` temporal correspondence between
    moment tokens and the complete output video-token sequence. A zero-init
    bilinear residual is added to the v22 cosine correspondence, so loading a
    v22 checkpoint preserves its interval output exactly at step zero. The
    resulting per-slot video context and the moment token jointly enter the
    existing SwiGLU interval regressor.
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int) -> None:
        super().__init__(input_dim, hidden_dim, output_dim)
        self.video_gate_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.video_up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.correspondence_video_gate_proj = nn.Linear(
            input_dim, hidden_dim, bias=False
        )
        self.correspondence_video_up_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        self.correspondence_video_norm = nn.RMSNorm(hidden_dim)
        self.correspondence_bilinear = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.video_gate_proj.weight)
        nn.init.zeros_(self.video_up_proj.weight)
        nn.init.zeros_(self.correspondence_bilinear.weight)

    @staticmethod
    def cosine_correspondence_logits(
        moment_hidden: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temperature: float = MOMENT_VIDEO_ATTENTION_TEMPERATURE,
    ) -> torch.Tensor:
        if moment_hidden.ndim != 3 or temporal_video_hidden.ndim != 3:
            raise ValueError("moment and temporal video hidden states must be rank 3")
        if (
            moment_hidden.shape[0] != temporal_video_hidden.shape[0]
            or moment_hidden.shape[-1] != temporal_video_hidden.shape[-1]
        ):
            raise ValueError(
                "moment and temporal video hidden states must share batch/hidden "
                f"dimensions, got {moment_hidden.shape} and "
                f"{temporal_video_hidden.shape}"
            )
        if not math.isfinite(temperature) or temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")

        normalized_moments = F.normalize(moment_hidden.float(), dim=-1, eps=1e-6)
        normalized_video = F.normalize(temporal_video_hidden.float(), dim=-1, eps=1e-6)
        return (
            torch.einsum(
                "bkh,bth->bkt",
                normalized_moments,
                normalized_video,
            )
            / temperature
        )

    def temporal_correspondence(
        self,
        moment_hidden: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temporal_video_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return pooled context, normalized attention, and pre-softmax logits."""

        base_logits = self.cosine_correspondence_logits(
            moment_hidden,
            temporal_video_hidden,
        )
        moment_feature = self.norm(
            F.silu(self.gate_proj(moment_hidden.float()))
            * self.up_proj(moment_hidden.float())
        )
        video_float = temporal_video_hidden.float()
        video_feature = self.correspondence_video_norm(
            F.silu(self.correspondence_video_gate_proj(video_float))
            * self.correspondence_video_up_proj(video_float)
        )
        transformed_moment = self.correspondence_bilinear(moment_feature)
        learned_residual = torch.einsum(
            "bkh,bth->bkt",
            transformed_moment,
            video_feature,
        ) / math.sqrt(moment_feature.shape[-1])
        logits = base_logits + learned_residual
        if temporal_video_mask is not None:
            if temporal_video_mask.shape != temporal_video_hidden.shape[:2]:
                raise ValueError(
                    "temporal_video_mask must match video [B, T], got "
                    f"{temporal_video_mask.shape}"
                )
            logits = logits.masked_fill(
                ~temporal_video_mask[:, None, :].bool(),
                torch.finfo(logits.dtype).min,
            )
        attention = F.softmax(logits, dim=-1)
        context = torch.einsum("bkt,bth->bkh", attention, video_float)
        return context, attention, logits

    def forward(
        self,
        moment_hidden: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temporal_video_mask: torch.Tensor | None = None,
        return_attention: bool = False,
        return_context: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        video_context, attention, _ = self.temporal_correspondence(
            moment_hidden,
            temporal_video_hidden,
            temporal_video_mask,
        )
        gate = self.gate_proj(moment_hidden) + self.video_gate_proj(video_context)
        up = self.up_proj(moment_hidden) + self.video_up_proj(video_context)
        projected = F.silu(gate) * up
        output = self.output(self.norm(projected))
        if return_attention and return_context:
            return output, attention, video_context
        if return_attention:
            return output, attention
        if return_context:
            return output, video_context
        return output


PRESENCE_POOLING_MODES = ("full_topr", "interval_topr", "interval_mean")
"""Where ``BoundaryMembershipHead`` reads its membership-derived presence logit from.

``full_topr`` is the shipped v36 behaviour and the default: the top-r mean of ``S_mem`` over
the WHOLE valid timeline.  Nothing ties those r bins to the ``[start, end]`` the same slot
goes on to predict, so a slot can be scored confident on evidence that lies outside its own
output.  The two interval-local modes pool only the bins inside that slot's own predicted
interval -- ``interval_topr`` the top-r mean of them, ``interval_mean`` their arithmetic mean.
"""


class BoundaryMembershipHead(nn.Module):
    """Frame-version/v1 discrete boundary/membership head.

    Builds three ``[B, K, T]`` cosine correspondence fields from each in-Qwen
    moment token ``m_k`` against every temporal frame ``f_t`` (house rule: K moment
    tokens live inside trainable Qwen; the backbone stays trainable)::

        S_role[b, k, t] = <norm(W_role^q m_k), norm(W_role^k f_t)> * exp(log_tau_role)

    for ``role in {membership, start, end}``.  Everything below runs in fp32
    (the caller wraps the call in ``autocast(enabled=False)``).

    Discrete frame selection (this is the whole change vs the v36 head):

    * **Boundary**: ``start_logits``/``end_logits`` are per-frame classification
      logits.  The predicted span is the CONSTRAINED ARGMAX over ``i <= j`` of
      ``start_logits[i] + end_logits[j]`` (:func:`frame_grid.constrained_frame_decode`),
      giving an integer closed frame span ``[start_idx, end_idx]``.  No
      soft-argmax, no sub-bin offset -- ``start_offset_proj``/``end_offset_proj``
      are deleted, and the same decode rule is used at train and eval time.
    * **Presence**: the raw membership logits are averaged over the slot's OWN
      predicted closed frame span ``[start_idx, end_idx]`` (a hard, non-
      differentiable frame mask), then passed through
      ``presence_scale * mean + presence_bias``.  The mean is differentiable
      w.r.t. ``membership_logits`` (gradient flows into the membership branch:
      "raise membership inside the frames you predict"); it deliberately does
      not route gradient into start/end.  No GT is used by pooling.

    ``intervals`` is returned as ``[B, K, 2]`` in normalized time,
    ``[start_idx / T_valid, (end_idx + 1) / T_valid]`` -- the closed frame span
    re-expressed as a time extent, used only for the seconds submission files.
    Masking follows the ``masked_fill(~mask[:, None, :], finfo.min)`` convention.
    """

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        temperature: float,
        offset_range: float,
        presence_topr: int,
        presence_bias_init: float,
        presence_pooling: str = "full_topr",
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        # Compat: kept only so the (unchanged) constructor signature still
        # accepts the historical config values. Frame-v1 never uses an offset
        # range or a pooling MODE -- pooling is always the discrete predicted
        # frame span. They participate in no computation.
        self.offset_range = float(offset_range)
        self.presence_topr = int(presence_topr)
        self.presence_pooling = str(presence_pooling)
        if self.presence_pooling not in PRESENCE_POOLING_MODES:
            raise ValueError(
                "presence_pooling must be one of "
                f"{sorted(PRESENCE_POOLING_MODES)}, got {presence_pooling!r}"
            )
        self._base_log_tau = math.log(1.0 / float(temperature))
        self._presence_bias_init = float(presence_bias_init)

        # Per-role moment (query) and video (key) projections into the shared
        # correspondence space.
        self.mem_moment_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.mem_video_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.start_moment_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.start_video_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.end_moment_proj = nn.Linear(hidden_size, head_dim, bias=False)
        self.end_video_proj = nn.Linear(hidden_size, head_dim, bias=False)

        # Learnable per-role temperature (init to 1/temperature like the v32 core).
        self.log_tau_mem = nn.Parameter(torch.tensor(self._base_log_tau))
        self.log_tau_start = nn.Parameter(torch.tensor(self._base_log_tau))
        self.log_tau_end = nn.Parameter(torch.tensor(self._base_log_tau))

        # Frame-v1: start_offset_proj / end_offset_proj are DELETED (the whole
        # sub-bin offset branch is removed), so they cannot form an extra training
        # term or receive an optimizer state.

        # Membership-derived presence affine (bias init to the v32 positive prior).
        self.presence_scale = nn.Parameter(torch.ones(()))
        self.presence_bias = nn.Parameter(torch.tensor(self._presence_bias_init))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            self.log_tau_mem.fill_(self._base_log_tau)
            self.log_tau_start.fill_(self._base_log_tau)
            self.log_tau_end.fill_(self._base_log_tau)
            self.presence_scale.fill_(1.0)
            self.presence_bias.fill_(self._presence_bias_init)

    @staticmethod
    def _field(
        moment_proj: nn.Linear,
        video_proj: nn.Linear,
        log_tau: torch.Tensor,
        moment_hidden: torch.Tensor,
        video_hidden: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        query = F.normalize(moment_proj(moment_hidden), dim=-1, eps=1e-6)
        key = F.normalize(video_proj(video_hidden), dim=-1, eps=1e-6)
        logits = torch.einsum("bkd,btd->bkt", query, key) * log_tau.exp()
        if valid_mask is not None:
            logits = logits.masked_fill(
                ~valid_mask[:, None, :].bool(),
                torch.finfo(logits.dtype).min,
            )
        return logits

    def forward(
        self,
        moment_hidden: torch.Tensor,
        video_hidden: torch.Tensor,
        temporal_video_mask: torch.Tensor | None,
        decode: str,
    ) -> dict[str, torch.Tensor]:
        moment_hidden = moment_hidden.float()
        video_hidden = video_hidden.float()
        batch_size, num_slots, _ = moment_hidden.shape
        num_frames = video_hidden.shape[1]
        device = moment_hidden.device
        dtype = moment_hidden.dtype

        membership_logits = self._field(
            self.mem_moment_proj, self.mem_video_proj, self.log_tau_mem,
            moment_hidden, video_hidden, temporal_video_mask,
        )
        start_logits = self._field(
            self.start_moment_proj, self.start_video_proj, self.log_tau_start,
            moment_hidden, video_hidden, temporal_video_mask,
        )
        end_logits = self._field(
            self.end_moment_proj, self.end_video_proj, self.log_tau_end,
            moment_hidden, video_hidden, temporal_video_mask,
        )

        if temporal_video_mask is not None:
            valid = temporal_video_mask.to(dtype)
        else:
            valid = torch.ones(batch_size, num_frames, device=device, dtype=dtype)
        valid_bool = valid.bool()
        t_valid = valid.sum(dim=1).clamp(min=1.0)                     # [B] float
        frame_index = torch.arange(num_frames, device=device)        # [T] long

        # --- Discrete constrained boundary decode (Frame-v1). ---
        # ``decode`` is accepted for signature compatibility but ignored: the
        # frame head ALWAYS uses the constrained integer argmax, identical at
        # train and eval time. No soft-argmax, no offset.
        del decode
        start_idx, end_idx = constrained_frame_decode(
            start_logits, end_logits, valid_bool
        )                                                             # [B, K] long each
        # Normalized time extent of the closed frame span, only for the seconds
        # submission files. Uses the per-sample valid length T (front-aligned).
        start_norm = (start_idx.to(dtype) / t_valid[:, None]).clamp(0.0, 1.0)
        end_norm = ((end_idx.to(dtype) + 1.0) / t_valid[:, None]).clamp(0.0, 1.0)
        intervals = torch.stack((start_norm, end_norm), dim=-1)       # [B, K, 2]

        # --- Presence: mean of raw membership logits over the slot's OWN
        # predicted closed frame span [start_idx, end_idx]. Hard (non-diff) mask,
        # but the mean is differentiable w.r.t. membership_logits so Presence
        # loss backprops into the membership branch. No GT is used. ---
        inside = (
            valid_bool[:, None, :]
            & (frame_index[None, None, :] >= start_idx[..., None])
            & (frame_index[None, None, :] <= end_idx[..., None])
        )                                                             # [B, K, T] bool
        # Neutralise padded columns' finfo.min sentinel to a finite 0.0.
        values = torch.where(
            valid_bool[:, None, :], membership_logits, torch.zeros_like(membership_logits)
        )
        counts = inside.sum(dim=-1).clamp(min=1).to(dtype)            # >= 1 by construction
        pooled = (values * inside.to(dtype)).sum(dim=-1) / counts     # [B, K]
        presence_membership = self.presence_scale * pooled + self.presence_bias

        return {
            "intervals": intervals,
            "presence_membership": presence_membership,
            "membership_logits": membership_logits,
            "start_logits": start_logits,
            "end_logits": end_logits,
            "pred_start_idx": start_idx,
            "pred_end_idx": end_idx,
            "temporal_valid_lengths": t_valid.round().long(),
            "temporal_mask": valid_bool,
        }


class Qwen35MomentGrounder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        from transformers import Qwen3_5ForConditionalGeneration

        self.backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
            config.pretrained_path,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation=config.attention_implementation,
        )
        if config.bidirectional_full_attention:
            configure_gam_text_model(self.backbone.model.language_model)
        self.backbone.config.use_cache = False
        hidden_size = int(self.backbone.config.text_config.hidden_size)
        self.num_slots = int(config.num_slots)
        self.moment_tokens = nn.Parameter(torch.empty(self.num_slots, hidden_size))
        self.temporal_anchor_binding: TemporalAnchorBinding | None
        if bool(getattr(config, "use_temporal_anchor_embedding", False)):
            self.temporal_anchor_binding = TemporalAnchorBinding(
                hidden_size=hidden_size,
                num_slots=self.num_slots,
                pyramid_levels=getattr(
                    config,
                    "temporal_anchor_levels",
                    [1, 2, 4, 8, 16],
                ),
            )
        else:
            # Ablation ab03 (no slot-input anchor projection): the 2->H projection
            # does NOT exist in this model. BASE constructs TemporalAnchorBinding
            # here -- its nn.Linear(2,H,bias=False) draws 2*H kaiming values from the
            # RNG -- BEFORE the Heads, moment_tokens init and Pooler. Simply skipping
            # it would shift the RNG stream and change every downstream module's
            # initialization. To keep this a true single-variable ablation, construct
            # an identical binding to consume the SAME initialization RNG, then
            # discard it: it is never assigned to self, so it is not registered as a
            # submodule and never enters forward / optimizer / state_dict.
            _rng_align_binding = TemporalAnchorBinding(
                hidden_size=hidden_size,
                num_slots=self.num_slots,
                pyramid_levels=getattr(
                    config,
                    "temporal_anchor_levels",
                    [1, 2, 4, 8, 16],
                ),
            )
            del _rng_align_binding
            self.temporal_anchor_binding = None
        self.interval_head = VideoConditionedSwiGLUHead(
            hidden_size,
            config.head_dim,
            2,
        )
        presence_anchor_features = TemporalAnchorBinding.build_anchor_features(
            self.num_slots,
            getattr(config, "temporal_anchor_levels", [1, 2, 4, 8, 16]),
        )
        self.presence_head = PresenceContextHead(
            hidden_size,
            config.head_dim,
            1,
            presence_anchor_features,
            use_video_context=getattr(config, "presence_use_video_context", False),
            use_interval_geometry=getattr(
                config, "presence_use_interval_geometry", False
            ),
            use_global_context=getattr(config, "presence_use_global_context", False),
        )
        self._reset_new_parameters()

        # --- v36 gated boundary/membership head. Constructed ONLY when enabled,
        # and strictly AFTER _reset_new_parameters() so the v32 parameter-init
        # RNG stream is untouched in "none" mode (=> byte-identical G0). ---
        self.v36_boundary_head: BoundaryMembershipHead | None
        if config.v36_head != "none":
            presence_probability = config.initial_presence_probability
            presence_bias_init = math.log(
                presence_probability / (1.0 - presence_probability)
            )
            self.v36_boundary_head = BoundaryMembershipHead(
                hidden_size=hidden_size,
                head_dim=config.head_dim,
                temperature=config.v36_temperature,
                offset_range=config.v36_offset_range,
                presence_topr=config.v36_presence_topr,
                presence_bias_init=presence_bias_init,
                presence_pooling=getattr(
                    config, "v36_presence_pooling", "full_topr"
                ),
            )
        else:
            self.v36_boundary_head = None

        # --- Qwen-HC2F modules (FD2/FD3); not built when FD0/FD1 are off, consistent with the S4/S1 controls ---
        self.set_decoder = None
        self.local_refiner = None
        self.hc2f_presence_head = None
        if getattr(config, "set_decoder_enabled", False):
            from .hc2f import (
                IntervalConditionedPresenceHead,
                LocalStartEndRefiner,
                TemporalSetDecoder,
            )
            _levels = getattr(config, "temporal_anchor_levels", [1, 2, 4, 8, 16])
            _cs: list[float] = []
            for _L in _levels:
                _cs += [(i + 0.5) / _L for i in range(_L)]
            _cs.append(0.5)  # global [0,1] anchor center
            while len(_cs) < self.num_slots:
                _cs.append(0.5)
            anchor_centers = torch.tensor(_cs[: self.num_slots], dtype=torch.float32)
            _dim = int(config.set_decoder_dim)
            self.set_decoder = TemporalSetDecoder(
                hidden_size=hidden_size, num_slots=self.num_slots,
                anchor_centers=anchor_centers, dim=_dim,
                num_layers=int(config.set_decoder_layers),
                num_heads=int(config.set_decoder_heads),
                ffn=int(config.set_decoder_ffn),
                dropout=float(config.set_decoder_dropout),
            )
            if getattr(config, "local_refiner_enabled", False):
                self.local_refiner = LocalStartEndRefiner(_dim, int(config.local_refiner_positions))
            if getattr(config, "presence_use_interval_conditioned", False):
                self.hc2f_presence_head = IntervalConditionedPresenceHead(
                    _dim, use_global=True, init_prob=float(config.initial_presence_probability))
            # FD2/FD3 go through _hc2f_forward and never call the v32 interval_head / presence_head.
            # Freeze them to satisfy the "no inactive trainable parameters" check and keep the trainable count of
            # parameter_summary accurate; the backbone (Qwen language) and vision freezing policy is unaffected.
            for _p in self.interval_head.parameters():
                _p.requires_grad = False
            for _p in self.presence_head.parameters():
                _p.requires_grad = False

        self._vision_is_frozen = bool(config.freeze_vision)
        if self._vision_is_frozen:
            for parameter in self.backbone.model.visual.parameters():
                parameter.requires_grad = False
            self.backbone.model.visual.eval()

        # --- Trainable spatial attention pooler (attention-pooling K1/K4 arm) ---
        # Constructed LAST, strictly after _reset_new_parameters() and after the v36 head's
        # reset_parameters(), so every pre-existing module draws exactly the RNG the reference
        # recipe drew: adding the pooler cannot perturb the grounding head's initialisation.
        #
        # It is deliberately a TOP-LEVEL attribute, i.e. OUTSIDE self.backbone.model.visual.
        # freeze_vision above is scoped to that submodule's parameters(), so the pooler is not
        # caught by it and stays trainable while the vision tower stays frozen.  (In this cache
        # path the vision tower is never even called -- its output is what the cache stores.)
        self.spatial_pooler: SpatialAttentionPooler | None = None
        if bool(getattr(config, "spatial_pooler_enabled", False)):
            self.spatial_pooler = SpatialAttentionPooler(
                dim=hidden_size,
                num_queries=int(config.spatial_pooler_num_queries),
                num_heads=int(config.spatial_pooler_num_heads),
                ffn_dim=int(config.spatial_pooler_ffn_dim),
                layer_norm_eps=float(config.spatial_pooler_layer_norm_eps),
                query_init_std=float(config.spatial_pooler_query_init_std),
                compute_dtype=str(config.spatial_pooler_compute_dtype),
                time_chunk=int(config.spatial_pooler_time_chunk),
                use_checkpoint=bool(config.spatial_pooler_gradient_checkpointing),
                input_residual=str(config.spatial_pooler_input_residual),
            )
            self.spatial_pooler.to(
                dtype={"float32": torch.float32,
                       "bfloat16": torch.bfloat16,
                       "float16": torch.float16}[str(config.spatial_pooler_param_dtype)]
            )
            # Diagnostic mean warm-start: make the pooler reproduce a uniform spatial average at
            # step 0 (on-manifold) instead of the cold random projection. Applied here at fresh
            # construction; on --resume, load_state_dict overwrites these weights with the
            # trained ones, so this only affects a from-scratch run.
            if bool(getattr(config, "spatial_pooler_mean_warmstart", False)):
                self.spatial_pooler.apply_mean_warmstart(
                    mode=str(config.spatial_pooler_mean_warmstart_mode)
                )

        # Backbone freezing is applied by the trainer (see freeze_backbone_for_training below),
        # not here: it is a training-time behaviour and must stay out of ModelConfig so the
        # checkpoint's stored model block keeps matching the frozen eval configs exactly.
        if config.gradient_checkpointing:
            self.backbone.gradient_checkpointing_enable()

    @property
    def num_spatial_queries(self) -> int:
        """K -- spatial tokens the pooler emits per temporal token (1 when no pooler)."""
        return 1 if self.spatial_pooler is None else self.spatial_pooler.num_queries

    def _reset_new_parameters(self) -> None:
        nn.init.normal_(self.moment_tokens, mean=0.0, std=0.02)
        for module in self.interval_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.normal_(self.interval_head.output.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.interval_head.video_gate_proj.weight)
        nn.init.zeros_(self.interval_head.video_up_proj.weight)
        nn.init.zeros_(self.interval_head.correspondence_bilinear.weight)
        width_probability = self.config.initial_width
        width_bias = math.log(width_probability / (1.0 - width_probability))
        with torch.no_grad():
            self.interval_head.output.bias.copy_(
                torch.tensor(
                    [0.0, width_bias], dtype=self.interval_head.output.bias.dtype
                )
            )

        self.reset_presence_head_parameters()

    def reset_presence_head_parameters(self) -> None:
        """Freshly initialize the complete presence head.

        v25 intentionally discards the v24 presence classifier after loading a
        checkpoint because its group-balanced objective concentrated logits near
        0.5.  Keeping the reset here makes that operation explicit, testable,
        and independent from the interval head and Qwen backbone.
        """

        for module in self.presence_head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.RMSNorm):
                nn.init.ones_(module.weight)
        nn.init.normal_(self.presence_head.output.weight, mean=0.0, std=0.01)
        if hasattr(self.presence_head, "global_scale"):
            nn.init.zeros_(self.presence_head.global_scale)
        presence_probability = self.config.initial_presence_probability
        presence_bias = math.log(presence_probability / (1.0 - presence_probability))
        nn.init.constant_(self.presence_head.output.bias, presence_bias)

    def reset_interval_output_parameters(self) -> None:
        """Reset only the final interval projection for anchor-relative v27-B."""

        nn.init.normal_(self.interval_head.output.weight, mean=0.0, std=0.01)
        if self.config.interval_decode_mode == "anchor_relative":
            nn.init.zeros_(self.interval_head.output.bias)
        else:
            width_probability = self.config.initial_width
            width_bias = math.log(width_probability / (1.0 - width_probability))
            with torch.no_grad():
                self.interval_head.output.bias.copy_(
                    self.interval_head.output.bias.new_tensor([0.0, width_bias])
                )

    def train(self, mode: bool = True):
        super().train(mode)
        if self._vision_is_frozen:
            self.backbone.model.visual.eval()
        return self

    def decode_intervals(self, raw_intervals: torch.Tensor) -> torch.Tensor:
        if self.config.interval_decode_mode == "absolute":
            width = torch.sigmoid(raw_intervals[..., 1])
            start = (1.0 - width) * torch.sigmoid(raw_intervals[..., 0])
            end = start + width
            return torch.stack((start, end), dim=-1)
        if self.config.interval_decode_mode != "anchor_relative":
            raise ValueError(
                f"Unsupported interval decode mode: {self.config.interval_decode_mode}"
            )

        anchor = self.presence_head.anchor_features.to(
            device=raw_intervals.device,
            dtype=raw_intervals.dtype,
        )
        anchor_center = anchor[:, 0].unsqueeze(0)
        anchor_width = anchor[:, 1].unsqueeze(0)
        center = anchor_center + 0.5 * anchor_width * torch.tanh(
            raw_intervals[..., 0]
        )
        width = anchor_width * torch.exp(raw_intervals[..., 1].clamp(-2.3, 2.3))
        start = (center - 0.5 * width).clamp(0.0, 1.0)
        end = (center + 0.5 * width).clamp(0.0, 1.0)
        return torch.stack((start, end), dim=-1)

    def _joint_encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        moment_mask: torch.Tensor,
        pixel_values_videos: torch.Tensor,
        video_grid_thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model = self.backbone.model
        inputs_embeds = model.get_input_embeddings()(input_ids)

        video_outputs = model.get_video_features(
            pixel_values_videos,
            video_grid_thw,
            return_dict=True,
        )
        video_embeds = torch.cat(video_outputs.pooler_output, dim=0).to(
            device=inputs_embeds.device,
            dtype=inputs_embeds.dtype,
        )
        _, video_mask = model.get_placeholder_mask(
            input_ids,
            inputs_embeds=inputs_embeds,
            video_features=video_embeds,
        )
        inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        batch_size = input_ids.shape[0]
        if not torch.all(moment_mask.sum(dim=1) == self.num_slots):
            raise ValueError(
                "Each sample must contain exactly num_slots moment positions"
            )
        moment_tokens = self.moment_tokens
        if self.temporal_anchor_binding is not None:
            moment_tokens = self.temporal_anchor_binding(moment_tokens)
        expanded_moments = moment_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        expanded_moments = expanded_moments.to(inputs_embeds.dtype)
        moment_scatter_mask = moment_mask.unsqueeze(-1).expand_as(inputs_embeds)
        inputs_embeds = inputs_embeds.masked_scatter(
            moment_scatter_mask,
            expanded_moments.reshape(-1),
        )

        position_ids = model.compute_3d_position_ids(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_grid_thw=None,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            past_key_values=None,
            mm_token_type_ids=mm_token_type_ids,
        )
        outputs = model.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            bidirectional_full_attention=self.config.bidirectional_full_attention,
        )
        if video_mask.ndim == 3:
            video_token_mask = video_mask[..., 0]
        elif video_mask.ndim == 2:
            video_token_mask = video_mask
        else:
            raise ValueError(
                "Qwen video placeholder mask must be [B, L] or [B, L, H], "
                f"got {video_mask.shape}"
            )
        if video_token_mask.shape != input_ids.shape:
            raise ValueError(
                "Qwen video placeholder mask must match input_ids, got "
                f"{video_token_mask.shape} and {input_ids.shape}"
            )
        video_token_mask = video_token_mask.bool()
        return outputs.last_hidden_state, video_token_mask

    @staticmethod
    def aggregate_temporal_video_hidden(
        hidden_states: torch.Tensor,
        video_token_mask: torch.Tensor,
        video_grid_thw: torch.Tensor,
        spatial_merge_size: int,
    ) -> torch.Tensor:
        """Spatially average final LM video tokens into ``[B, T, H]``."""

        if hidden_states.ndim != 3:
            raise ValueError(
                f"hidden_states must be [B, L, H], got {hidden_states.shape}"
            )
        if video_token_mask.shape != hidden_states.shape[:2]:
            raise ValueError(
                "video_token_mask must match hidden_states [B, L], got "
                f"{video_token_mask.shape}"
            )
        if video_grid_thw.shape != (hidden_states.shape[0], 3):
            raise ValueError(
                f"video_grid_thw must be [B, 3], got {video_grid_thw.shape}"
            )
        if spatial_merge_size < 1:
            raise ValueError("spatial_merge_size must be positive")

        temporal_features: list[torch.Tensor] = []
        temporal_steps: int | None = None
        for batch_index, grid in enumerate(video_grid_thw.detach().cpu().tolist()):
            grid_t, grid_h, grid_w = (int(value) for value in grid)
            if grid_t < 1 or grid_h < 1 or grid_w < 1:
                raise ValueError(
                    f"Invalid video grid at batch {batch_index}: "
                    f"{[grid_t, grid_h, grid_w]}"
                )
            if grid_h % spatial_merge_size or grid_w % spatial_merge_size:
                raise ValueError(
                    "Video grid spatial dimensions must be divisible by "
                    f"spatial_merge_size={spatial_merge_size}: "
                    f"{[grid_t, grid_h, grid_w]}"
                )
            spatial_tokens = (grid_h // spatial_merge_size) * (
                grid_w // spatial_merge_size
            )
            expected_tokens = grid_t * spatial_tokens
            sample_tokens = hidden_states[
                batch_index,
                video_token_mask[batch_index].bool(),
            ]
            if sample_tokens.shape[0] != expected_tokens:
                raise ValueError(
                    f"Video token count mismatch at batch {batch_index}: "
                    f"mask selected {sample_tokens.shape[0]}, expected "
                    f"{expected_tokens} from grid {[grid_t, grid_h, grid_w]}"
                )
            if temporal_steps is None:
                temporal_steps = grid_t
            elif grid_t != temporal_steps:
                raise ValueError(
                    "All videos in a batch must have the same temporal grid; "
                    f"got {temporal_steps} and {grid_t}"
                )
            temporal_features.append(
                sample_tokens.reshape(
                    grid_t,
                    spatial_tokens,
                    hidden_states.shape[-1],
                ).mean(dim=1)
            )
        return torch.stack(temporal_features, dim=0)

    @staticmethod
    def attend_moments_to_video(
        moment_hidden: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temperature: float = MOMENT_VIDEO_ATTENTION_TEMPERATURE,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cosine-attend each moment slot over temporal output video tokens."""

        moment_float = moment_hidden.float()
        video_float = temporal_video_hidden.float()
        logits = VideoConditionedSwiGLUHead.cosine_correspondence_logits(
            moment_float,
            video_float,
            temperature,
        )
        attention = F.softmax(logits, dim=-1)
        context = torch.einsum("bkt,bth->bkh", attention, video_float)
        return context, attention

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        moment_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
        precomputed_video_features: torch.Tensor | None = None,
        precomputed_video_mask: torch.Tensor | None = None,
        spatial_video_tokens: list[torch.Tensor] | None = None,
        spatial_video_index: torch.Tensor | None = None,
        spatial_video_lengths: torch.Tensor | None = None,
        spatial_pad_steps: int | None = None,
        spatial_pad_tokens: int | None = None,
        return_hidden: bool = False,
    ) -> GroundingOutput:
        if spatial_video_tokens is not None or precomputed_video_features is not None:
            if any(
                value is not None
                for value in (mm_token_type_ids, pixel_values_videos, video_grid_thw)
            ):
                raise ValueError("cached and raw-video inputs are mutually exclusive")
            if spatial_video_tokens is not None and precomputed_video_features is not None:
                raise ValueError(
                    "spatial_video_tokens (raw [T, S, 1024]) and precomputed_video_features "
                    "(pre-pooled [T, 1024]) are mutually exclusive"
                )
            model = self.backbone.model
            text_moment_embeds = model.get_input_embeddings()(input_ids)
            batch_size = input_ids.shape[0]
            moment_tokens = self.moment_tokens
            if self.temporal_anchor_binding is not None:
                moment_tokens = self.temporal_anchor_binding(moment_tokens)
            expanded_moments = moment_tokens.unsqueeze(0).expand(batch_size, -1, -1)
            text_moment_embeds = text_moment_embeds.masked_scatter(
                moment_mask.unsqueeze(-1).expand_as(text_moment_embeds),
                expanded_moments.to(text_moment_embeds.dtype).reshape(-1),
            )

            if spatial_video_tokens is not None:
                # --- trainable spatial attention pooling over raw [T, S, 1024] tokens ---
                if self.spatial_pooler is None:
                    raise ValueError(
                        "spatial_video_tokens supplied but model.spatial_pooler_enabled is "
                        "false; refusing to fall back to a spatial mean"
                    )
                lengths = spatial_video_lengths
                if torch.is_tensor(lengths):
                    lengths = [int(value) for value in lengths.tolist()]
                if self.training and getattr(self, "packing_kernel", None) is not None:
                    from .sequence_packing import packed_features
                    features = packed_features(
                        self, text_moment_embeds, attention_mask, moment_mask, spatial_video_tokens,
                        lengths, spatial_video_index, spatial_pad_tokens, spatial_pad_steps,
                    )
                    if features is not None:
                        moment, video, mask = features
                        with torch.autocast(device_type=moment.device.type, enabled=False):
                            return self._v36_forward(moment.float(), video, mask, return_hidden)
                if self.config.spatial_pooler_position == "post_backbone":
                    lm_video_tokens, lm_video_mask, visual_layouts = pack_visual_tokens(
                        spatial_video_tokens, lengths, spatial_video_index, spatial_pad_tokens
                    )
                else:
                    pooled, temporal_mask = self.spatial_pooler.pool_ragged_batch(
                        spatial_video_tokens,
                        spatial_lengths=lengths,
                        index_map=spatial_video_index,
                        pad_to_steps=spatial_pad_steps,
                    )
                    num_steps = int(pooled.shape[1])
                    num_queries = int(pooled.shape[2])
                    lm_video_tokens, lm_video_mask = flatten_pooled_to_lm(pooled, temporal_mask)
                video_embeds = lm_video_tokens.to(text_moment_embeds.dtype)
            else:
                if precomputed_video_mask is None:
                    raise ValueError("cached video features require precomputed_video_mask")
                num_steps = int(precomputed_video_features.shape[1])
                num_queries = 1
                temporal_mask = precomputed_video_mask.bool()
                lm_video_mask = precomputed_video_mask
                video_embeds = precomputed_video_features.to(text_moment_embeds.dtype)

            combined_embeds = torch.cat((video_embeds, text_moment_embeds), dim=1)
            combined_attention = torch.cat(
                (lm_video_mask.to(attention_mask.dtype), attention_mask),
                dim=1,
            )
            outputs = model.language_model(
                input_ids=None,
                inputs_embeds=combined_embeds,
                position_ids=None,
                attention_mask=combined_attention,
                use_cache=False,
                bidirectional_full_attention=self.config.bidirectional_full_attention,
            )
            video_length = video_embeds.shape[1]          # == T*K
            visual_hidden = outputs.last_hidden_state[:, :video_length]
            if spatial_video_tokens is not None:
                # Restore [B, T, K, D] and mean over K -> [B, T, D].  All K spatial tokens went
                # THROUGH the LM; this reduction is applied strictly to the LM's output.  For
                # K=1 the mean is the identity, and K=1 deliberately takes the same code path.
                if self.config.spatial_pooler_position == "post_backbone":
                    temporal_video_hidden, temporal_mask = pool_visual_outputs(
                        self.spatial_pooler, visual_hidden, visual_layouts, spatial_pad_steps
                    )
                else:
                    temporal_video_hidden = unflatten_lm_to_temporal(
                        visual_hidden, num_steps, num_queries
                    )
            else:
                temporal_video_hidden = visual_hidden
            combined_moment_mask = torch.cat(
                (
                    torch.zeros_like(lm_video_mask, dtype=torch.bool),
                    moment_mask,
                ),
                dim=1,
            )
            moment_hidden = outputs.last_hidden_state[combined_moment_mask].reshape(
                batch_size, self.num_slots, -1
            )
            # The grounding head's temporal length is always the ORIGINAL T, never T*K: it
            # builds pos_t = (t + 0.5) / T_valid, so a T*K-length mask would corrupt every
            # time coordinate, boundary offset and duration normalisation.
            temporal_video_mask = temporal_mask
        else:
            if any(
                value is None
                for value in (mm_token_type_ids, pixel_values_videos, video_grid_thw)
            ):
                raise ValueError("raw-video mode requires mm/video inputs")
            hidden_states, video_token_mask = self._joint_encode(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mm_token_type_ids=mm_token_type_ids,
                moment_mask=moment_mask,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
            )
            moment_hidden = hidden_states[moment_mask].reshape(
                input_ids.shape[0], self.num_slots, -1
            )
            temporal_video_hidden = self.aggregate_temporal_video_hidden(
                hidden_states,
                video_token_mask,
                video_grid_thw,
                int(self.backbone.model.visual.spatial_merge_size),
            )
            temporal_video_mask = None
        # Keep the small regression/classification heads and the loss in fp32.
        moment_hidden_fp32 = moment_hidden.float()
        with torch.autocast(device_type=moment_hidden.device.type, enabled=False):
            if self.set_decoder is not None:
                return self._hc2f_forward(
                    moment_hidden_fp32,
                    temporal_video_hidden,
                    temporal_video_mask,
                    return_hidden=return_hidden,
                )
            if self.v36_boundary_head is not None:
                return self._v36_forward(
                    moment_hidden_fp32,
                    temporal_video_hidden,
                    temporal_video_mask,
                    return_hidden=return_hidden,
                )
            raw_intervals, temporal_attention, video_context = self.interval_head(
                moment_hidden_fp32,
                temporal_video_hidden,
                temporal_video_mask,
                return_attention=True,
                return_context=True,
            )
            intervals = self.decode_intervals(raw_intervals)
            presence_output, presence_diagnostics = self.presence_head(
                moment_hidden_fp32,
                video_context,
                intervals,
                return_diagnostics=True,
            )
            presence_logits = presence_output.squeeze(-1)
        return GroundingOutput(
            intervals=intervals,
            presence_logits=presence_logits,
            moment_hidden=moment_hidden if return_hidden else None,
            temporal_attention=(temporal_attention if return_hidden else None),
            presence_global_scale=presence_diagnostics["global_scale"],
            presence_local_global_cosine=presence_diagnostics[
                "local_global_cosine"
            ],
        )

    def _hc2f_forward(
        self,
        moment_hidden_fp32: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temporal_video_mask: torch.Tensor | None,
        return_hidden: bool,
    ) -> GroundingOutput:
        """Qwen-HC2F: TemporalSetDecoder -> (optional) LocalStartEndRefiner ->
        interval-conditioned Presence Head. Runs inside the caller's fp32 autocast block."""
        T = temporal_video_hidden.shape[1]
        # Use each video's unpadded length for boundary refinement and interval pooling.
        valid_len = None
        if temporal_video_mask is not None:
            valid_len = temporal_video_mask.bool().sum(dim=1).clamp(min=1)
        slots, per_layer, video_dim = self.set_decoder(
            moment_hidden_fp32, temporal_video_hidden, temporal_video_mask
        )
        coarse = per_layer[-1]
        s_lg = e_lg = s_pos = e_pos = None
        if self.local_refiner is not None:
            intervals, s_lg, e_lg, s_pos, e_pos = self.local_refiner(
                slots, video_dim, coarse, T, valid_len
            )
        else:
            intervals = coarse
        presence_logits = self.hc2f_presence_head(slots, video_dim, intervals, T, s_lg, e_lg, valid_len)
        return GroundingOutput(
            intervals=intervals,
            presence_logits=presence_logits,
            moment_hidden=moment_hidden_fp32 if return_hidden else None,
            aux_intervals=per_layer,
            local_start_logits=s_lg,
            local_end_logits=e_lg,
            local_start_positions=s_pos,
            local_end_positions=e_pos,
        )

    def _v36_forward(
        self,
        moment_hidden_fp32: torch.Tensor,
        temporal_video_hidden: torch.Tensor,
        temporal_video_mask: torch.Tensor | None,
        return_hidden: bool,
    ) -> GroundingOutput:
        """v36 head path: intervals + presence from the boundary/membership head.

        Runs inside the caller's ``autocast(enabled=False)`` block. The v32
        interval/presence heads are bypassed entirely (their parameters simply
        receive no gradient) unless ``v36_presence_source == "projection"``, the
        one preset that still reads presence off the v32 presence head.
        """

        head_output = self.v36_boundary_head(
            moment_hidden_fp32,
            temporal_video_hidden,
            temporal_video_mask,
            self.config.v36_decode,
        )
        intervals = head_output["intervals"]
        if self.config.v36_presence_source == "membership":
            presence_logits = head_output["presence_membership"]
        else:
            _, _, video_context = self.interval_head(
                moment_hidden_fp32,
                temporal_video_hidden,
                temporal_video_mask,
                return_attention=True,
                return_context=True,
            )
            presence_output, _ = self.presence_head(
                moment_hidden_fp32,
                video_context,
                intervals,
                return_diagnostics=True,
            )
            presence_logits = presence_output.squeeze(-1)
        return GroundingOutput(
            intervals=intervals,
            presence_logits=presence_logits,
            moment_hidden=moment_hidden_fp32 if return_hidden else None,
            membership_logits=head_output["membership_logits"],
            start_logits=head_output["start_logits"],
            end_logits=head_output["end_logits"],
            pred_start_idx=head_output["pred_start_idx"],
            pred_end_idx=head_output["pred_end_idx"],
            temporal_valid_lengths=head_output["temporal_valid_lengths"],
            temporal_mask=head_output["temporal_mask"],
        )

    def parameter_summary(self) -> dict[str, int]:
        total = sum(parameter.numel() for parameter in self.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in self.parameters()
            if parameter.requires_grad
        )
        vision = sum(
            parameter.numel() for parameter in self.backbone.model.visual.parameters()
        )
        summary = {"total": total, "trainable": trainable, "vision": vision}
        if self.spatial_pooler is not None:
            summary["spatial_pooler"] = sum(
                parameter.numel() for parameter in self.spatial_pooler.parameters()
            )
            summary["spatial_pooler_trainable"] = sum(
                parameter.numel()
                for parameter in self.spatial_pooler.parameters()
                if parameter.requires_grad
            )
            summary["spatial_pooler_num_queries"] = self.spatial_pooler.num_queries
        return summary
