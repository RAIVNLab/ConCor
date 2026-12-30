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
"""ConCor: vision-language grounding as bidirectional concept correspondence.

One model class covers both released model families:

* **ConCor-1** grounds an image-text pair. The sequence is

      [<vision_start>, <image_pad> x N_v, <vision_end>, text tokens, object bridge tokens]

* **ConCor-2** adds videos and actions. Every frame is its own vision block, and the
  action bridge tokens follow the object bridge tokens:

      [<vision_start>, <video_pad> x N_v, <vision_end>] x T, text, object bridges, action bridges

Every object bridge token predicts a presence score, a text mask and an instance mask on
every frame; every action bridge token predicts a presence score, a text mask and a
temporal mask over the frames. ConCor is not autoregressive: `generate()`, `use_cache`
and `past_key_values` do not apply.

A forward pass takes either a padded batch (one sample per row) or one *packed row* that
holds several samples end to end in one sequence (training).

This file holds the output containers, heads and `ConCorModel`. Together with the Qwen3.5
backbone in `qwen.py`, `configuration_concor.py` and
`processing_concor.py` it is also the code that is stored with every checkpoint, so that
`AutoModel.from_pretrained(..., trust_remote_code=True)` loads a checkpoint without this
repository. The four files therefore import nothing but each other, PyTorch and transformers.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Qwen3_5ForConditionalGeneration
from transformers.modeling_outputs import ModelOutput
from transformers.modeling_utils import PreTrainedModel
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen3_5

from .configuration_concor import FRAME_POOLING_MODES, PRESENCE_HEAD_OUTPUTS, ConCorConfig, model_preset
from .qwen import GroundingBackbone as ConCorBackbone
from .qwen import GroundingTextModel as ConCorTextModel
from .qwen import SegmentedDecoderLayer as ConCorDecoderLayer
from .qwen import SegmentedGatedDeltaNet as ConCorGatedDeltaNet
from .qwen import VisionPatchEmbed as ConCorVisionPatchEmbed
from .qwen import (
    packed_rows_supported,
    same_sample_mask_function,
)

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Outputs
# ══════════════════════════════════════════════════════════════════════════════════════════════════


@dataclass
class ConCorOutput(ModelOutput):
    """Predictions for a batch of `B` samples with `Q` object and `A` action bridge tokens.

    Args:
        presence_logits: `(B, Q)` the logit that inference thresholds and ranks the object
            bridge tokens by (`PresenceHead.score_logits`): of the presence probability, or
            of presence x quality for a head with quality outputs, whose correspondence
            score is the square root of that product.
        presence_head_logits: `(B, Q, K)` raw logits of the presence head; column 0 is
            the presence logit, the remaining columns are the quality logits.
        text_mask_logits: `(B, Q, N_text)` logits over the text tokens.
        mask_logits: `(B, Q, N_cells)` logits over the decoded mask cells: per sample,
            frame after frame, each frame in row-major order; zero-padded.
        frame_features: `(B, T, D)` one pooled feature per frame (models with action tokens).
        frame_mask: `(B, T)` True at the real frames of every sample.
        action_presence_logits: `(B, A)` the same logit for the action bridge tokens.
        action_presence_head_logits: `(B, A, K)` raw logits of the action presence head.
        action_text_mask_logits: `(B, A, N_text)` logits over the text tokens.
        action_temporal_mask_logits: `(B, A, T)` logits over the frames.
        last_hidden_state: `(B, S, D)` final backbone hidden states (padded batches only).
        sample_index: for one head group of a packed row, the positions (among the row's
            samples) that the leading dimension enumerates.
    """

    presence_logits: Optional[torch.Tensor] = None
    presence_head_logits: Optional[torch.Tensor] = None
    text_mask_logits: Optional[torch.Tensor] = None
    mask_logits: Optional[torch.Tensor] = None
    frame_features: Optional[torch.Tensor] = None
    frame_mask: Optional[torch.Tensor] = None
    action_presence_logits: Optional[torch.Tensor] = None
    action_presence_head_logits: Optional[torch.Tensor] = None
    action_text_mask_logits: Optional[torch.Tensor] = None
    action_temporal_mask_logits: Optional[torch.Tensor] = None
    last_hidden_state: Optional[torch.Tensor] = None
    sample_index: Optional[torch.Tensor] = None


@dataclass
class PackedConCorOutput:
    """Predictions for one packed row.

    The backbone runs once on the row; the heads run once per *head group* (samples with
    similar numbers of visual tokens, so that an image is not padded to the size of a
    video). `groups[i].sample_index` maps the leading dimension of that group back to the
    samples of the row, and every per-sample label tensor has to be indexed with it.
    """

    groups: List[ConCorOutput]
    last_hidden_state: Optional[torch.Tensor] = None

    @property
    def num_samples(self) -> int:
        return int(sum(int(group.sample_index.numel()) for group in self.groups))


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Token extraction
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# Gather the hidden states of one token type (visual, text, bridge, action) per sample.


def extract_tokens_by_mask(hidden_states: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Gather the hidden states where `mask` is True, keeping left-to-right order.

    Args:
        hidden_states: `(B, S, D)`.
        mask: `(B, S)` boolean.

    Returns:
        `(B, max_selected, D)`; rows with fewer selected positions are zero-padded.
    """
    dim = hidden_states.shape[-1]
    is_selected = mask == 1
    max_count = max(int(is_selected.sum(dim=1).max().item()), 1)

    order = torch.argsort(is_selected.int(), dim=1, descending=True, stable=True)
    positions = order[:, :max_count]
    extracted = torch.gather(hidden_states, 1, positions.unsqueeze(-1).expand(-1, -1, dim))
    valid = torch.gather(is_selected, 1, positions)
    return extracted * valid.unsqueeze(-1).to(extracted.dtype)


def extract_tokens_by_sample(
    hidden_states: torch.Tensor,
    mask: torch.Tensor,
    sample_ids: torch.Tensor,
    sample_index: torch.Tensor,
    min_count: int = 1,
) -> torch.Tensor:
    """`extract_tokens_by_mask` for the samples of a packed row.

    Args:
        hidden_states: `(R, L, D)` packed rows.
        mask: `(R, L)` boolean token-type mask.
        sample_ids: `(R, L)` sample that owns every token (-1 = padding).
        sample_index: `(N,)` samples to extract, in output order.
        min_count: smallest width of the output.

    Returns:
        `(N, max_selected, D)` zero-padded; row `n` holds the masked tokens of sample
        `sample_index[n]` in sequence order.
    """
    rows, length, dim = hidden_states.shape
    device = hidden_states.device
    flat_states = hidden_states.reshape(rows * length, dim)
    flat_mask = mask.reshape(-1)
    flat_sample_ids = sample_ids.reshape(-1)
    num_samples = int(sample_index.numel())

    # sample id -> output row (-1 = not requested)
    output_row_of = torch.full((int(sample_ids.max().item()) + 2,), -1, dtype=torch.long, device=device)
    output_row_of[sample_index] = torch.arange(num_samples, device=device)

    selected = (flat_mask & (flat_sample_ids >= 0)).nonzero(as_tuple=True)[0]
    output_rows = output_row_of[flat_sample_ids[selected]]
    requested = output_rows >= 0
    selected, output_rows = selected[requested], output_rows[requested]

    counts = torch.bincount(output_rows, minlength=num_samples)
    max_count = max(int(counts.max().item()) if num_samples > 0 else 0, min_count)

    # A sample is one contiguous span, so after a stable sort by output row the rank of a
    # token inside its row is its index minus the first index of the row.
    order = torch.argsort(output_rows, stable=True)
    selected, output_rows = selected[order], output_rows[order]
    row_starts = torch.cumsum(counts, 0) - counts
    ranks = torch.arange(selected.numel(), device=device) - row_starts[output_rows]

    extracted = hidden_states.new_zeros((num_samples, max_count, dim))
    extracted[output_rows, ranks] = flat_states[selected]
    return extracted


def gather_planned_tokens(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    plan: Tuple[int, int, int],
    group_size: int,
) -> torch.Tensor:
    """Gather one token type of one head group with indices precomputed by the collator.

    `plan` is `(width, start, count)`: `indices[start : start + count]` are the flat
    source positions in the row; when the group needs padding, the next `count` entries
    are the flat destination positions in the `(group_size, width)` output.
    """
    width, start, count = plan
    dim = hidden_states.shape[-1]
    source = indices.narrow(0, start, count)
    selected = hidden_states.flatten(0, 1).index_select(0, source)
    if count == group_size * width:
        return selected.reshape(group_size, width, dim)
    destination = indices.narrow(0, start + count, count)
    padded = hidden_states.new_zeros((group_size * width, dim))
    return padded.index_copy_(0, destination, selected).reshape(group_size, width, dim)




# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Prediction heads
# ══════════════════════════════════════════════════════════════════════════════════════════════════
#
# Every bridge token is decoded by lightweight heads:
#
# * `PresenceHead`: is this bridge token a valid correspondence (and, for ConCor-2, how
#   good are its predicted masks)?
# * `BilinearCorrespondenceScorer`: scores a bridge token against a sequence of features.
#   It is the text segmentation head (features = text tokens), the mask predictor of the
#   vision segmentation head (features = decoded spatial cells) and the temporal
#   segmentation head of the action tokens (features = one feature per frame).
# * `VisionSegmentationHead`: reconstructs dense visual features from the spatially merged
#   visual tokens (`PatchExpander` + `ConvolutionalDecoder`) and scores them against the
#   object bridge tokens.
# * `FramePooler`: one feature per frame from the frame's contextualized visual tokens.
#
# All linear layers are initialized with `kaiming_uniform_(a=sqrt(5))` inside the
# constructors, so building the heads in a fixed order under a fixed seed is reproducible.


def _init_linear_layers(module: nn.Module) -> None:
    """Initialize every linear / bilinear layer of `module`, in module order."""
    for layer in module.modules():
        if isinstance(layer, (nn.Linear, nn.Bilinear)):
            nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5))
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)


class SwiGLUProjection(nn.Module):
    """`norm(silu(W_g x) * W_u x)`: a gated projection in the style of the backbone's FFN."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.gate_proj = nn.Linear(in_features, out_features, bias=False)
        self.up_proj = nn.Linear(in_features, out_features, bias=False)
        self.norm = nn.RMSNorm(out_features)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.norm(F.silu(self.gate_proj(features)) * self.up_proj(features))


class LayerNorm2d(nn.LayerNorm):
    """Layer normalization over the channels of a `(B, C, H, W)` tensor."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__(num_channels, eps=eps, elementwise_affine=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = features.permute(0, 2, 3, 1)
        features = F.layer_norm(features, self.normalized_shape, self.weight, self.bias, self.eps)
        return features.permute(0, 3, 1, 2)


# ── Presence ──────────────────────────────────────────────────────────────────────────────────────


class PresenceHead(nn.Module):
    """SwiGLU MLP from a bridge token to its presence logits.

    `head_type` selects the logits (`PRESENCE_HEAD_OUTPUTS`): the presence logit alone,
    or the presence logit followed by quality logits that estimate how well the token's
    own predicted masks match its ground truth.

    The quality logits are computed from *detached* bridge features while gradients are
    enabled: their losses train this head but do not reach the backbone, which therefore
    receives the same presence gradient as with the plain presence head.
    """

    def __init__(self, hidden_size: int, intermediate_size: int, head_type: str = "presence"):
        super().__init__()
        if head_type not in PRESENCE_HEAD_OUTPUTS:
            raise ValueError(f"head_type must be one of {sorted(PRESENCE_HEAD_OUTPUTS)}, got {head_type!r}")
        self.head_type = head_type
        self.output_names = PRESENCE_HEAD_OUTPUTS[head_type]
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.norm = nn.RMSNorm(intermediate_size)
        self.out_proj = nn.Linear(intermediate_size, len(self.output_names), bias=False)
        _init_linear_layers(self)

    def _logits(self, bridge_features: torch.Tensor) -> torch.Tensor:
        hidden = self.norm(F.silu(self.gate_proj(bridge_features)) * self.up_proj(bridge_features))
        return self.out_proj(hidden)

    def forward(self, bridge_features: torch.Tensor) -> torch.Tensor:
        """`(B, Q, D)` bridge features → `(B, Q, K)` logits, columns `self.output_names`."""
        logits = self._logits(bridge_features)
        if len(self.output_names) == 1 or not (torch.is_grad_enabled() and bridge_features.requires_grad):
            return logits
        quality_logits = self._logits(bridge_features.detach())
        return torch.cat([logits[..., :1], quality_logits[..., 1:]], dim=-1)

    def score_logits(self, head_logits: torch.Tensor) -> torch.Tensor:
        """`(B, Q)` logit that inference thresholds and ranks the bridge tokens by.

        The presence logit itself for the plain head; otherwise the logit of
        `sigmoid(presence) * quality`, where the quality is `sigmoid(alignment)` or
        `min(sigmoid(mask_iou), sigmoid(text_iou))`. The correspondence score of a head
        with a quality is the square root of that product, the geometric mean of the two
        probabilities (`processing_concor.correspondence_scores`).
        """
        if head_logits.shape[-1] == 1:
            return head_logits.squeeze(-1)
        presence = head_logits[..., 0].float()
        if self.head_type == "presence_iou":
            quality = torch.minimum(head_logits[..., 1], head_logits[..., 2]).float()
        else:
            quality = head_logits[..., 1].float()
        log_score = (F.logsigmoid(presence) + F.logsigmoid(quality)).clamp(max=-1e-6)
        return log_score - torch.log(-torch.expm1(log_score))


# ── Bilinear correspondence scorer ────────────────────────────────────────────────────────────────


class BilinearCorrespondenceScorer(nn.Module):
    """Bilinear score between every bridge token and every feature of a sequence.

    Both sides are projected into a shared `correspondence_dim` space by independent
    SwiGLU projections and scored with a learnable bilinear form:

        z[q, n] = phi_f(f_n)^T W phi_b(b_q)
    """

    def __init__(self, feature_dim: int, bridge_dim: int, correspondence_dim: int = 256):
        super().__init__()
        self.correspondence_dim = correspondence_dim
        self.feature_proj = SwiGLUProjection(feature_dim, correspondence_dim)
        self.bridge_proj = SwiGLUProjection(bridge_dim, correspondence_dim)
        self.bilinear = nn.Bilinear(correspondence_dim, correspondence_dim, 1, bias=False)
        _init_linear_layers(self)

    def forward(self, features: torch.Tensor, bridge_features: torch.Tensor) -> torch.Tensor:
        """`(B, N, feature_dim)` features and `(B, Q, bridge_dim)` bridges → `(B, Q, N)` logits."""
        projected_features = self.feature_proj(features)
        projected_bridges = self.bridge_proj(bridge_features)
        weight = self.bilinear.weight.squeeze(0)
        logits = torch.einsum("bni, ij, bqj -> bqn", projected_features, weight, projected_bridges)
        return logits.to(projected_features.dtype)


# ── Vision segmentation head ──────────────────────────────────────────────────────────────────────


class PatchExpander(nn.Module):
    """Expand every merged visual token back into its `merge_size**2` patch features.

    The backbone merges each 2x2 neighbourhood of ViT patches into one visual token.
    Four independent SwiGLU projections recover the top-left, top-right, bottom-left and
    bottom-right patch features of a merged token, and the pre-merger ViT patch features
    can be added to restore local detail. The output is interleaved: the children of one
    merged token are contiguous, which is the pre-merger ViT patch order.
    """

    def __init__(self, hidden_size: int, patch_dim: int, num_children: int = 4):
        super().__init__()
        self.patch_dim = patch_dim
        self.num_children = num_children
        self.branches = nn.ModuleList([SwiGLUProjection(hidden_size, patch_dim) for _ in range(num_children)])
        _init_linear_layers(self)

    def forward(
        self,
        visual_features: torch.Tensor,
        patch_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            visual_features: `(B, N_vis, hidden_size)` merged visual tokens.
            patch_features: `(B, N_vis * num_children, patch_dim)` pre-merger ViT patch
                features, or `None`.

        Returns:
            `(B, N_vis * num_children, patch_dim)`, interleaved.
        """
        batch_size, num_visual, _ = visual_features.shape
        if patch_features is not None:
            expected = (batch_size, num_visual * self.num_children, self.patch_dim)
            if tuple(patch_features.shape) != expected:
                raise ValueError(f"patch_features has shape {tuple(patch_features.shape)}, expected {expected}")
            patch_features = patch_features.view(batch_size, num_visual, self.num_children, self.patch_dim)

        children = []
        for index, branch in enumerate(self.branches):
            child = branch(visual_features)
            if patch_features is not None:
                child = child + patch_features[:, :, index, :].to(device=child.device, dtype=child.dtype)
            children.append(child)
        expanded = torch.stack(children, dim=2)
        return expanded.reshape(batch_size, num_visual * self.num_children, self.patch_dim)


def _transposed_conv2x2(features: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]) -> torch.Tensor:
    """`ConvTranspose2d(kernel_size=2, stride=2)` as a per-pixel linear map and a depth-to-space.

    `weight` is `(C_in, C_out, 2, 2)`. One matrix product replaces the cuDNN transposed
    convolution, whose per-shape plan search is slow when every sample has its own
    resolution.
    """
    batch, channels, height, width = features.shape
    out_channels = weight.shape[1]
    flat_weight = weight.reshape(channels, out_channels * 4)
    upsampled = features.permute(0, 2, 3, 1).reshape(batch * height * width, channels) @ flat_weight.to(features.dtype)
    upsampled = upsampled.view(batch, height, width, out_channels, 2, 2)
    upsampled = upsampled.permute(0, 3, 1, 4, 2, 5).reshape(batch, out_channels, 2 * height, 2 * width)
    if bias is not None:
        upsampled = upsampled + bias.to(upsampled.dtype).view(1, out_channels, 1, 1)
    return upsampled


def _depthwise_conv3x3(features: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Depthwise 3x3 convolution (padding 1, no bias) with PyTorch's native kernel.

    cuDNN is switched off for the call so that no execution plan is built per input shape.
    """
    with torch.backends.cudnn.flags(enabled=False):
        return F.conv2d(features, weight.to(features.dtype), None, stride=1, padding=1, groups=features.shape[1])


class UpsampleBlock(nn.Module):
    """2x upsampling: transposed convolution → SiLU → depthwise 3x3 refinement → LayerNorm."""

    def __init__(self, dim: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
        self.act = nn.SiLU()
        self.refine = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.norm = LayerNorm2d(dim)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = _transposed_conv2x2(features, self.up.weight, self.up.bias)
        features = self.act(features)
        features = _depthwise_conv3x3(features, self.refine.weight)
        return self.norm(features)


class ConvolutionalDecoder(nn.Module):
    """`num_blocks` successive 2x upsampling blocks."""

    def __init__(self, dim: int, num_blocks: int = 2):
        super().__init__()
        self.blocks = nn.ModuleList([UpsampleBlock(dim) for _ in range(num_blocks)])

    @property
    def scale_factor(self) -> int:
        return 2 ** len(self.blocks)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            features = block(features)
        return features


class VisionSegmentationHead(nn.Module):
    """One instance mask per object bridge token, on every frame.

    1. *Feature decoder*: `patch_expander` (with optional fusion of the pre-merger ViT
       features) undoes the backbone's 2x2 patch merging, then `convolutional_decoder`
       upsamples every frame to cells of `mask_cell_size` pixels.
    2. *Mask predictor*: `mask_predictor` scores every decoded cell against every bridge
       token with a bilinear form.

    Frames are decoded independently (the frame axis rides in the convolution batch), so
    there is no temporal upsampling and an image is simply a one-frame video.
    """

    def __init__(
        self,
        hidden_size: int,
        patch_dim: int,
        correspondence_dim: int = 256,
        merge_size: int = 2,
        num_upsample_blocks: int = 2,
    ):
        super().__init__()
        self.merge_size = merge_size
        # Construction order (expander, predictor, decoder) fixes the order of the random
        # draws of a fresh initialization; keep it.
        self.patch_expander = PatchExpander(hidden_size, patch_dim, num_children=merge_size**2)
        self.mask_predictor = BilinearCorrespondenceScorer(patch_dim, hidden_size, correspondence_dim)
        self.convolutional_decoder = ConvolutionalDecoder(patch_dim, num_blocks=num_upsample_blocks)

    def decode_features(
        self,
        visual_features: torch.Tensor,
        patch_features: Optional[torch.Tensor],
        visual_grid_thw: torch.Tensor,
        num_visual_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """Expand, fuse and upsample the visual tokens into dense features.

        Args:
            visual_features: `(B, N_vis_max, hidden_size)`, zero-padded.
            patch_features: `(B, N_vis_max * merge_size**2, patch_dim)` or `None`.
            visual_grid_thw: `(B, 3)` frames and patch-grid height / width of every sample.
            num_visual_tokens: `(B,)` visual tokens of every sample.

        Returns:
            `(B, N_cells_max, patch_dim)`: per sample, frame after frame, each frame in
            row-major order; zero-padded.
        """
        expanded = self.patch_expander(visual_features, patch_features=patch_features)
        batch_size, _, dim = expanded.shape
        merge_size = self.merge_size
        num_children = merge_size**2

        decoded: List[torch.Tensor] = []
        token_counts = num_visual_tokens.tolist()
        grids = visual_grid_thw.tolist()
        for index in range(batch_size):
            num_visual = int(token_counts[index])
            if num_visual == 0:
                decoded.append(expanded.new_zeros(1, dim))
                continue
            frames, patch_h, patch_w = (int(value) for value in grids[index])
            merged_h, merged_w = patch_h // merge_size, patch_w // merge_size

            # Interleaved children → one row-major patch grid per frame.
            features = expanded[index, : num_visual * num_children]
            features = features.reshape(frames, merged_h, merged_w, merge_size, merge_size, dim)
            features = features.permute(0, 1, 3, 2, 4, 5).reshape(frames, patch_h, patch_w, dim)

            feature_map = self.convolutional_decoder(features.permute(0, 3, 1, 2))
            decoded.append(feature_map.permute(0, 2, 3, 1).reshape(-1, dim))

        num_cells = max(max(features.shape[0] for features in decoded), 1)
        padded = expanded.new_zeros(batch_size, num_cells, dim)
        for index, features in enumerate(decoded):
            padded[index, : features.shape[0]] = features
        return padded

    def forward(
        self,
        visual_features: torch.Tensor,
        bridge_features: torch.Tensor,
        patch_features: Optional[torch.Tensor],
        visual_grid_thw: torch.Tensor,
        num_visual_tokens: torch.Tensor,
    ) -> torch.Tensor:
        """`(B, Q, N_cells_max)` mask logits."""
        features = self.decode_features(visual_features, patch_features, visual_grid_thw, num_visual_tokens)
        return self.mask_predictor(features, bridge_features)


# ── Frame pooling ─────────────────────────────────────────────────────────────────────────────────


class FramePooler(nn.Module):
    """One feature per frame from the frame's contextualized visual tokens.

    `mean` is parameter-free. `attention` runs multi-head attention whose single query is
    the frame mean and whose keys and values are the frame's tokens; `mean_attention` adds
    the frame mean back to its output.
    """

    def __init__(self, hidden_size: int, mode: str = "mean", num_heads: int = 8, merge_size: int = 2):
        super().__init__()
        if mode not in FRAME_POOLING_MODES:
            raise ValueError(f"mode must be one of {FRAME_POOLING_MODES}, got {mode!r}")
        self.mode = mode
        self.merge_size = merge_size
        self.attention = None
        if mode != "mean":
            if hidden_size % num_heads != 0:
                raise ValueError(f"hidden_size={hidden_size} is not divisible by num_heads={num_heads}")
            self.attention = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, bias=True)
            _init_linear_layers(self)
            nn.init.kaiming_uniform_(self.attention.in_proj_weight, a=math.sqrt(5))
            nn.init.zeros_(self.attention.in_proj_bias)

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """`(T, cells, D)` → `(T, D)`."""
        if self.mode == "mean":
            return tokens.float().mean(dim=1).to(tokens.dtype)
        query = tokens.mean(dim=1, keepdim=True)
        pooled, _ = self.attention(query, tokens, tokens, need_weights=False)
        if self.mode == "mean_attention":
            pooled = pooled + query
        return pooled[:, 0]

    def forward(
        self,
        visual_features: torch.Tensor,
        visual_grid_thw: torch.Tensor,
        num_visual_tokens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            visual_features: `(B, N_vis_max, D)`, per sample frame after frame; zero-padded.
            visual_grid_thw: `(B, 3)` frames and patch-grid height / width of every sample.
            num_visual_tokens: `(B,)` visual tokens of every sample.

        Returns:
            `frame_features` `(B, T_max, D)` zero-padded and `frame_mask` `(B, T_max)`.
        """
        batch_size, _, dim = visual_features.shape
        token_counts = [int(count) for count in num_visual_tokens.tolist()]
        grids = visual_grid_thw.tolist()

        pooled_per_sample: List[Optional[torch.Tensor]] = []
        for index in range(batch_size):
            num_visual = token_counts[index]
            if num_visual == 0:
                pooled_per_sample.append(None)
                continue
            frames = int(grids[index][0])
            cells = (int(grids[index][1]) // self.merge_size) * (int(grids[index][2]) // self.merge_size)
            if frames <= 0 or cells <= 0 or frames * cells != num_visual:
                raise ValueError(
                    f"Sample {index} has {num_visual} visual tokens but its grid holds "
                    f"{frames} frames x {cells} tokens."
                )
            tokens = visual_features[index, :num_visual].reshape(frames, cells, dim)
            pooled_per_sample.append(self._pool(tokens))

        max_frames = max([1] + [pooled.shape[0] for pooled in pooled_per_sample if pooled is not None])
        frame_features = visual_features.new_zeros((batch_size, max_frames, dim))
        frame_mask = torch.zeros((batch_size, max_frames), dtype=torch.bool, device=visual_features.device)
        for index, pooled in enumerate(pooled_per_sample):
            if pooled is None:
                continue
            frame_features[index, : pooled.shape[0]] = pooled.to(frame_features.dtype)
            frame_mask[index, : pooled.shape[0]] = True
        return frame_features, frame_mask


# ══════════════════════════════════════════════════════════════════════════════════════════════════
# Model
# ══════════════════════════════════════════════════════════════════════════════════════════════════


# Which backbone blocks are recomputed in the backward pass instead of storing activations.
ACTIVATION_CHECKPOINTING_SCOPES = ("none", "llm", "vit", "all")

# Sample modality codes shared with the data pipeline.
MODALITY_IMAGE = 1
MODALITY_VIDEO = 2


class ConCorPreTrainedModel(PreTrainedModel):
    config_class = ConCorConfig
    base_model_prefix = "concor"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3_5DecoderLayer", "Qwen3_5VisionBlock"]
    # The heads are trained and stored in float32 while the backbone is bfloat16.
    _keep_in_fp32_modules_strict = [
        "presence_head",
        "text_segmentation_head",
        "vision_segmentation_head",
        "frame_pooler",
        "action_temporal_segmentation_head",
    ]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = False
    _can_compile_fullgraph = False

    def _init_weights(self, module: nn.Module) -> None:
        """Initialization of head parameters that a loaded checkpoint does not provide."""
        if isinstance(module, (nn.Linear, nn.Bilinear, nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.RMSNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)

    def init_weights(self) -> None:
        # The heads are initialized by their constructors and the backbone always comes
        # with weights, so constructing the model must not re-initialize anything.
        self.tie_weights(recompute_mapping=False)


class ConCorModel(ConCorPreTrainedModel):
    """ConCor-1 / ConCor-2.

    Load a released or trained checkpoint with `ConCorModel.from_pretrained(...)`; start
    a training run from pretrained Qwen3.5 weights with `ConCorModel.from_backbone(...)`.
    """

    def __init__(self, config: ConCorConfig, backbone: Optional[ConCorBackbone] = None):
        super().__init__(config)
        if not config.bidirectional_full_attention:
            logger.warning(
                "bidirectional_full_attention=False runs the full-attention layers causally; "
                "the released checkpoints were trained with bidirectional attention."
            )

        if backbone is None:
            backbone_config = config.backbone_config
            backbone_config._attn_implementation = config._attn_implementation
            backbone = ConCorBackbone(backbone_config)
        self.backbone = backbone

        hidden_size = config.hidden_size
        # The construction order below fixes the order of the random draws of a fresh
        # initialization (`from_backbone`); keep it.
        self.vision_segmentation_head = VisionSegmentationHead(
            hidden_size=hidden_size,
            patch_dim=config.vision_hidden_size,
            correspondence_dim=config.correspondence_dim,
            merge_size=config.merge_size,
            num_upsample_blocks=config.num_mask_upsample_blocks,
        )
        self.presence_head = PresenceHead(hidden_size, config.presence_hidden_dim, config.presence_head_type)
        self.text_segmentation_head = BilinearCorrespondenceScorer(hidden_size, hidden_size, config.correspondence_dim)

        self.frame_pooler = None
        self.action_presence_head = None
        self.action_text_segmentation_head = None
        self.action_temporal_segmentation_head = None
        if config.has_action_tokens:
            self.frame_pooler = FramePooler(
                hidden_size,
                mode=config.frame_pooling,
                num_heads=config.frame_pooling_num_heads,
                merge_size=config.merge_size,
            )
            self.action_presence_head = PresenceHead(
                hidden_size, config.presence_hidden_dim, config.action_presence_head_type
            )
            self.action_text_segmentation_head = BilinearCorrespondenceScorer(
                hidden_size, hidden_size, config.correspondence_dim
            )
            self.action_temporal_segmentation_head = BilinearCorrespondenceScorer(
                hidden_size, hidden_size, config.correspondence_dim
            )

        self.post_init()

    # ── construction ─────────────────────────────────────────────────────────

    @classmethod
    def from_backbone(
        cls,
        backbone_name_or_path: str,
        model_name: str = "concor2",
        attn_implementation: Optional[str] = None,
        pretrained_backbone: bool = True,
        **config_overrides,
    ) -> "ConCorModel":
        """A fresh ConCor model on a Qwen3.5 backbone: the starting point of training.

        The backbone is loaded in bfloat16, the heads are created in float32, and the
        embedding table grows by one row per bridge token, initialized from N(0, 0.02).

        Args:
            backbone_name_or_path: Qwen3.5 checkpoint, e.g. `Qwen/Qwen3.5-0.8B` or a local
                directory.
            model_name: `concor1` or `concor2`; selects the architecture preset.
            attn_implementation: attention backend of the backbone, e.g.
                `flash_attention_2`, `sdpa` or a flash-attention 3 kernel from the Hub.
            pretrained_backbone: `False` keeps the backbone at its random initialization.
            **config_overrides: `ConCorConfig` arguments that differ from the preset.
        """
        load_kwargs = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
        if pretrained_backbone:
            qwen = Qwen3_5ForConditionalGeneration.from_pretrained(
                backbone_name_or_path, dtype=torch.bfloat16, **load_kwargs
            )
        else:
            qwen_config = Qwen3_5ForConditionalGeneration.config_class.from_pretrained(backbone_name_or_path)
            if attn_implementation is not None:
                qwen_config._attn_implementation = attn_implementation
            qwen = Qwen3_5ForConditionalGeneration(qwen_config).to(torch.bfloat16)

        # The configuration of a checkpoint describes the backbone, not where it was read from.
        qwen.config.name_or_path = ""
        config_kwargs = model_preset(model_name)
        config_kwargs.update(config_overrides)
        # A new config resets the attention backend of its sub-configs, so hand over the one
        # that transformers resolved while loading the backbone.
        config = ConCorConfig(
            backbone_config=qwen.config,
            model_name=model_name,
            attn_implementation=qwen.config._attn_implementation,
            **config_kwargs,
        )
        model = cls(config, backbone=ConCorBackbone.adopt(qwen.model))

        # Object bridge rows first, then action bridge rows. The table is resized through the
        # generation model so that its tied output embedding stays consistent while it exists.
        for token_ids in (config.bridge_token_ids, config.action_token_ids):
            if not token_ids:
                continue
            embeddings = model.get_input_embeddings()
            if max(token_ids) >= embeddings.weight.shape[0]:
                qwen.resize_token_embeddings(max(token_ids) + 1)
                embeddings = model.get_input_embeddings()
            with torch.no_grad():
                for token_id in token_ids:
                    embeddings.weight[token_id].normal_(mean=0.0, std=0.02)
        return model

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.backbone.set_input_embeddings(value)

    def enable_activation_checkpointing(self, scope: str) -> Dict[str, int]:
        """Recompute backbone blocks in the backward pass instead of storing their activations.

        `scope` is `none`, `llm` (decoder layers), `vit` (vision blocks) or `all`. The
        result is numerically unchanged; it costs about one extra forward pass of the
        checkpointed blocks and is needed to train the 2B and 4B models on 80 GB GPUs.
        Returns the number of checkpointed blocks per tower.
        """
        if scope not in ACTIVATION_CHECKPOINTING_SCOPES:
            raise ValueError(f"scope must be one of {ACTIVATION_CHECKPOINTING_SCOPES}, got {scope!r}")
        counts = {"llm": 0, "vit": 0}
        if scope == "none":
            return counts
        self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        for module in self.backbone.modules():
            if isinstance(module, qwen3_5.Qwen3_5DecoderLayer):
                module.gradient_checkpointing = scope in ("llm", "all")
                counts["llm"] += int(module.gradient_checkpointing)
            elif isinstance(module, qwen3_5.Qwen3_5VisionBlock):
                module.gradient_checkpointing = scope in ("vit", "all")
                counts["vit"] += int(module.gradient_checkpointing)
        return counts

    # ── backbone ─────────────────────────────────────────────────────────────

    def _encode(
        self,
        input_ids: torch.Tensor,
        visual_token_mask: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        pixel_values: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        pixel_values_videos: Optional[torch.Tensor],
        video_grid_thw: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        packed_kwargs: dict,
    ):
        """Run the backbone.

        Returns the final hidden states and the pre-merger ViT patch features of the image
        tower and of the video tower (each `(total_patches, patch_dim)` or `None`).
        This follows `Qwen3_5Model.forward` and keeps the patch features, which the vision
        segmentation head fuses, without a second pass through the vision encoder.
        """
        backbone = self.backbone
        inputs_embeds = backbone.get_input_embeddings()(input_ids)

        # The backbone expects one grid row per vision block, and every frame is its own block.
        frame_grid_thw = None
        if video_grid_thw is not None:
            frame_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0).clone()
            frame_grid_thw[:, 0] = 1

        image_patch_features = None
        if pixel_values is not None:
            image_output = backbone.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            image_patch_features = image_output.last_hidden_state
            image_embeds = torch.cat(image_output.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = backbone.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        video_patch_features = None
        if pixel_values_videos is not None:
            video_output = backbone.get_video_features(pixel_values_videos, frame_grid_thw, return_dict=True)
            video_patch_features = video_output.last_hidden_state
            video_embeds = torch.cat(video_output.pooler_output, dim=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = backbone.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, video_features=video_embeds
            )
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            # Token types of the multimodal rotary embedding: 0 text, 1 image, 2 video.
            token_type_ids = torch.zeros_like(input_ids, dtype=torch.int32)
            token_type_ids[visual_token_mask] = MODALITY_IMAGE
            token_type_ids[input_ids == backbone.config.video_token_id] = MODALITY_VIDEO
            position_ids = backbone.compute_3d_position_ids(
                input_ids=input_ids,
                image_grid_thw=image_grid_thw,
                video_grid_thw=frame_grid_thw,
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                past_key_values=None,
                mm_token_type_ids=token_type_ids,
            )

        outputs = backbone.language_model(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=False,
            bidirectional_full_attention=self.config.bidirectional_full_attention,
            **packed_kwargs,
        )
        return outputs.last_hidden_state, image_patch_features, video_patch_features

    def _split_patch_features(
        self,
        image_patch_features: Optional[torch.Tensor],
        video_patch_features: Optional[torch.Tensor],
        image_grid_thw: Optional[torch.Tensor],
        video_grid_thw: Optional[torch.Tensor],
        sample_modality: torch.Tensor,
        num_visual_tokens: torch.Tensor,
    ) -> List[Optional[torch.Tensor]]:
        """One `(num_patches, patch_dim)` tensor of pre-merger ViT patch features per sample.

        The vision encoder flattens all images (and all videos) into one sequence in sample
        order. Its patch order is already the interleaved order of the patch expander: the
        children of a merged token are contiguous, frame after frame.
        """
        image_sizes = [t * h * w for t, h, w in image_grid_thw.tolist()] if image_grid_thw is not None else []
        video_sizes = [t * h * w for t, h, w in video_grid_thw.tolist()] if video_grid_thw is not None else []
        per_image = list(image_patch_features.split(image_sizes)) if image_patch_features is not None else []
        per_video = list(video_patch_features.split(video_sizes)) if video_patch_features is not None else []

        num_children = self.config.merge_size**2
        per_sample: List[Optional[torch.Tensor]] = []
        image_index = video_index = 0
        for modality, num_visual in zip(sample_modality.tolist(), num_visual_tokens.tolist()):
            if int(num_visual) == 0:
                per_sample.append(None)
                continue
            if int(modality) == MODALITY_VIDEO:
                features = per_video[video_index]
                video_index += 1
            else:
                features = per_image[image_index]
                image_index += 1
            num_patches = int(num_visual) * num_children
            if features.shape[0] != num_patches:
                raise RuntimeError(
                    f"A sample has {features.shape[0]} ViT patches but {num_patches} expanded patch features."
                )
            per_sample.append(features)
        return per_sample

    def _pad_patch_features(
        self,
        per_sample: List[Optional[torch.Tensor]],
        sample_positions: Sequence[int],
        max_visual_tokens: int,
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """`(len(sample_positions), max_visual_tokens * merge_size**2, patch_dim)`, zero-padded."""
        num_children = self.config.merge_size**2
        padded = reference.new_zeros((len(sample_positions), max_visual_tokens * num_children, reference.shape[-1]))
        for row, position in enumerate(sample_positions):
            features = per_sample[int(position)]
            if features is not None:
                padded[row, : features.shape[0]] = features
        return padded

    # ── heads ────────────────────────────────────────────────────────────────

    def _run_heads(
        self,
        bridge_features: torch.Tensor,
        visual_features: torch.Tensor,
        text_features: torch.Tensor,
        action_features: Optional[torch.Tensor],
        visual_grid_thw: torch.Tensor,
        num_visual_tokens: torch.Tensor,
        patch_features: Optional[torch.Tensor],
    ) -> ConCorOutput:
        """All heads on per-sample feature tensors (a padded batch or one head group)."""
        mask_logits = self.vision_segmentation_head(
            visual_features=visual_features,
            bridge_features=bridge_features,
            patch_features=patch_features,
            visual_grid_thw=visual_grid_thw,
            num_visual_tokens=num_visual_tokens,
        )
        presence_head_logits = self.presence_head(bridge_features)
        presence_logits = self.presence_head.score_logits(presence_head_logits)
        text_mask_logits = self.text_segmentation_head(text_features, bridge_features)

        output = ConCorOutput(
            presence_logits=presence_logits,
            presence_head_logits=presence_head_logits,
            text_mask_logits=text_mask_logits,
            mask_logits=mask_logits,
        )
        if self.frame_pooler is not None:
            frame_features, frame_mask = self.frame_pooler(visual_features, visual_grid_thw, num_visual_tokens)
            action_presence_head_logits = self.action_presence_head(action_features)
            output.frame_features = frame_features
            output.frame_mask = frame_mask
            output.action_presence_head_logits = action_presence_head_logits
            output.action_presence_logits = self.action_presence_head.score_logits(action_presence_head_logits)
            output.action_text_mask_logits = self.action_text_segmentation_head(text_features, action_features)
            output.action_temporal_mask_logits = self.action_temporal_segmentation_head(frame_features, action_features)
        return output

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids: torch.Tensor,
        bridge_token_mask: torch.Tensor,
        text_token_mask: torch.Tensor,
        visual_token_mask: torch.Tensor,
        visual_grid_thw: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        action_token_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        video_grid_thw: Optional[torch.Tensor] = None,
        sample_ids: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[Union[torch.Tensor, np.ndarray]] = None,
        max_seqlen: Optional[int] = None,
        position_ids: Optional[torch.Tensor] = None,
        num_visual_tokens: Optional[torch.Tensor] = None,
        sample_modality: Optional[torch.Tensor] = None,
        head_groups: Optional[List[List[int]]] = None,
        head_token_indices: Optional[dict] = None,
    ) -> Union[ConCorOutput, PackedConCorOutput]:
        r"""
        Args:
            input_ids: `(B, S)` token ids, or `(1, L)` for a packed row.
            bridge_token_mask / text_token_mask / visual_token_mask: `(B, S)` booleans
                marking the object bridge tokens, the text tokens that text masks are
                predicted over, and the `<image_pad>` / `<video_pad>` tokens.
            visual_grid_thw: `(N, 3)` frames and patch-grid height / width of every
                sample (one frame for an image).
            attention_mask: `(B, S)`, 1 for real tokens (padded batches).
            action_token_mask: `(B, S)` boolean marking the action bridge tokens
                (models with action tokens).
            pixel_values / image_grid_thw: flattened image patches and one grid row per
                image, from the Qwen3.5 image processor.
            pixel_values_videos / video_grid_thw: flattened video patches and one grid
                row per video.

        Packed row (`sample_ids` given, see `vlm_grounding.data.concor.packing.PackedCollator`):
            sample_ids: `(1, L)` sample that owns every token (-1 = padding tail).
            cu_seqlens: `(K,)` segment boundaries including the padding tail.
            max_seqlen: longest segment.
            position_ids: `(3, 1, L)` multimodal rotary positions restarting at 0 in every
                sample.
            num_visual_tokens: `(N,)` visual tokens per sample.
            sample_modality: `(N,)` 1 = image, 2 = video.
            head_groups: lists of sample positions that share one head pass.
            head_token_indices: token gathers precomputed by the collator for those groups.

        Returns:
            `ConCorOutput` for a padded batch, `PackedConCorOutput` for a packed row.
        """
        packed = sample_ids is not None
        has_actions = self.frame_pooler is not None
        if has_actions and action_token_mask is None:
            raise ValueError("This model has action bridge tokens: pass `action_token_mask`.")
        if not text_token_mask.any():
            raise ValueError("`text_token_mask` selects no token: every sample needs text to ground.")

        packed_kwargs = {}
        if packed:
            if input_ids.shape[0] != 1:
                raise ValueError(f"A packed forward takes one row, got {input_ids.shape[0]}.")
            if cu_seqlens is None or position_ids is None or num_visual_tokens is None or sample_modality is None:
                raise ValueError(
                    "A packed forward needs sample_ids, cu_seqlens, max_seqlen, position_ids, "
                    "num_visual_tokens and sample_modality."
                )
            # No padding mask: the padding tail is a segment of its own.
            attention_mask = None
            packed_kwargs = {
                "packed_cu_seqlens": cu_seqlens,
                "packed_max_seqlen": int(max_seqlen),
                "packed_sample_ids": sample_ids,
            }
        else:
            position_ids = None
            num_visual_tokens = visual_token_mask.sum(dim=1)
            is_video = (input_ids == self.backbone.config.video_token_id).any(dim=1)
            sample_modality = torch.where(is_video, MODALITY_VIDEO, (num_visual_tokens > 0).long())

        hidden_states, image_patch_features, video_patch_features = self._encode(
            input_ids=input_ids,
            visual_token_mask=visual_token_mask,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            packed_kwargs=packed_kwargs,
        )

        patch_features_per_sample = None
        patch_reference = image_patch_features if image_patch_features is not None else video_patch_features
        if self.config.fuse_vision_encoder_features and patch_reference is not None:
            patch_features_per_sample = self._split_patch_features(
                image_patch_features,
                video_patch_features,
                image_grid_thw,
                video_grid_thw,
                sample_modality,
                num_visual_tokens,
            )

        if not packed:
            bridge_features = extract_tokens_by_mask(hidden_states, bridge_token_mask)
            visual_features = extract_tokens_by_mask(hidden_states, visual_token_mask)
            text_features = extract_tokens_by_mask(hidden_states, text_token_mask)
            action_features = extract_tokens_by_mask(hidden_states, action_token_mask) if has_actions else None
            patch_features = None
            if patch_features_per_sample is not None:
                patch_features = self._pad_patch_features(
                    patch_features_per_sample, range(input_ids.shape[0]), visual_features.shape[1], patch_reference
                )
            output = self._run_heads(
                bridge_features,
                visual_features,
                text_features,
                action_features,
                visual_grid_thw,
                num_visual_tokens,
                patch_features,
            )
            output.last_hidden_state = hidden_states
            return output

        # Packed row: one head pass per head group, on per-sample tensors.
        num_samples = int(num_visual_tokens.numel())
        if not head_groups:
            head_groups = [list(range(num_samples))]
        planned_indices = None
        if head_token_indices is not None:
            planned_indices = head_token_indices["indices"].to(hidden_states.device, non_blocking=True)

        token_masks = {"bridge": bridge_token_mask, "visual": visual_token_mask, "text": text_token_mask}
        if has_actions:
            token_masks["action"] = action_token_mask

        group_outputs = []
        for group in head_groups:
            sample_index = torch.as_tensor(group, dtype=torch.long, device=hidden_states.device)
            plan = head_token_indices["groups"].get(tuple(group)) if head_token_indices is not None else None
            # Features of the group's samples per token type: (group size, most tokens of a sample, D).
            if plan is None:
                features = {
                    token_type: extract_tokens_by_sample(hidden_states, mask, sample_ids, sample_index)
                    for token_type, mask in token_masks.items()
                }
            else:
                features = {
                    token_type: gather_planned_tokens(hidden_states, planned_indices, plan[token_type], len(group))
                    for token_type in token_masks
                }
            bridge_features = features["bridge"]
            visual_features = features["visual"]
            text_features = features["text"]
            action_features = features.get("action")
            patch_features = None
            if patch_features_per_sample is not None:
                patch_features = self._pad_patch_features(
                    patch_features_per_sample, group, visual_features.shape[1], patch_reference
                )
            output = self._run_heads(
                bridge_features,
                visual_features,
                text_features,
                action_features,
                visual_grid_thw[sample_index],
                num_visual_tokens[sample_index],
                patch_features,
            )
            output.sample_index = sample_index
            group_outputs.append(output)
        return PackedConCorOutput(groups=group_outputs, last_hidden_state=hidden_states)

    # ── prediction ───────────────────────────────────────────────────────────

    @torch.inference_mode()
    def predict(
        self,
        processor,
        *,
        text: str,
        image=None,
        video=None,
        source_fps: Optional[float] = None,
        score_threshold: Optional[float] = None,
        mask_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        nms_iou_threshold: Optional[float] = None,
        action_score_threshold: Optional[float] = None,
        action_temporal_threshold: Optional[float] = None,
        action_text_threshold: Optional[float] = None,
    ) -> Dict:
        """Ground `text` in an image or a video: preprocessing, one forward pass, decoding.

        Args:
            processor: the `ConCorProcessor` of the checkpoint.
            text: a caption, a referring expression or a category list (`"dog . cat . person"`).
            image: an image file or a PIL image.
            video: a video file or the frames of a clip (`ConCorProcessor.preprocess_video`).
            source_fps: frame rate of frames that are passed directly.
            score_threshold, mask_threshold, text_threshold, nms_iou_threshold: thresholds of
                the object correspondences. `None` keeps the one stored with the checkpoint.
                The score threshold is on the scale of the returned `score`: the presence
                probability for ConCor-1 and `sqrt(presence * alignment)` for ConCor-2.
            action_score_threshold, action_temporal_threshold, action_text_threshold: the same
                for the action correspondences (videos, ConCor-2).

        Returns:
            `{"text", "objects", "actions"}` and, for a video, `frame_indices` and `frame_times`
            (see `ConCorProcessor.decode`). Objects and actions are sorted by decreasing score.
        """
        if (image is None) == (video is None):
            raise ValueError("Pass exactly one of `image` and `video`.")
        batch = processor(text=text, image=image, video=video, source_fps=source_fps)
        device = self.device
        # A saved BF16 backbone can feed FP32 heads on both training and inference hosts.
        cpu_bf16 = device.type == "cpu" and self.get_input_embeddings().weight.dtype == torch.bfloat16
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda" or cpu_bf16):
            output = self(**processor.model_inputs(batch, device))
        result = processor.decode(
            output,
            batch,
            score_threshold=score_threshold,
            mask_threshold=mask_threshold,
            text_threshold=text_threshold,
            nms_iou_threshold=nms_iou_threshold,
            action_score_threshold=action_score_threshold,
            action_temporal_threshold=action_temporal_threshold,
            action_text_threshold=action_text_threshold,
        )[0]
        result["objects"].sort(key=lambda correspondence: -correspondence["score"])
        return result


# `save_pretrained` then stores this file next to the weights and names it in `config.json`,
# which is what `AutoModel.from_pretrained(..., trust_remote_code=True)` reads.
ConCorModel.register_for_auto_class("AutoModel")

__all__ = [
    "ACTIVATION_CHECKPOINTING_SCOPES",
    "BilinearCorrespondenceScorer",
    "ConCorBackbone",
    "ConCorDecoderLayer",
    "ConCorGatedDeltaNet",
    "ConCorModel",
    "ConCorOutput",
    "ConCorPreTrainedModel",
    "ConCorTextModel",
    "ConCorVisionPatchEmbed",
    "ConvolutionalDecoder",
    "FramePooler",
    "LayerNorm2d",
    "MODALITY_IMAGE",
    "MODALITY_VIDEO",
    "PackedConCorOutput",
    "PatchExpander",
    "PresenceHead",
    "SwiGLUProjection",
    "UpsampleBlock",
    "VisionSegmentationHead",
    "extract_tokens_by_mask",
    "extract_tokens_by_sample",
    "gather_planned_tokens",
    "packed_rows_supported",
    "same_sample_mask_function",
]
