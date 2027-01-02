# coding=utf-8
# Copyright 2026 The ConCor authors.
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
"""Model configuration shared by ConCor-1 and ConCor-2.

Both models wrap a pretrained Qwen3.5 vision-language backbone and append learnable
*bridge tokens* to the multimodal sequence. Every bridge token stands for one candidate
correspondence between a text mask and a visual segment:

* **object bridge tokens** (ConCor-1 and ConCor-2) predict a presence score, a text mask
  and an instance mask on every input frame (one frame for an image);
* **action bridge tokens** (ConCor-2) predict a presence score, a text mask and a
  temporal mask over the input frames.

The defaults of `ConCorConfig` describe ConCor-1. `MODEL_PRESETS` holds what each released
model family sets on top of them, so a YAML model section only has to name the family and
whatever it changes.

The configuration also carries what the processor of a checkpoint needs: the pixel budgets
and the frame rate of the inputs, and the inference thresholds selected for the checkpoint.

This file, `modeling_concor.py`, `qwen.py` and `processing_concor.py` are stored with every checkpoint
(`trust_remote_code=True`); they import nothing but each other, PyTorch and transformers.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple, Union

from transformers.configuration_utils import PretrainedConfig
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5Config

# Logits produced by each presence-head design, in output order.
#   presence            one presence logit (ConCor-1).
#   presence_iou        presence + predicted mask IoU + predicted text IoU;
#                       score = sqrt(presence * min(mask IoU, text IoU)).
#   presence_alignment  presence + alignment (ConCor-2); score = sqrt(presence * alignment).
PRESENCE_HEAD_OUTPUTS: Dict[str, Tuple[str, ...]] = {
    "presence": ("presence",),
    "presence_iou": ("presence", "mask_iou", "text_iou"),
    "presence_alignment": ("presence", "alignment"),
}

# How the contextualized visual tokens of one frame become one frame feature.
#   mean            parameter-free mean (ConCor-2).
#   attention       multi-head attention with the frame mean as the single query.
#   mean_attention  attention plus a residual of the frame mean.
FRAME_POOLING_MODES: Tuple[str, ...] = ("mean", "attention", "mean_attention")

# What one action bridge token represents.
#   action   one action: its temporal mask is the union of all its segments (ConCor-2).
#   segment  one temporally contiguous segment of an action.
ACTION_TOKEN_UNITS: Tuple[str, ...] = ("action", "segment")

MODEL_PRESETS: Dict[str, dict] = {
    "concor1": dict(),
    "concor2": dict(
        bridge_grid_levels=(1, 2, 3, 4, 5, 6, 8, 15),
        action_temporal_levels=(1, 2, 3, 4, 5, 6, 8),
        action_level_copies=(3, 2, 1, 1, 1, 1, 1),
        presence_head_type="presence_alignment",
        action_presence_head_type="presence_alignment",
        presence_threshold=0.2,
    ),
}


def model_preset(name: str) -> dict:
    """Architecture arguments of a released model family (`concor1` or `concor2`)."""
    if name not in MODEL_PRESETS:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODEL_PRESETS)}")
    return dict(MODEL_PRESETS[name])


class ConCorConfig(PretrainedConfig):
    r"""Configuration of [`ConCorModel`].

    Args:
        backbone_config (`Qwen3_5Config` or `dict`, *optional*):
            Configuration of the Qwen3.5 backbone (0.8B, 2B or 4B). Defaults to the
            Qwen3.5-0.8B architecture.
        model_name (`str`, *optional*, defaults to `"concor1"`):
            The model family, `"concor1"` or `"concor2"`. Informational: the architecture
            is fully described by the fields below.
        bridge_grid_levels (`Sequence[int]`):
            Multi-scale spatial grid of the object bridge tokens. Level `s` contributes
            `s * s` tokens in raster order over an `s x s` grid. The grid defines the
            training-time assignment; the forward pass does not depend on it.
        num_bridge_tokens (`int`, *optional*):
            Number of object bridge tokens; must equal `sum(s * s)` over the levels.
        bridge_token_id_start (`int`, *optional*, defaults to 248077):
            Token id of the first bridge token. The Qwen3.5 tokenizer defines 248,077
            tokens, so the ids from 248,077 on are free; the embedding table grows when
            the bridge and action tokens need more rows than it has.
        action_temporal_levels (`Sequence[int]`, *optional*):
            Multi-scale temporal layout of the action bridge tokens. Level `k`
            contributes `k` positions covering `[j / k, (j + 1) / k)` of the clip.
            `None` builds a model without action tokens (ConCor-1).
        action_level_copies (`Sequence[int]`, *optional*):
            Tokens per position of each temporal level (default: one each).
        action_token_unit (`str`, *optional*, defaults to `"action"`):
            `"action"` or `"segment"`, see `ACTION_TOKEN_UNITS`.
        presence_head_type (`str`): presence head of the object bridge tokens, see
            `PRESENCE_HEAD_OUTPUTS`.
        action_presence_head_type (`str`): presence head of the action bridge tokens,
            `"presence"` or `"presence_alignment"`.
        frame_pooling (`str`, *optional*, defaults to `"mean"`): see `FRAME_POOLING_MODES`.
        frame_pooling_num_heads (`int`, *optional*, defaults to 8):
            Attention heads of the `attention` / `mean_attention` frame pooler.
        correspondence_dim (`int`, *optional*, defaults to 256):
            Dimension of the shared space of the bilinear correspondence scorers.
        presence_hidden_dim (`int`, *optional*, defaults to 256):
            Hidden dimension of the presence heads.
        patch_size (`int`, *optional*, defaults to 16): vision-encoder patch size.
        merge_size (`int`, *optional*, defaults to 2): spatial merge factor of the
            backbone's patch merger.
        num_mask_upsample_blocks (`int`, *optional*, defaults to 2):
            2x upsampling blocks of the convolutional decoder. Instance masks are
            predicted on cells of `patch_size / 2**num_mask_upsample_blocks` pixels.
        fuse_vision_encoder_features (`bool`, *optional*, defaults to `True`):
            Add the pre-merger ViT patch features to the expanded patch features.
        bidirectional_full_attention (`bool`, *optional*, defaults to `True`):
            Run the backbone's full-attention layers bidirectionally.
        image_min_pixels / image_max_pixels (`int`): pixel budget of an image.
        video_min_pixels / video_max_pixels (`int`): pixel budget of a video frame.
        video_fps (`float`, *optional*, defaults to 1.0): frame rate of video inputs.
        video_min_frames (`int`, *optional*, defaults to 2): fewest frames of a video.
        presence_threshold (`float`): lowest correspondence score of a kept object
            correspondence on images. The score is the presence probability for the head
            type `presence` and the geometric mean of the presence and the quality
            probability, e.g. `sqrt(presence * alignment)`, for the other head types.
        video_presence_threshold (`float`, *optional*): the same for videos
            (default: `presence_threshold`).
        mask_threshold (`float`, *optional*, defaults to 0.45): instance-mask threshold.
        text_threshold (`float`, *optional*, defaults to 0.45): text-mask threshold.
        nms_iou_threshold (`float`, *optional*, defaults to 0.5): IoU of the
            correspondence NMS.
        action_presence_threshold / action_temporal_threshold / action_text_threshold
            (`float`): thresholds of the action correspondences.
    """

    model_type = "concor"
    sub_configs = {"backbone_config": Qwen3_5Config}

    def __init__(
        self,
        backbone_config: Optional[Union[Qwen3_5Config, dict]] = None,
        model_name: str = "concor1",
        bridge_grid_levels: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        num_bridge_tokens: Optional[int] = None,
        bridge_token_id_start: int = 248077,
        action_temporal_levels: Optional[Sequence[int]] = None,
        action_level_copies: Optional[Sequence[int]] = None,
        action_token_unit: str = "action",
        presence_head_type: str = "presence",
        action_presence_head_type: str = "presence_alignment",
        frame_pooling: str = "mean",
        frame_pooling_num_heads: int = 8,
        correspondence_dim: int = 256,
        presence_hidden_dim: int = 256,
        patch_size: int = 16,
        merge_size: int = 2,
        num_mask_upsample_blocks: int = 2,
        fuse_vision_encoder_features: bool = True,
        bidirectional_full_attention: bool = True,
        image_min_pixels: int = 1003520,
        image_max_pixels: int = 1003520,
        video_min_pixels: int = 262144,
        video_max_pixels: int = 262144,
        video_fps: float = 1.0,
        video_min_frames: int = 2,
        presence_threshold: float = 0.1,
        video_presence_threshold: Optional[float] = None,
        mask_threshold: float = 0.45,
        text_threshold: float = 0.45,
        nms_iou_threshold: float = 0.5,
        action_presence_threshold: float = 0.01,
        action_temporal_threshold: float = 0.05,
        action_text_threshold: float = 0.2,
        **kwargs,
    ):
        if backbone_config is None:
            backbone_config = Qwen3_5Config()
        elif isinstance(backbone_config, dict):
            backbone_config = Qwen3_5Config(**backbone_config)
        self.backbone_config = backbone_config

        self.model_name = model_name
        self.bridge_grid_levels = [int(level) for level in bridge_grid_levels]
        expected_bridges = sum(level * level for level in self.bridge_grid_levels)
        self.num_bridge_tokens = expected_bridges if num_bridge_tokens is None else int(num_bridge_tokens)
        self.bridge_token_id_start = int(bridge_token_id_start)

        self.action_temporal_levels = (
            None if action_temporal_levels is None else [int(level) for level in action_temporal_levels]
        )
        self.action_level_copies = (
            None if action_level_copies is None else [int(copies) for copies in action_level_copies]
        )
        self.action_token_unit = action_token_unit

        self.presence_head_type = presence_head_type
        self.action_presence_head_type = action_presence_head_type
        self.frame_pooling = frame_pooling
        self.frame_pooling_num_heads = int(frame_pooling_num_heads)
        self.correspondence_dim = int(correspondence_dim)
        self.presence_hidden_dim = int(presence_hidden_dim)
        self.patch_size = int(patch_size)
        self.merge_size = int(merge_size)
        self.num_mask_upsample_blocks = int(num_mask_upsample_blocks)
        self.fuse_vision_encoder_features = bool(fuse_vision_encoder_features)
        self.bidirectional_full_attention = bool(bidirectional_full_attention)

        self.image_min_pixels = int(image_min_pixels)
        self.image_max_pixels = int(image_max_pixels)
        self.video_min_pixels = int(video_min_pixels)
        self.video_max_pixels = int(video_max_pixels)
        self.video_fps = float(video_fps)
        self.video_min_frames = int(video_min_frames)

        self.presence_threshold = float(presence_threshold)
        self.video_presence_threshold = None if video_presence_threshold is None else float(video_presence_threshold)
        self.mask_threshold = float(mask_threshold)
        self.text_threshold = float(text_threshold)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.action_presence_threshold = float(action_presence_threshold)
        self.action_temporal_threshold = float(action_temporal_threshold)
        self.action_text_threshold = float(action_text_threshold)

        super().__init__(**kwargs)
        self._validate(expected_bridges)

    def _validate(self, expected_bridges: int) -> None:
        if not self.bridge_grid_levels or any(level < 1 for level in self.bridge_grid_levels):
            raise ValueError(f"bridge_grid_levels must be positive integers, got {self.bridge_grid_levels}")
        if self.num_bridge_tokens != expected_bridges:
            raise ValueError(
                f"num_bridge_tokens={self.num_bridge_tokens} does not match bridge_grid_levels="
                f"{self.bridge_grid_levels} (sum of s^2 = {expected_bridges})."
            )
        if self.presence_head_type not in PRESENCE_HEAD_OUTPUTS:
            raise ValueError(
                f"presence_head_type must be one of {sorted(PRESENCE_HEAD_OUTPUTS)}, got {self.presence_head_type!r}"
            )
        if self.action_temporal_levels is None:
            if self.action_level_copies is not None:
                raise ValueError("action_level_copies requires action_temporal_levels")
            return
        levels = self.action_temporal_levels
        if not levels or any(level < 1 for level in levels) or len(set(levels)) != len(levels):
            raise ValueError(f"action_temporal_levels must be distinct positive integers, got {levels}")
        copies = self.action_level_copies
        if copies is not None and (len(copies) != len(levels) or any(count < 1 for count in copies)):
            raise ValueError(f"action_level_copies must give one positive integer per level {levels}, got {copies}")
        if self.action_token_unit not in ACTION_TOKEN_UNITS:
            raise ValueError(f"action_token_unit must be one of {ACTION_TOKEN_UNITS}, got {self.action_token_unit!r}")
        if self.action_presence_head_type not in ("presence", "presence_alignment"):
            raise ValueError(
                "action_presence_head_type must be 'presence' or 'presence_alignment', "
                f"got {self.action_presence_head_type!r}"
            )
        if self.frame_pooling not in FRAME_POOLING_MODES:
            raise ValueError(f"frame_pooling must be one of {FRAME_POOLING_MODES}, got {self.frame_pooling!r}")

    # ── derived sizes ────────────────────────────────────────────────────────

    @property
    def hidden_size(self) -> int:
        """Backbone hidden size: the feature dimension of text and bridge tokens."""
        return self.backbone_config.text_config.hidden_size

    @property
    def vision_hidden_size(self) -> int:
        """Pre-merger ViT hidden size: the feature dimension of patch-level features."""
        return self.backbone_config.vision_config.hidden_size

    @property
    def merged_token_size(self) -> int:
        """Pixels per side covered by one merged visual token (32)."""
        return self.patch_size * self.merge_size

    @property
    def mask_cell_size(self) -> int:
        """Pixels per side of one instance-mask cell (4 with two upsampling blocks)."""
        return self.patch_size // (2**self.num_mask_upsample_blocks)

    # ── bridge tokens ────────────────────────────────────────────────────────

    @property
    def bridge_token_ids(self) -> List[int]:
        """Token ids of the object bridge tokens, in order."""
        start = self.bridge_token_id_start
        return list(range(start, start + self.num_bridge_tokens))

    @property
    def bridge_cells(self) -> List[Tuple[int, int, int]]:
        """`(level, row, column)` of every object bridge token, in order."""
        return [
            (level, row, column) for level in self.bridge_grid_levels for row in range(level) for column in range(level)
        ]

    # ── action bridge tokens ─────────────────────────────────────────────────

    @property
    def has_action_tokens(self) -> bool:
        return self.action_temporal_levels is not None

    @property
    def resolved_action_level_copies(self) -> List[int]:
        """Tokens per position of each temporal level (one each when unset)."""
        if not self.has_action_tokens:
            return []
        if self.action_level_copies is None:
            return [1] * len(self.action_temporal_levels)
        return list(self.action_level_copies)

    @property
    def num_action_tokens(self) -> int:
        if not self.has_action_tokens:
            return 0
        return sum(
            level * copies for level, copies in zip(self.action_temporal_levels, self.resolved_action_level_copies)
        )

    @property
    def action_token_ids(self) -> List[int]:
        """Token ids of the action bridge tokens: the ids right after the object bridge tokens."""
        start = self.bridge_token_id_start + self.num_bridge_tokens
        return list(range(start, start + self.num_action_tokens))

    @property
    def num_new_tokens(self) -> int:
        """Rows of the embedding table that ConCor adds to the Qwen3.5 vocabulary."""
        return self.num_bridge_tokens + self.num_action_tokens


# `save_pretrained` then stores this file next to `config.json` and names it there, which is
# what `AutoConfig.from_pretrained(..., trust_remote_code=True)` reads.
ConCorConfig.register_for_auto_class()

__all__ = [
    "ACTION_TOKEN_UNITS",
    "ConCorConfig",
    "FRAME_POOLING_MODES",
    "MODEL_PRESETS",
    "PRESENCE_HEAD_OUTPUTS",
    "model_preset",
]
