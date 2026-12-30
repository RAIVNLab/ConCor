# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training and evaluation schemas for concept correspondence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ── model ─────────────────────────────────────────────────────────────────────


@dataclass
class ModelSettings:
    """Which model to build.

    `name` selects the model family (`concor1` or `concor2`) and its architecture preset;
    `architecture` lists the `ConCorConfig` fields that differ from the preset.
    """

    name: str = "concor2"
    backbone: str = "Qwen/Qwen3.5-0.8B"
    attn_implementation: str = "flash_attention_2"
    pretrained_backbone: bool = True
    architecture: Dict[str, Any] = field(default_factory=dict)
    # Kept for compatibility with saved training settings.
    checkpoint: Optional[str] = None


# ── training ──────────────────────────────────────────────────────────────────


@dataclass
class DataSettings:
    """Where the data is and how samples become training batches."""

    paths: str = "configs/data/paths.yaml"
    mixture: str = "configs/data/mixtures/concor2.yaml"
    # Training-time video frame sampling. Frames are sampled at the model's `video_fps`;
    # clips longer than `long_video_min_duration` seconds are sampled at `long_video_fps`.
    long_video_fps: Optional[float] = 0.5
    long_video_min_duration: float = 60.0
    # Memory cap on the frames of one training clip. Evaluation and inference never cap.
    video_max_frames: int = 35
    action_assignment: str = "temporal_multiscale"
    # Sequence packing: several samples in one sequence of `pack_max_tokens` tokens.
    packing: bool = True
    pack_max_tokens: int = 16384
    pack_max_visual_tokens: int = 10240
    pack_buffer_size: int = 32
    num_workers: int = 8
    # Build the annotation tables once per node and share them between processes.
    shared_tables: bool = True

    def validate(self) -> None:
        if self.action_assignment not in ("temporal_multiscale", "chronological"):
            raise ValueError(
                f"data.action_assignment must be temporal_multiscale or chronological, got {self.action_assignment!r}"
            )


@dataclass
class OptimSettings:
    # Length of the learning-rate schedule (warmup, then a cosine decay that ends at `max_steps`).
    max_steps: int = 50000
    # Stop training at this step and keep the schedule of `max_steps`; `null` trains to `max_steps`.
    stop_step: Optional[int] = None
    # Samples per GPU and micro-batch without packing; with packing one micro-batch is one row.
    batch_size: int = 1
    grad_accum_steps: int = 2
    head_lr: float = 4e-4
    presence_lr: float = 4e-4
    backbone_lr: float = 5e-5
    warmup_steps: int = 200
    lr_final_ratio: float = 0.05
    max_grad_norm: float = 1.0
    fused_adamw: bool = False

    @property
    def last_step(self) -> int:
        """The step at which training ends: `stop_step` if it is set, and never later than `max_steps`."""
        return self.max_steps if self.stop_step is None else min(self.stop_step, self.max_steps)

    def validate(self) -> None:
        if self.max_steps < 1:
            raise ValueError(f"optim.max_steps must be positive, got {self.max_steps}")
        if self.stop_step is not None and self.stop_step < 1:
            raise ValueError(f"optim.stop_step must be positive or null, got {self.stop_step}")


@dataclass
class LossSettings:
    # `sample`: every term is a mean over the samples of the optimizer step that carry it.
    # `instance`: every term is a mean over the instances of the micro-batch (ConCor-1).
    normalization: str = "sample"
    text: float = 2.0
    mask_bce: float = 2.0
    mask_dice: float = 0.5
    presence: float = 2.0
    action_presence: float = 2.0
    action_text: float = 2.0
    action_temporal: float = 2.0

    def validate(self) -> None:
        if self.normalization not in ("sample", "instance"):
            raise ValueError(f"loss.normalization must be sample or instance, got {self.normalization!r}")


@dataclass
class WandbSettings:
    enabled: bool = False
    project: str = "concor"
    entity: Optional[str] = None
    name: Optional[str] = None
    log_interval: int = 20


@dataclass
class RunSettings:
    output_dir: str = "outputs/concor2"
    seed: int = 42
    tune_vision_encoder: bool = True
    freeze_pretrained_embeddings: bool = True
    # Start from the weights of another ConCor checkpoint (e.g. a model without action bridge tokens).
    init_checkpoint: Optional[str] = None
    # none | llm | vit | all: recompute these backbone blocks in the backward pass.
    activation_checkpointing: str = "none"
    ddp_gradient_as_bucket_view: bool = False
    save_interval: int = 2000
    # Extra checkpoints for resuming; each one replaces the previous. 0 disables them.
    save_latest_interval: int = 200
    log_interval: int = 10
    verify_frozen_embeddings_interval: int = 500
    wandb: WandbSettings = field(default_factory=WandbSettings)


@dataclass
class TrainSettings:
    model: ModelSettings = field(default_factory=ModelSettings)
    data: DataSettings = field(default_factory=DataSettings)
    optim: OptimSettings = field(default_factory=OptimSettings)
    loss: LossSettings = field(default_factory=LossSettings)
    run: RunSettings = field(default_factory=RunSettings)


# ── evaluation ────────────────────────────────────────────────────────────────


@dataclass
class EvalModelSettings:
    """The checkpoint supplies its own backbone and architecture."""

    name: str = "concor2"
    checkpoint: Optional[str] = None
    attn_implementation: str = "flash_attention_2"


@dataclass
class EvalDataSettings:
    paths: str = "configs/data/paths.yaml"
    num_workers: int = 8


@dataclass
class ObjectEvalSettings:
    """Thresholds and benchmarks of an object (image or video) evaluation."""

    datasets: List[str] = field(default_factory=list)
    score_threshold: float = 0.2
    mask_threshold: float = 0.45
    text_threshold: float = 0.45
    nms_iou_threshold: float = 0.5
    mask_upsampling: str = "logits"  # images: `probabilities` is the rule of the ConCor-1 paper evaluation
    batch_size: int = 1


@dataclass
class ActionEvalSettings:
    datasets: List[str] = field(default_factory=list)
    score_threshold: float = 0.01
    temporal_threshold: float = 0.05
    text_threshold: float = 0.2
    nms_iou_threshold: float = 0.5


@dataclass
class EvalSettings:
    model: EvalModelSettings = field(default_factory=EvalModelSettings)
    data: EvalDataSettings = field(default_factory=EvalDataSettings)
    image: ObjectEvalSettings = field(default_factory=lambda: ObjectEvalSettings(batch_size=6))
    video: ObjectEvalSettings = field(default_factory=ObjectEvalSettings)
    action: ActionEvalSettings = field(default_factory=ActionEvalSettings)
    output_dir: str = "outputs/eval"
