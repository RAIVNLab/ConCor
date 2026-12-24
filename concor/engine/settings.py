# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Run settings: the YAML files in `configs/` as typed, validated dataclasses.

A training file has five sections (`model`, `data`, `optim`, `loss`, `run`); an evaluation
file has `model`, `data` and one section per task (`image`, `video`, `action`). Unknown keys
are errors, so a typo cannot silently fall back to a default. Any value can be overridden
from the command line as `section.key=value`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Type, TypeVar

import yaml

from concor.configuration_concor import MODEL_PRESETS

T = TypeVar("T")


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
    # Evaluation and inference: a trained ConCor checkpoint (directory or Hub id).
    checkpoint: Optional[str] = None

    def validate(self) -> None:
        if self.name not in MODEL_PRESETS:
            raise ValueError(f"model.name must be one of {sorted(MODEL_PRESETS)}, got {self.name!r}")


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
    model: ModelSettings = field(default_factory=ModelSettings)
    data: EvalDataSettings = field(default_factory=EvalDataSettings)
    image: ObjectEvalSettings = field(default_factory=lambda: ObjectEvalSettings(batch_size=6))
    video: ObjectEvalSettings = field(default_factory=ObjectEvalSettings)
    action: ActionEvalSettings = field(default_factory=ActionEvalSettings)
    output_dir: str = "outputs/eval"


# ── loading ───────────────────────────────────────────────────────────────────


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML loader that rejects a repeated key instead of keeping the last value."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(None, None, f"duplicate key {key!r}", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def read_yaml(path: str) -> Any:
    with open(path) as handle:
        return yaml.load(handle, Loader=_UniqueKeyLoader)


def _from_dict(cls: Type[T], values: Optional[dict], where: str) -> T:
    """Build a settings dataclass from a mapping, recursing into nested dataclasses."""
    values = values or {}
    if not isinstance(values, dict):
        raise ValueError(f"{where}: expected a mapping, got {values!r}")
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(known)}")
    kwargs = {}
    for name, value in values.items():
        default_factory = known[name].default_factory
        nested = default_factory() if default_factory is not dataclasses.MISSING else None
        if dataclasses.is_dataclass(nested):
            kwargs[name] = _from_dict(type(nested), value, f"{where}.{name}")
        else:
            kwargs[name] = value
    instance = cls(**kwargs)
    if hasattr(instance, "validate"):
        instance.validate()
    return instance


def _apply_override(tree: dict, assignment: str) -> None:
    """Apply one `section.key=value` override; the value is parsed as YAML."""
    path, separator, raw_value = assignment.partition("=")
    if not separator or not path:
        raise ValueError(f"Override must look like section.key=value, got {assignment!r}")
    keys = path.split(".")
    node = tree
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ValueError(f"Cannot override {path!r}: {key!r} is not a section")
    node[keys[-1]] = yaml.safe_load(raw_value)


def _load(cls: Type[T], path: str, overrides: Sequence[str]) -> T:
    tree = read_yaml(path) or {}
    for assignment in overrides:
        _apply_override(tree, assignment)
    return _from_dict(cls, tree, path)


def load_train_settings(path: str, overrides: Sequence[str] = ()) -> TrainSettings:
    """Read a training YAML file and apply `section.key=value` overrides."""
    return _load(TrainSettings, path, overrides)


def load_eval_settings(path: str, overrides: Sequence[str] = ()) -> EvalSettings:
    """Read an evaluation YAML file and apply `section.key=value` overrides."""
    return _load(EvalSettings, path, overrides)


def to_dict(settings: Any) -> dict:
    """Plain nested dict of a settings object (for logging and checkpoints)."""
    return dataclasses.asdict(settings)


__all__ = [
    "ActionEvalSettings",
    "DataSettings",
    "ObjectEvalSettings",
    "EvalDataSettings",
    "EvalSettings",
    "LossSettings",
    "ModelSettings",
    "OptimSettings",
    "RunSettings",
    "TrainSettings",
    "WandbSettings",
    "load_eval_settings",
    "load_train_settings",
    "read_yaml",
    "to_dict",
]
