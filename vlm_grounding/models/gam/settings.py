"""Typed online GAM recipes. No GAM runtime, worker or dataset imports in the engine."""

import math
import re
from dataclasses import dataclass, field, fields
from typing import get_args, get_origin


def check_types(section):
    """Reject e.g. quoted booleans and fractional step counts before a launcher writes anything."""
    for key in fields(section):
        value = getattr(section, key.name)
        expected = key.type
        if type(None) in get_args(expected):
            if value is None:
                continue
            expected = get_args(expected)[0]
        if get_origin(expected) is list:
            valid = isinstance(value, list) and all(isinstance(x, str) and x.strip() for x in value)
        elif expected is float:
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = type(value) is expected and (expected is not str or value.strip())
        if not valid:
            raise ValueError(f"{type(section).__name__}.{key.name}: expected {key.type}, got {value!r}")


def _positive(section, *keys):
    for key in keys:
        value = getattr(section, key)
        if value is not None and value <= 0:
            raise ValueError(f"{type(section).__name__}.{key} must be positive")


@dataclass
class GAMModel:
    name: str = "gam"
    config: str | None = None  # Optional legacy worker YAML.
    attn_implementation: str = "auto"
    spatial_pooler_num_queries: int | None = None

    def validate(self):
        check_types(self)
        _positive(self, "spatial_pooler_num_queries")
        aliases = {"flash_attention_2": "fa2", "flash_attention_3": "fa3"}
        self.attn_implementation = aliases.get(self.attn_implementation, self.attn_implementation)
        if self.name != "gam" or self.attn_implementation not in ("sdpa", "auto", "fa2", "fa3"):
            raise ValueError("GAM needs model.name=gam and model.attn_implementation=sdpa, auto, fa2 or fa3")


@dataclass
class GAMEvalModel(GAMModel):
    attn_implementation: str = "sdpa"
    checkpoint: str = "checkpoints/checkpoint_epoch3.pt"


@dataclass
class GAMData:
    paths: str = "configs/data/gam.yaml"
    manifest: str = "train"
    token_budget: int | None = None
    decode_threads: int | None = None
    prefetch_gib: float = 16.0
    vision_chunk_frames: int = 64

    def validate(self):
        check_types(self)
        _positive(self, "token_budget", "decode_threads", "prefetch_gib", "vision_chunk_frames")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.manifest) or self.manifest in (".", ".."):
            raise ValueError("data.manifest must be a simple directory name")


@dataclass
class GAMTrainData(GAMData):
    packing: bool | None = None
    pack_max_tokens: int | None = None

    def validate(self):
        super().validate()
        _positive(self, "pack_max_tokens")
        if self.pack_max_tokens is not None:
            if not self.packing or (self.token_budget is not None and self.pack_max_tokens > self.token_budget):
                raise ValueError("data.pack_max_tokens requires packing and must fit data.token_budget")


@dataclass
class GAMEvalData(GAMData):
    manifest: str = "eval"
    token_budget: int = 640000
    prefetch_gib: float = 32.0
    prefetch_batches: int = 4

    def validate(self):
        super().validate()
        _positive(self, "prefetch_batches")


@dataclass
class GAMOptim:
    # Unspecified values inherit the online defaults or the selected worker YAML.
    epochs: int | None = None
    backbone_lr: float | None = None
    head_lr: float | None = None
    pooler_lr: float | None = None
    weight_decay: float | None = None
    warmup_ratio: float | None = None
    max_grad_norm: float | None = None

    def validate(self):
        check_types(self)
        _positive(self, "epochs", "backbone_lr", "head_lr", "pooler_lr", "max_grad_norm")
        if self.weight_decay is not None and self.weight_decay < 0:
            raise ValueError("optim.weight_decay must be nonnegative")
        if self.warmup_ratio is not None and not 0 <= self.warmup_ratio <= 1:
            raise ValueError("optim.warmup_ratio must be in [0, 1]")


@dataclass
class GAMLoss:
    frame_bce_backend: str | None = None

    def validate(self):
        check_types(self)
        if self.frame_bce_backend not in (None, "gam", "concor2"):
            raise ValueError("frame_bce_backend must be gam or concor2")


@dataclass
class GAMGrounding(GAMLoss):
    datasets: list[str] | None = None

    def validate(self):
        super().validate()
        if self.datasets is not None and (not self.datasets or len(self.datasets) != len(set(self.datasets))):
            raise ValueError("grounding.datasets must be null or a non-empty list of distinct datasets")


@dataclass
class GAMRun:
    name: str = "gam_train"
    gpus: int | None = None
    cuda_memory_fraction: float = 0.95
    host_guard_gib: float = 1300

    def validate(self):
        check_types(self)
        _positive(self, "host_guard_gib")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", self.name) or self.name in (".", "..", "manifests"):
            raise ValueError("run.name must be a simple experiment name without path separators")
        if self.gpus not in (None, 1, 2, 4, 8):
            raise ValueError("run.gpus must be 1, 2, 4, 8 or null")
        if not 0 < self.cuda_memory_fraction <= 1:
            raise ValueError("run.cuda_memory_fraction must be in (0, 1]")


@dataclass
class GAMTrainRun(GAMRun):
    output_dir: str | None = None
    seed: int | None = None
    auto_resume: bool = False
    resume: str | None = None
    save_interval: int | None = None
    checkpoint_seconds: float | None = None
    log_interval: int | None = None
    smoke_steps: int | None = None
    smoke_order: str = "normal"
    offload_optimizer: bool = False

    def validate(self):
        super().validate()
        _positive(self, "save_interval", "log_interval", "smoke_steps")
        if self.checkpoint_seconds is not None and self.checkpoint_seconds < 60:
            raise ValueError("run.checkpoint_seconds must be at least 60")
        if self.smoke_order not in ("normal", "longest", "activation"):
            raise ValueError("run.smoke_order must be normal, longest or activation")
        if self.smoke_order != "normal" and self.smoke_steps is None:
            raise ValueError("Stress ordering requires run.smoke_steps")
        if self.offload_optimizer and self.gpus not in (1, None):
            raise ValueError("run.offload_optimizer requires a single GPU")


@dataclass
class GAMEvalRun(GAMRun):
    name: str = "gam_eval"
    smoke_limit: int | None = None

    def validate(self):
        super().validate()
        _positive(self, "smoke_limit")


@dataclass
class GAMTrainSettings:
    model: GAMModel = field(default_factory=GAMModel)
    data: GAMTrainData = field(default_factory=GAMTrainData)
    optim: GAMOptim = field(default_factory=GAMOptim)
    loss: GAMLoss = field(default_factory=GAMLoss)
    run: GAMTrainRun = field(default_factory=GAMTrainRun)


@dataclass
class GAMEvalSettings:
    model: GAMEvalModel = field(default_factory=GAMEvalModel)
    data: GAMEvalData = field(default_factory=GAMEvalData)
    grounding: GAMGrounding = field(default_factory=GAMGrounding)
    run: GAMEvalRun = field(default_factory=GAMEvalRun)
    output_dir: str | None = None

    def validate(self):
        check_types(self)
