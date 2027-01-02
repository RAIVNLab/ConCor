from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from vlm_grounding.data.gam.config import DataConfig


@dataclass
class ModelConfig:
    pretrained_path: str
    num_slots: int = 20
    head_dim: int = 256
    freeze_vision: bool = True
    # NOTE: freeze_backbone deliberately lives in TrainingConfig, NOT here. See the comment on
    # TrainingConfig.freeze_backbone -- putting it in the model block breaks the frozen eval
    # scripts, which compare the checkpoint's stored model dict to the eval config's for exact
    # equality. ModelConfig must stay field-identical to the v1.1 snapshot.
    bidirectional_full_attention: bool = True
    attention_implementation: str = "sdpa"
    gradient_checkpointing: bool = False
    initial_width: float = 0.069
    initial_presence_probability: float = 0.1766
    use_temporal_anchor_embedding: bool = False
    temporal_anchor_levels: list[int] = field(
        default_factory=lambda: [1, 2, 4, 8, 16]
    )
    presence_use_video_context: bool = False
    presence_use_interval_geometry: bool = False
    presence_use_global_context: bool = False
    interval_decode_mode: str = "absolute"
    # --- v36 gated boundary/membership head. Default "none" reproduces v32
    # exactly: no new module is constructed (so the RNG stream is unchanged)
    # and forward() takes the v32 path. Every other v36_* field is inert while
    # v36_head == "none". ---
    v36_head: str = "none"
    v36_temperature: float = 0.1
    v36_offset_range: float = 1.0
    v36_presence_source: str = "membership"
    v36_presence_topr: int = 4
    # Where the membership-derived presence logit is pooled from; see
    # vtg/model.py::PRESENCE_POOLING_MODES.  "full_topr" is the shipped v36 default and
    # reproduces it exactly.  Inert unless v36_presence_source == "membership".
    v36_presence_pooling: str = "full_topr"
    v36_decode: str = "soft_argmax"
    # --- Qwen-HC2F: Hierarchical Coarse-to-Fine Set Grounder ---
    set_decoder_enabled: bool = False       # FD2/FD3: 3-layer TemporalSetDecoder
    set_decoder_dim: int = 512
    set_decoder_layers: int = 3
    set_decoder_heads: int = 8
    set_decoder_ffn: int = 2048
    set_decoder_dropout: float = 0.1
    local_refiner_enabled: bool = False     # FD3: LocalStartEndRefiner (part of the Interval Head)
    local_refiner_positions: int = 33
    presence_use_interval_conditioned: bool = False  # FD2/FD3: interval-conditioned Presence Head
    # --- Trainable spatial attention pooler (attention-pooling K1/K4 arm) ------------------
    # These live in ModelConfig, not TrainingConfig, because they change tensor shapes and the
    # checkpoint's state_dict: spatial_pooler_num_queries (K) determines the LM's visual
    # sequence length (T*K) and the pooler parameter shapes.  The eval path in THIS tree
    # rebuilds the model from the checkpoint's own stored model block, so K and the pooler
    # geometry always travel with the weights; a checkpoint whose stored K disagrees with the
    # eval config is a hard error, never a strict=False shrug.
    spatial_pooler_enabled: bool = False
    spatial_pooler_num_queries: int = 1          # K: spatial output tokens per temporal token
    spatial_pooler_num_heads: int = 8            # head_dim = dim / heads = 1024 / 8 = 128
    spatial_pooler_ffn_dim: int = 2048
    spatial_pooler_layer_norm_eps: float = 1e-5
    spatial_pooler_query_init_std: float = 0.02
    # float32 master weights: at pooler_lr=1e-4 on ~3e-2 weights the relative update (~3e-3)
    # sits at/below the bfloat16 relative resolution (2^-8 = 3.9e-3), so bfloat16 parameters
    # would round a large share of the updates to a no-op.  Measured in reports/verification.md.
    spatial_pooler_param_dtype: str = "float32"
    spatial_pooler_compute_dtype: str = "bfloat16"   # heavy projections under local autocast
    # Execution-only knobs (exact, not approximations): split the temporal axis into chunks and
    # recompute each chunk in backward.  Changing these changes memory/speed, never the result.
    spatial_pooler_time_chunk: int = 128
    spatial_pooler_gradient_checkpointing: bool = True
    # Diagnostic: warm-start the pooler so it REPRODUCES a uniform spatial average at step 0
    # (cos ~0.997 to the raw spatial mean) instead of the cold random projection (cos ~0.04,
    # off the frozen tower's feature manifold). Tests whether a mean-anchored start beats the
    # cold init. Applied at construction on FRESH init; a resumed checkpoint overwrites it.
    spatial_pooler_mean_warmstart: bool = False
    # Keep one nonzero projection so uniform spatial attention can learn.
    # Checkpoint loading still restores stored tensors; it does not repair old zero Q/K.
    spatial_pooler_mean_warmstart_mode: str = "zero_q_random_k"
    # Exp10: optional raw visual mean shortcut across the entire spatial pooler.
    spatial_pooler_input_residual: str = "none"
    spatial_pooler_position: str = "pre_backbone"


@dataclass
class LossConfig:
    lambda_l1: float = 5.0
    lambda_giou: float = 2.0
    lambda_presence: float = 1.0
    presence_reduction: str = "all_slots_mean"
    presence_positive_weight: float = 0.5
    presence_negative_weight: float = 0.5
    matched_presence_target: str = "iou_aware"
    matched_presence_floor: float = 0.5
    presence_rank_weight: float = 0.0
    presence_rank_topk: int = 4
    presence_rank_margin: float = 1.0
    count_consistency_weight: float = 0.0
    assignment_strategy: str = "prediction_hungarian"
    anchor_pyramid_levels: list[int] = field(
        default_factory=lambda: [1, 2, 4, 8, 16]
    )
    anchor_center_tiebreak: float = 1e-4
    assignment_presence_cost_weight: float = 0.0
    presence_loss_type: str = "bce"
    quality_focal_beta: float = 2.0
    quality_target_floor: float = 0.25
    anchor_positive_iou_threshold: float = 0.5
    anchor_negative_iou_threshold: float = 0.4
    anchor_force_match: bool = True
    # --- v36 gated boundary/membership losses. All weights default 0.0, so the
    # criterion total and gradient graph are byte-identical to v32 when the head
    # is disabled (following the presence_rank/count_consistency gating idiom). ---
    v36_membership_weight: float = 0.0
    v36_start_weight: float = 0.0
    v36_end_weight: float = 0.0
    v36_offset_weight: float = 0.0
    v36_membership_pos_weight: float = 1.0
    # --- Ablation ab02: Start/End boundary supervision family (single-factor knob). ---
    # "cross_entropy" (default) reproduces the baseline EXACTLY: per-slot softmax
    # cross-entropy over the valid frames with one correct class = the GT boundary frame.
    # "one_hot_bce" swaps ONLY the Start/End terms to independent per-position
    # BCEWithLogits on the SAME FP32 raw logits, with exactly one positive (the GT start /
    # end frame) and T_valid-1 negatives; no pos_weight, focal, smoothing or neighbourhood
    # widening. Membership, Presence, the four external weights, and the hard-argmax decode
    # are untouched by either setting.
    boundary_loss_type: str = "cross_entropy"
    # --- Qwen-HC2F set-decoder per-layer aux interval + local boundary losses ---
    set_decoder_aux_weights: list[float] = field(default_factory=lambda: [0.25, 0.5, 1.0])
    local_boundary_weight: float = 0.0      # FD3 local start/end distribution loss
    local_offset_weight: float = 0.0        # FD3 local offset loss

    # Optional ConCor-2 temporal BCE implementation for the released GAM recipe.
    frame_bce_backend: str = "gam"

    def __post_init__(self):
        if self.frame_bce_backend not in ("gam", "concor2"):
            raise ValueError("loss.frame_bce_backend must be gam or concor2")
        if self.frame_bce_backend == "concor2" and (
            self.boundary_loss_type != "one_hot_bce" or self.v36_membership_pos_weight != 1
        ):
            raise ValueError("concor2 requires one_hot_bce and v36_membership_pos_weight=1")


@dataclass
class TrainingConfig:
    output_dir: str
    epochs: float = 1.0
    batch_size: int = 4
    # V11 DDP physical microbatch limit; does not change the logical batch size.
    max_batch_tokens: int | None = None
    # Optional shared query bank for controlled K screening; common weights keep V9 init.
    spatial_query_init_seed: int | None = None
    incomplete_batch_last: bool = False
    gradient_accumulation_steps: int = 4
    max_steps: int | None = None
    backbone_lr: float = 1e-5
    head_lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    backbone_warmup_steps: int | None = None
    head_warmup_steps: int | None = None
    max_grad_norm: float = 1.0
    log_every: int = 10
    checkpoint_every: int = 500
    # Freeze the whole Qwen backbone (language tower included), training only the grounding
    # heads + moment_tokens + temporal_anchor_binding (757M -> 4.56M trainable).
    #
    # WHY IT LIVES IN TrainingConfig AND NOT ModelConfig: evaluate_soccer_gmr.py:158 does a
    # strict dict equality between the checkpoint's stored `model` block and the eval config's
    # `model` block, and raises on any difference -- including an extra key. The frozen eval
    # snapshots' ModelConfig has no freeze_backbone field, so declaring it under `model` makes
    # every checkpoint unevaluatable. It is also the semantically correct home: freezing is a
    # training behaviour and changes no tensor shape. (This matches how the parallel
    # four-dataset experiment declares it: `training.freeze_backbone`.)
    #
    # It must be applied BEFORE make_optimizer so the frozen params get no optimizer state --
    # the existing head_only_warmup_steps path only zeroes grads after backward, which is
    # semantically similar but saves no memory and no optimizer state.
    #
    # NOTE: measured, this does NOT save much compute (2.232 vs 2.400 s/step, 1.07x) --
    # moment_tokens are injected into inputs_embeds so autograd still traverses all 24 layers.
    # It is a capacity/regularisation ablation, not a compute saving. Peak mem 8.3 -> 3.5 GB.
    freeze_backbone: bool = False
    # Execution settings for GAM online training. Keep ModelConfig checkpoint-compatible.
    packing: bool = False
    packing_row_tokens: int | None = None
    # Disk retention (v3.1 addition; both defaults reproduce the v1.1 tree exactly).
    # A checkpoint of this model is ~5.2 GB with the optimizer state, so a 100-epoch run
    # that saved every epoch would write ~520 GB. Neither knob touches the training math --
    # save_checkpoint() consumes no RNG and mutates no optimizer/scheduler state -- they
    # only control which files survive on disk.
    #   checkpoint_every_epochs: write checkpoint_epoch{N}.pt only when N is a multiple of
    #     this (the final epoch is always written). 1 == save every epoch (v1.1 behaviour).
    #   keep_last_step_checkpoints: keep only the newest K checkpoint_step*.pt for crash
    #     resume and delete older ones. 0 == keep all (v1.1 behaviour).
    checkpoint_every_epochs: int = 1
    keep_last_step_checkpoints: int = 0
    eval_batch_size: int = 8
    save_optimizer: bool = True
    drop_last: bool = False
    initialize_from: str | None = None
    reset_presence_head_on_initialize: bool = False
    reset_interval_output_on_initialize: bool = False
    head_only_warmup_steps: int = 0
    fusion_only_steps: int = 0
    seed: int = 20260715
    # Third optimizer family for the spatial pooler.  Without it the pooler would silently
    # inherit the "head" family; declaring it explicitly makes the rate visible in
    # resolved_config.json and in every train_log.jsonl line.
    pooler_lr: float = 1e-4
    pooler_warmup_steps: int | None = None
    # --- recoverability -------------------------------------------------------------------
    # checkpoint_every alone is not enough: the previous K=4 attempt set checkpoint_every=2000,
    # died at optimizer update 540 and lost every one of those updates because the first save
    # had not happened yet.  So the first checkpoint is written at update
    # checkpoint_first_step, and thereafter whichever of (checkpoint_every updates,
    # checkpoint_max_seconds wall clock) comes first.
    checkpoint_first_step: int = 20
    checkpoint_max_seconds: float = 600.0
    # Flush the accumulation window at each epoch boundary so the epoch checkpoint is taken at
    # a true optimizer-update boundary.  Without it the epoch checkpoint records
    # micro_batches_seen for samples whose gradients were never applied, and resuming would
    # silently drop up to (gradient_accumulation_steps - 1) microbatches of gradient.
    flush_accumulation_at_epoch_end: bool = True


@dataclass
class EvaluationConfig:
    presence_threshold: float = 0.5
    sweep_min: float = 0.05
    sweep_max: float = 0.95
    sweep_step: float = 0.05
    tiou_thresholds: list[float] = field(default_factory=lambda: [0.3, 0.5, 0.7])
    temporal_nms_threshold: float | None = None
    save_predictions: bool = True


@dataclass
class ExperimentConfig:
    experiment_name: str
    data: DataConfig
    model: ModelConfig
    loss: LossConfig
    training: TrainingConfig
    evaluation: EvaluationConfig

    def to_dict(self) -> dict[str, Any]:
        return omit_execution_defaults(asdict(self))


def online_defaults() -> ExperimentConfig:
    """GAM-High 0.8B defaults. The launcher fills all paths from the selected manifest."""
    return ExperimentConfig(
        experiment_name="gam",
        data=DataConfig(
            dataset_root="",
            train_annotations="",
            val_annotations="",
            pixels_per_frame=4096,
            num_workers=0,
            prefetch_factor=1,
            max_query_tokens=512,
            group_by_length=True,
            spatial_cache_root="",
            spatial_cache_mapping_train="",
            spatial_cache_mapping_val="",
            spatial_cache_read_threads=16,
            spatial_cache_pin_memory=False,
            spatial_cache_prefetch_gib=48.0,
            host_memory_high_water_fraction=0.8,
            host_memory_hard_water_fraction=0.87,
        ),
        model=ModelConfig(
            pretrained_path="",
            num_slots=32,
            gradient_checkpointing=True,
            initial_width=0.0625,
            initial_presence_probability=0.023388,
            presence_use_video_context=True,
            presence_use_interval_geometry=True,
            presence_use_global_context=True,
            interval_decode_mode="anchor_relative",
            v36_head="boundary_membership",
            v36_presence_pooling="interval_mean",
            v36_decode="hard_argmax",
            spatial_pooler_enabled=True,
            spatial_pooler_num_queries=16,
            spatial_pooler_time_chunk=512,
            spatial_pooler_mean_warmstart=True,
            spatial_pooler_mean_warmstart_mode="random_q_zero_k",
            spatial_pooler_position="post_backbone",
        ),
        loss=LossConfig(
            lambda_l1=0.5,
            lambda_giou=0.5,
            lambda_presence=1,  # Keep the integer in the released checkpoint contract.
            matched_presence_floor=0.25,
            assignment_strategy="fixed_anchor_one_to_many",
            presence_loss_type="quality_focal",
            v36_membership_weight=1,
            v36_start_weight=1,
            v36_end_weight=1,
            boundary_loss_type="one_hot_bce",
        ),
        training=TrainingConfig(
            output_dir="",
            epochs=3.0,
            batch_size=16,
            max_batch_tokens=640000,
            spatial_query_init_seed=20260720,
            incomplete_batch_last=True,
            gradient_accumulation_steps=1,
            log_every=20,
            checkpoint_every=100,
            eval_batch_size=4,
            seed=20260720,
            checkpoint_first_step=1,
            checkpoint_max_seconds=1800.0,
        ),
        evaluation=EvaluationConfig(sweep_max=0.9),
    )


def omit_execution_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Keep native launcher YAML and checkpoint contracts readable by original GAM."""
    result = dict(config, training=dict(config["training"]), loss=dict(config["loss"]))
    if result["loss"].get("frame_bce_backend") == "gam":
        result["loss"].pop("frame_bce_backend")
    if result["training"].get("packing") is False:
        result["training"].pop("packing")
    if result["training"].get("packing_row_tokens") is None:
        result["training"].pop("packing_row_tokens", None)
    return result


def _require_mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration field '{key}' must be a mapping")
    return value


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    config = ExperimentConfig(
        experiment_name=str(raw.get("experiment_name", "vtg_qwen35_interval_v1")),
        data=DataConfig(**_require_mapping(raw, "data")),
        model=ModelConfig(**_require_mapping(raw, "model")),
        loss=LossConfig(**_require_mapping(raw, "loss")),
        training=TrainingConfig(**_require_mapping(raw, "training")),
        evaluation=EvaluationConfig(**_require_mapping(raw, "evaluation")),
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    if not isinstance(config.training.packing, bool):
        raise ValueError("training.packing must be a boolean")
    if config.training.packing and not (
        config.model.spatial_pooler_enabled and config.model.spatial_pooler_position == "post_backbone"
        and config.model.bidirectional_full_attention and config.model.v36_head == "boundary_membership"
        and not config.model.set_decoder_enabled
    ):
        raise ValueError("Packing requires GAM's bidirectional post_backbone boundary recipe")
    row_tokens = config.training.packing_row_tokens
    if row_tokens is not None and (
        not config.training.packing or type(row_tokens) is not int or row_tokens < 1
        or (config.training.max_batch_tokens is not None and row_tokens > config.training.max_batch_tokens)
    ):
        raise ValueError("training.packing_row_tokens requires packing and a positive value within the token budget")
    if config.model.num_slots < 1:
        raise ValueError("model.num_slots must be positive")
    if config.data.num_frames < 2 or config.data.num_frames % 2:
        raise ValueError("num_frames must be an even integer >= 2 for Qwen temporal patches")
    if config.training.batch_size < 1 or config.training.eval_batch_size < 1:
        raise ValueError("batch sizes must be positive")
    if config.training.max_batch_tokens is not None and (
        type(config.training.max_batch_tokens) is not int
        or config.training.max_batch_tokens < 1
    ):
        raise ValueError("training.max_batch_tokens must be a positive integer when set")
    if config.training.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    if not math.isfinite(config.training.epochs) or config.training.epochs <= 0:
        raise ValueError("training.epochs must be finite and positive")
    if config.training.max_steps is not None and config.training.max_steps < 1:
        raise ValueError("training.max_steps must be positive when set")
    if config.training.log_every < 1:
        raise ValueError("training.log_every must be positive")
    if config.training.checkpoint_every < 0:
        raise ValueError("training.checkpoint_every cannot be negative")
    if config.training.backbone_lr <= 0 or config.training.head_lr <= 0:
        raise ValueError("learning rates must be positive")
    if config.training.weight_decay < 0:
        raise ValueError("training.weight_decay cannot be negative")
    if not 0.0 <= config.training.warmup_ratio <= 1.0:
        raise ValueError("training.warmup_ratio must be in [0, 1]")
    if config.training.max_grad_norm <= 0:
        raise ValueError("training.max_grad_norm must be positive")
    if config.data.num_workers < 0:
        raise ValueError("data.num_workers cannot be negative")
    if config.data.num_workers > 0 and config.data.prefetch_factor < 1:
        raise ValueError("data.prefetch_factor must be positive with worker processes")
    if config.data.train_limit is not None and config.data.train_limit < 1:
        raise ValueError("data.train_limit must be positive when set")
    if config.data.val_limit is not None and config.data.val_limit < 1:
        raise ValueError("data.val_limit must be positive when set")
    if config.data.pixels_per_frame < 1 or config.data.min_total_pixels < 1:
        raise ValueError("pixel budgets must be positive")
    if config.data.max_query_tokens < 1:
        raise ValueError("data.max_query_tokens must be positive")
    if not 0.0 < config.model.initial_width < 1.0:
        raise ValueError("initial_width must be inside (0, 1)")
    if not 0.0 < config.model.initial_presence_probability < 1.0:
        raise ValueError("initial_presence_probability must be inside (0, 1)")
    if not isinstance(config.model.use_temporal_anchor_embedding, bool):
        raise ValueError("model.use_temporal_anchor_embedding must be a boolean")
    for field_name in (
        "presence_use_video_context",
        "presence_use_interval_geometry",
        "presence_use_global_context",
    ):
        if not isinstance(getattr(config.model, field_name), bool):
            raise ValueError(f"model.{field_name} must be a boolean")
    if config.model.interval_decode_mode not in {"absolute", "anchor_relative"}:
        raise ValueError(
            "model.interval_decode_mode must be 'absolute' or 'anchor_relative'"
        )
    if config.model.v36_head not in {"none", "boundary_membership"}:
        raise ValueError(
            "model.v36_head must be 'none' or 'boundary_membership'"
        )
    if (
        not math.isfinite(config.model.v36_temperature)
        or config.model.v36_temperature <= 0.0
    ):
        raise ValueError("model.v36_temperature must be finite and positive")
    if (
        not math.isfinite(config.model.v36_offset_range)
        or config.model.v36_offset_range < 0.0
    ):
        raise ValueError("model.v36_offset_range must be finite and non-negative")
    if config.model.v36_presence_source not in {"membership", "projection"}:
        raise ValueError(
            "model.v36_presence_source must be 'membership' or 'projection'"
        )
    if (
        not isinstance(config.model.v36_presence_topr, int)
        or isinstance(config.model.v36_presence_topr, bool)
        or config.model.v36_presence_topr < 1
    ):
        raise ValueError("model.v36_presence_topr must be a positive integer")
    if config.model.v36_presence_pooling not in {
        "full_topr",
        "interval_topr",
        "interval_mean",
    }:
        raise ValueError(
            "model.v36_presence_pooling must be 'full_topr', 'interval_topr', or "
            "'interval_mean'"
        )
    if config.model.v36_decode not in {
        "soft_argmax",
        "membership_mass",
        "hard_argmax",
    }:
        raise ValueError(
            "model.v36_decode must be 'soft_argmax', 'membership_mass', or "
            "'hard_argmax'"
        )
    if not config.model.temporal_anchor_levels or any(
        not isinstance(level, int) or isinstance(level, bool) or level < 1
        for level in config.model.temporal_anchor_levels
    ):
        raise ValueError("model.temporal_anchor_levels must contain positive integers")
    if len(set(config.model.temporal_anchor_levels)) != len(
        config.model.temporal_anchor_levels
    ):
        raise ValueError("model.temporal_anchor_levels must not contain duplicates")
    if (
        config.model.use_temporal_anchor_embedding
        and sum(config.model.temporal_anchor_levels) > config.model.num_slots
    ):
        raise ValueError(
            "model.temporal_anchor_levels define more anchors than model.num_slots"
        )
    if config.loss.lambda_l1 < 0 or config.loss.lambda_giou < 0:
        raise ValueError("localization weights must be non-negative")
    if config.loss.lambda_l1 + config.loss.lambda_giou <= 0:
        raise ValueError("at least one localization weight must be positive")
    if config.loss.lambda_presence < 0:
        raise ValueError("presence weight must be non-negative")
    if config.loss.presence_reduction not in {
        "all_slots_mean",
        "balanced_groups",
    }:
        raise ValueError(
            "loss.presence_reduction must be 'all_slots_mean' or "
            "'balanced_groups'"
        )
    if (
        config.loss.presence_positive_weight < 0
        or config.loss.presence_negative_weight < 0
    ):
        raise ValueError("presence group weights must be non-negative")
    if (
        config.loss.presence_reduction == "balanced_groups"
        and config.loss.presence_positive_weight == 0
        and config.loss.presence_negative_weight == 0
    ):
        raise ValueError("at least one presence group weight must be positive")
    if config.loss.matched_presence_target not in {"hard", "iou_aware"}:
        raise ValueError(
            "loss.matched_presence_target must be 'hard' or 'iou_aware'"
        )
    if not 0.0 <= config.loss.matched_presence_floor <= 1.0:
        raise ValueError("loss.matched_presence_floor must be in [0, 1]")
    if (
        not math.isfinite(config.loss.presence_rank_weight)
        or config.loss.presence_rank_weight < 0
    ):
        raise ValueError("loss.presence_rank_weight must be finite and non-negative")
    if (
        not isinstance(config.loss.presence_rank_topk, int)
        or isinstance(config.loss.presence_rank_topk, bool)
        or config.loss.presence_rank_topk < 1
    ):
        raise ValueError("loss.presence_rank_topk must be a positive integer")
    if (
        not math.isfinite(config.loss.presence_rank_margin)
        or config.loss.presence_rank_margin < 0
    ):
        raise ValueError("loss.presence_rank_margin must be finite and non-negative")
    if (
        not math.isfinite(config.loss.count_consistency_weight)
        or config.loss.count_consistency_weight < 0
    ):
        raise ValueError(
            "loss.count_consistency_weight must be finite and non-negative"
        )
    if config.loss.assignment_strategy not in {
        "prediction_hungarian",
        "fixed_anchor_hungarian",
        "fixed_anchor_one_to_many",
    }:
        raise ValueError(
            "loss.assignment_strategy must be prediction_hungarian, "
            "fixed_anchor_hungarian, or fixed_anchor_one_to_many"
        )
    if not config.loss.anchor_pyramid_levels or any(
        not isinstance(level, int) or isinstance(level, bool) or level < 1
        for level in config.loss.anchor_pyramid_levels
    ):
        raise ValueError("loss.anchor_pyramid_levels must contain positive integers")
    if len(set(config.loss.anchor_pyramid_levels)) != len(
        config.loss.anchor_pyramid_levels
    ):
        raise ValueError("loss.anchor_pyramid_levels must not contain duplicates")
    if (
        config.loss.assignment_strategy in {
            "fixed_anchor_hungarian",
            "fixed_anchor_one_to_many",
        }
        and sum(config.loss.anchor_pyramid_levels) > config.model.num_slots
    ):
        raise ValueError(
            "loss.anchor_pyramid_levels define more anchors than model.num_slots"
        )
    if (
        config.model.use_temporal_anchor_embedding
        and config.loss.assignment_strategy in {
            "fixed_anchor_hungarian",
            "fixed_anchor_one_to_many",
        }
        and config.model.temporal_anchor_levels != config.loss.anchor_pyramid_levels
    ):
        raise ValueError(
            "model.temporal_anchor_levels and loss.anchor_pyramid_levels must "
            "match when temporal anchor embeddings and fixed-anchor assignment "
            "are both enabled"
        )
    if (
        not math.isfinite(config.loss.anchor_center_tiebreak)
        or config.loss.anchor_center_tiebreak < 0
    ):
        raise ValueError("loss.anchor_center_tiebreak must be finite and non-negative")
    if (
        not math.isfinite(config.loss.assignment_presence_cost_weight)
        or config.loss.assignment_presence_cost_weight < 0
    ):
        raise ValueError(
            "loss.assignment_presence_cost_weight must be finite and non-negative"
        )
    if config.loss.presence_loss_type not in {"bce", "quality_focal"}:
        raise ValueError("loss.presence_loss_type must be 'bce' or 'quality_focal'")
    if (
        not math.isfinite(config.loss.quality_focal_beta)
        or config.loss.quality_focal_beta < 0
    ):
        raise ValueError("loss.quality_focal_beta must be finite and non-negative")
    if not 0.0 <= config.loss.quality_target_floor <= 1.0:
        raise ValueError("loss.quality_target_floor must be in [0, 1]")
    if not (
        0.0
        <= config.loss.anchor_negative_iou_threshold
        <= config.loss.anchor_positive_iou_threshold
        <= 1.0
    ):
        raise ValueError(
            "anchor IoU thresholds must satisfy 0 <= negative <= positive <= 1"
        )
    if not isinstance(config.loss.anchor_force_match, bool):
        raise ValueError("loss.anchor_force_match must be a boolean")
    for field_name in (
        "v36_membership_weight",
        "v36_start_weight",
        "v36_end_weight",
        "v36_offset_weight",
    ):
        value = getattr(config.loss, field_name)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"loss.{field_name} must be finite and non-negative")
    if (
        not math.isfinite(config.loss.v36_membership_pos_weight)
        or config.loss.v36_membership_pos_weight <= 0
    ):
        raise ValueError(
            "loss.v36_membership_pos_weight must be finite and positive"
        )
    if config.loss.boundary_loss_type not in {"cross_entropy", "one_hot_bce"}:
        raise ValueError(
            "loss.boundary_loss_type must be 'cross_entropy' or 'one_hot_bce'"
        )
    if config.training.head_only_warmup_steps < 0:
        raise ValueError("training.head_only_warmup_steps cannot be negative")
    if config.training.fusion_only_steps < 0:
        raise ValueError("training.fusion_only_steps cannot be negative")
    for field_name in ("backbone_warmup_steps", "head_warmup_steps"):
        value = getattr(config.training, field_name)
        if value is not None and (
            not isinstance(value, int) or isinstance(value, bool) or value < 0
        ):
            raise ValueError(f"training.{field_name} must be null or non-negative")
    if not isinstance(config.training.reset_presence_head_on_initialize, bool):
        raise ValueError(
            "training.reset_presence_head_on_initialize must be a boolean"
        )
    if not isinstance(config.training.reset_interval_output_on_initialize, bool):
        raise ValueError(
            "training.reset_interval_output_on_initialize must be a boolean"
        )
    if (
        config.training.reset_presence_head_on_initialize
        and config.training.initialize_from is None
    ):
        raise ValueError(
            "training.reset_presence_head_on_initialize requires "
            "training.initialize_from"
        )
    if config.evaluation.sweep_step <= 0:
        raise ValueError("evaluation.sweep_step must be positive")
    if not 0.0 <= config.evaluation.sweep_min <= config.evaluation.sweep_max <= 1.0:
        raise ValueError("evaluation sweep bounds must satisfy 0 <= min <= max <= 1")
    if not 0.0 <= config.evaluation.presence_threshold <= 1.0:
        raise ValueError("evaluation.presence_threshold must be in [0, 1]")
    if not config.evaluation.tiou_thresholds or any(
        threshold <= 0.0 or threshold > 1.0
        for threshold in config.evaluation.tiou_thresholds
    ):
        raise ValueError("evaluation.tiou_thresholds must contain values in (0, 1]")
    if (
        config.evaluation.temporal_nms_threshold is not None
        and not 0.0 <= config.evaluation.temporal_nms_threshold <= 1.0
    ):
        raise ValueError("evaluation.temporal_nms_threshold must be in [0, 1]")

    for name in ("dataset_root", "train_annotations", "val_annotations"):
        value = Path(getattr(config.data, name)).expanduser()
        if not value.exists():
            raise FileNotFoundError(f"data.{name} does not exist: {value}")

    pretrained = Path(config.model.pretrained_path).expanduser()
    if not (pretrained / "config.json").is_file():
        raise FileNotFoundError(
            f"model.pretrained_path must be the directory containing config.json: {pretrained}"
        )
    if config.training.initialize_from is not None:
        initialization_checkpoint = Path(
            config.training.initialize_from
        ).expanduser()
        if not initialization_checkpoint.is_file():
            raise FileNotFoundError(
                "training.initialize_from does not exist: "
                f"{initialization_checkpoint}"
            )

    # --- BF16 unpooled spatial cache + trainable spatial attention pooler -------------------
    if config.data.spatial_cache_root and config.data.video_feature_dir:
        raise ValueError(
            "data.spatial_cache_root (raw [T, S, 1024] tokens) and data.video_feature_dir "
            "(legacy spatially-averaged [T, 1024] npz) are mutually exclusive: set exactly one"
        )
    if config.data.spatial_cache_root:
        if not config.model.spatial_pooler_enabled:
            raise ValueError(
                "data.spatial_cache_root requires model.spatial_pooler_enabled=true: the raw "
                "[T, S, 1024] tokens have no meaning without a pooler, and silently falling "
                "back to a spatial mean would recreate the baseline instead of this arm"
            )
        root = Path(config.data.spatial_cache_root).expanduser()
        if not (root / "_manifests").is_dir():
            raise FileNotFoundError(
                f"data.spatial_cache_root does not look like the BF16 cache: {root}"
            )
        for name in ("spatial_cache_mapping_train", "spatial_cache_mapping_val"):
            value = getattr(config.data, name)
            if not value:
                raise ValueError(f"data.{name} is required with data.spatial_cache_root")
            for suffix in (".npz", ".json"):
                mapping_file = Path(str(value) + suffix).expanduser()
                if not mapping_file.is_file():
                    raise FileNotFoundError(
                        f"data.{name}: missing {mapping_file}. Check the released GAM mapping files."
                    )
        if config.data.spatial_cache_read_threads < 1:
            raise ValueError("data.spatial_cache_read_threads must be >= 1")
        if config.data.spatial_cache_host_lru_gib < 0:
            raise ValueError("data.spatial_cache_host_lru_gib cannot be negative")
    if config.model.spatial_pooler_enabled:
        if config.model.spatial_pooler_position not in {"pre_backbone", "post_backbone"}:
            raise ValueError("spatial_pooler_position must be pre_backbone or post_backbone")
        if config.model.spatial_pooler_input_residual not in {"none", "raw_mean"}:
            raise ValueError("spatial_pooler_input_residual must be none or raw_mean")
        if not config.data.spatial_cache_root:
            raise ValueError(
                "model.spatial_pooler_enabled requires data.spatial_cache_root: the pooler "
                "consumes raw [T, S, 1024] tokens, not the pre-averaged [T, 1024] farm"
            )
        if config.model.spatial_pooler_num_queries < 1:
            raise ValueError("model.spatial_pooler_num_queries (K) must be >= 1")
        if config.model.spatial_pooler_num_heads < 1:
            raise ValueError("model.spatial_pooler_num_heads must be >= 1")
        if config.model.spatial_pooler_ffn_dim < 1:
            raise ValueError("model.spatial_pooler_ffn_dim must be >= 1")
        if not config.model.spatial_pooler_layer_norm_eps > 0:
            raise ValueError("model.spatial_pooler_layer_norm_eps must be positive")
        if not config.model.spatial_pooler_query_init_std > 0:
            raise ValueError("model.spatial_pooler_query_init_std must be positive")
        for name in ("spatial_pooler_param_dtype", "spatial_pooler_compute_dtype"):
            value = getattr(config.model, name)
            if value not in {"float32", "bfloat16", "float16"}:
                raise ValueError(
                    f"model.{name} must be one of float32/bfloat16/float16, got {value!r}"
                )
        if config.model.spatial_pooler_time_chunk < 1:
            raise ValueError("model.spatial_pooler_time_chunk must be >= 1")
        if not config.training.pooler_lr > 0:
            raise ValueError("training.pooler_lr must be positive")
        if (
            config.training.pooler_warmup_steps is not None
            and config.training.pooler_warmup_steps < 0
        ):
            raise ValueError("training.pooler_warmup_steps cannot be negative")
