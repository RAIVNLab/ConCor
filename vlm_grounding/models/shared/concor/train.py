# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Task adapter for ConCor-1 and ConCor-2.

One *step* is one optimizer update. It accumulates the gradients of `grad_accum_steps`
micro-batches on every process; a micro-batch is a padded batch of `batch_size` samples
or, with sequence packing, one packed row. The backbone runs under bfloat16 autocast and
the losses are computed in float32.

"""

from __future__ import annotations

import logging
import os
import random
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from vlm_grounding.data.concor.datasets import build_dataset, is_video_dataset
from vlm_grounding.data.concor.mixture import load_mixture, mixture_dataset_names
from vlm_grounding.data.concor.paths import load_data_paths
from vlm_grounding.data.concor.pipeline import build_training_loader, forward_inputs
from vlm_grounding.data.concor.pixel_normalization import pixel_normalizers
from vlm_grounding.engine.distributed import DistributedContext, all_reduce_sum, barrier
from vlm_grounding.engine.settings import to_dict
from vlm_grounding.engine.trainer import Step, StepEnd, TrainingTask
from vlm_grounding.engine.update import UpdateResult
from vlm_grounding.models.shared.concor import checkpoint as checkpoints
from vlm_grounding.models.shared.concor.embedding_freeze import PretrainedEmbeddingFreeze
from vlm_grounding.models.shared.concor.losses import (
    SUPERVISION_TERMS,
    ConCorCriterion,
    LossOutput,
    LossWeights,
    summarize_diagnostics,
)
from vlm_grounding.models.shared.concor.optim import LearningRates, build_optimizer, set_learning_rates
from vlm_grounding.models.shared.concor.settings import TrainSettings
from vlm_grounding.models.shared.hf.modeling_concor import ConCorModel, PackedConCorOutput, packed_rows_supported
from vlm_grounding.models.shared.hf.processing_concor import ConCorProcessor

logger = logging.getLogger(__name__)


@dataclass
class ResumeState:
    """What a run continues from: nothing, or the newest checkpoint of its output folder."""

    step: int = 0
    directory: str | None = None
    packer_states: dict[int, dict] | None = None
    wandb_id: str | None = None


class ConCorTask:
    """Trains a ConCor model as described by `TrainSettings`.

    Args:
        settings: the training recipe (`vlm_grounding.load_train_settings`).
        context: rank layout of this process (`vlm_grounding.engine.distributed.init_distributed`).
    """

    def __init__(self, settings: TrainSettings, context: DistributedContext):
        self.settings = settings
        self.context = context
        self.device = context.device
        data, loss = settings.data, settings.loss
        if data.packing and loss.normalization != "sample":
            raise ValueError(
                "data.packing=true needs loss.normalization=sample: a packed row holds a varying number of "
                "samples, so the loss is normalized per sample over the optimizer step."
            )
        if data.packing and not packed_rows_supported():
            raise RuntimeError(
                "Sequence packing needs the `flash-linear-attention` and `causal-conv1d` kernels of the backbone's "
                "linear-attention layers (see the installation notes). Install them or set data.packing=false."
            )

    def _packer_layout(self) -> Dict[str, int]:
        """Everything the packed data stream of a process depends on, besides the seed and the mixture."""
        data, context = self.settings.data, self.context
        return {
            "rank": context.rank,
            "world_size": context.world_size,
            "num_workers": max(data.num_workers, 1),
            "pack_max_tokens": data.pack_max_tokens,
            "pack_max_visual_tokens": data.pack_max_visual_tokens,
            "pack_buffer_size": data.pack_buffer_size,
        }

    # ── setup ────────────────────────────────────────────────────────────────

    def _build_model(self) -> ConCorModel:
        model_settings, run = self.settings.model, self.settings.run
        model = ConCorModel.from_backbone(
            model_settings.backbone,
            model_name=model_settings.name,
            attn_implementation=model_settings.attn_implementation,
            pretrained_backbone=model_settings.pretrained_backbone,
            **model_settings.architecture,
        )
        if not run.tune_vision_encoder:
            for parameter in model.backbone.visual.parameters():
                parameter.requires_grad = False
        model.to(self.device)
        counts = model.enable_activation_checkpointing(run.activation_checkpointing)
        if self.context.is_main:
            num_parameters = sum(parameter.numel() for parameter in model.parameters())
            logger.info(
                "Model %s on %s: %.2fM parameters, %d object and %d action bridge tokens.",
                model_settings.name,
                model_settings.backbone,
                num_parameters / 1e6,
                model.config.num_bridge_tokens,
                model.config.num_action_tokens,
            )
            if any(counts.values()):
                logger.info(
                    "Activation checkpointing: %d decoder layers, %d vision blocks.", counts["llm"], counts["vit"]
                )
        return model

    def _restore_weights(self, model: ConCorModel) -> ResumeState:
        """Load the newest checkpoint of the output folder, or the weights to start from."""
        run, context = self.settings.run, self.context
        directory = checkpoints.latest_checkpoint(run.output_dir)
        if directory is None:
            if run.init_checkpoint is not None:
                missing, unexpected = checkpoints.initialize_from_weights(
                    model, checkpoints.read_state_dict(run.init_checkpoint)
                )
                if context.is_main:
                    logger.info(
                        "Initialized from %s (%d parameters keep their fresh initialization, %d unused).",
                        run.init_checkpoint,
                        len(missing),
                        len(unexpected),
                    )
            return ResumeState()

        model.load_state_dict(checkpoints.read_state_dict(directory))
        state = checkpoints.read_trainer_state(directory, context.rank) or {}
        resume = ResumeState(step=int(state.get("step", 0)), directory=directory, wandb_id=state.get("wandb_id"))

        if self.settings.data.packing:
            saved = state.get("packing") or {}
            layout = self._packer_layout()
            saved_layout = {key: saved.get(key) for key in layout}
            if saved_layout == layout:
                resume.packer_states = {int(worker): dict(value) for worker, value in saved["states"].items()}
            else:
                logger.warning(
                    "The checkpoint was written with the packing layout %s, this run uses %s: the data stream "
                    "restarts from its beginning instead of continuing exactly.",
                    saved_layout,
                    layout,
                )
        if "rng" in state and state.get("world_size") == context.world_size:
            random.setstate(state["rng"]["python"])
            np.random.set_state(state["rng"]["numpy"])
            torch.random.set_rng_state(state["rng"]["torch"])
            if self.device.type == "cuda" and state["rng"].get("cuda") is not None:
                torch.cuda.set_rng_state(state["rng"]["cuda"], self.device)
        if context.is_main:
            logger.info("Resuming from %s (step %d).", directory, resume.step)
        return resume

    def _freeze_pretrained_embeddings(self, model: ConCorModel) -> Optional[PretrainedEmbeddingFreeze]:
        if not self.settings.run.freeze_pretrained_embeddings:
            return None
        config = model.config
        freeze = PretrainedEmbeddingFreeze(
            model.get_input_embeddings(), list(config.bridge_token_ids) + list(config.action_token_ids)
        )
        freeze.install()
        if self.context.is_main:
            freeze.snapshot()
        return freeze

    def _build_optimizer(self, model: ConCorModel, resume: ResumeState, freeze) -> torch.optim.Optimizer:
        optim = self.settings.optim
        optimizer = build_optimizer(
            model,
            LearningRates(heads=optim.head_lr, presence_heads=optim.presence_lr, backbone=optim.backbone_lr),
            fused=optim.fused_adamw,
        )
        if resume.directory is not None:
            path = os.path.join(resume.directory, "optimizer.pt")
            if os.path.isfile(path):
                optimizer.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
                if freeze is not None:
                    freeze.reset_optimizer_state(optimizer)
            else:
                logger.warning("%s has no optimizer state; the optimizer starts fresh.", resume.directory)
        return optimizer

    def _build_processor(self, model: ConCorModel) -> ConCorProcessor:
        """The processor of the model, which is saved with every checkpoint.

        A model whose mixture holds no video dataset is an image model: its checkpoints
        store no video processor and take images only.
        """
        dataset_names = mixture_dataset_names(load_mixture(self.settings.data.mixture))
        return ConCorProcessor.from_backbone(
            self.settings.model.backbone, model.config, video=any(is_video_dataset(name) for name in dataset_names)
        )

    def _build_loader(self, processor: ConCorProcessor, resume: ResumeState):
        settings, context = self.settings, self.context
        data, optim = settings.data, settings.optim
        paths = load_data_paths(data.paths)
        return build_training_loader(
            processor,
            lambda name: build_dataset(name, "train", paths),
            mixture=data.mixture,
            seed=settings.run.seed,
            batch_size=optim.batch_size,
            grad_accum_steps=optim.grad_accum_steps,
            num_workers=data.num_workers,
            packing=data.packing,
            pack_max_tokens=data.pack_max_tokens,
            pack_max_visual_tokens=data.pack_max_visual_tokens,
            pack_buffer_size=data.pack_buffer_size,
            video_max_frames=data.video_max_frames,
            long_video_fps=data.long_video_fps,
            long_video_min_duration=data.long_video_min_duration,
            action_assignment=data.action_assignment,
            shared_tables=data.shared_tables,
            rank=context.rank,
            local_rank=context.local_rank,
            world_size=context.world_size,
            resume_step=resume.step,
            resume_packer_states=resume.packer_states,
        )

    def _init_wandb(self, resume: ResumeState):
        """Start (or continue) the Weights & Biases run on the main process, if enabled.

        The API key is read from the environment (`WANDB_API_KEY`) or from `wandb login`.
        A failure to start the run is logged and training continues without it.
        """
        settings = self.settings.run.wandb
        if not (settings.enabled and self.context.is_main):
            return None
        try:
            import wandb

            return wandb.init(
                project=settings.project,
                entity=settings.entity,
                name=settings.name or os.path.basename(os.path.normpath(self.settings.run.output_dir)),
                id=resume.wandb_id,
                resume="allow" if resume.wandb_id else None,
                config=to_dict(self.settings),
            )
        except Exception as exception:  # logging must never stop a run
            logger.warning("Weights & Biases is disabled for this run: %s", exception)
            return None

    # ── one micro-batch ──────────────────────────────────────────────────────

    @staticmethod
    def _compute_loss(criterion: ConCorCriterion, output, batch: Mapping) -> LossOutput:
        """Loss of a padded batch, or the sum over the head groups of a packed row."""
        if not isinstance(output, PackedConCorOutput):
            return criterion(output, batch)
        # The model runs the heads once per head group, in the order of the collator's `head_groups`.
        head_groups = batch["head_groups"] or [list(range(int(batch["num_samples"])))]
        if len(head_groups) != len(output.groups):
            raise RuntimeError(f"{len(output.groups)} head-group outputs for {len(head_groups)} head groups.")
        loss = None
        for group, sample_positions in zip(output.groups, head_groups):
            group_loss = criterion(group, criterion.select_group_labels(batch, sample_positions))
            loss = group_loss if loss is None else loss + group_loss
        return loss

    # ── training ─────────────────────────────────────────────────────────────

    def setup(self) -> TrainingTask:
        settings, context, device = self.settings, self.context, self.device
        optim, run = settings.optim, settings.run
        world_size, accum_steps = context.world_size, optim.grad_accum_steps

        torch.manual_seed(run.seed)
        np.random.seed(run.seed)

        raw_model = self._build_model()
        resume = self._restore_weights(raw_model)
        freeze = self._freeze_pretrained_embeddings(raw_model)
        model = raw_model
        if context.is_distributed:
            model = DistributedDataParallel(
                raw_model,
                device_ids=[context.local_rank],
                find_unused_parameters=False,
                gradient_as_bucket_view=run.ddp_gradient_as_bucket_view,
            )
        optimizer = self._build_optimizer(raw_model, resume, freeze)
        criterion = ConCorCriterion(
            raw_model.config,
            LossWeights(
                presence=settings.loss.presence,
                mask_bce=settings.loss.mask_bce,
                mask_dice=settings.loss.mask_dice,
                text=settings.loss.text,
                action_presence=settings.loss.action_presence,
                action_text=settings.loss.action_text,
                action_temporal=settings.loss.action_temporal,
            ),
            normalization=settings.loss.normalization,
        )
        per_sample = settings.loss.normalization == "sample"

        processor = self._build_processor(raw_model)
        normalizers = pixel_normalizers(processor)
        loader = self._build_loader(processor, resume)
        wandb_run = self._init_wandb(resume)

        # The learning-rate schedule spans `max_steps`; the run may stop earlier, at `stop_step`.
        last_step = optim.last_step
        if context.is_main:
            logger.info(
                "Training to step %d of a %d-step learning-rate schedule: %d micro-batch(es) per step on "
                "%d process(es), %s, loss normalization %r.",
                last_step,
                optim.max_steps,
                accum_steps,
                world_size,
                f"packed rows of {settings.data.pack_max_tokens} tokens"
                if settings.data.packing
                else f"batches of {optim.batch_size}",
                settings.loss.normalization,
            )
        if settings.data.shared_tables:
            from vlm_grounding.data.concor.shared_tables import freeze_heap

            freeze_heap()  # keep the dataset objects shared with the loader workers
        model.train()
        batches = iter(loader)

        step = resume.step
        set_learning_rates(optimizer, step, optim.max_steps, optim.warmup_steps, optim.lr_final_ratio)
        packer_states: Dict[int, dict] = dict(resume.packer_states or {})
        num_skipped_steps = 0
        step_seconds = deque(maxlen=100)
        max_grad_norm = optim.max_grad_norm if optim.max_grad_norm > 0 else float("inf")

        def prepare(step: int) -> Step:
            started = time.monotonic()
            log_console = step % run.log_interval == 0
            log_wandb = wandb_run is not None and step % run.wandb.log_interval == 0
            report = log_console or (run.wandb.enabled and step % run.wandb.log_interval == 0)

            # All micro-batches of the step are fetched first: under `sample` normalization
            # every loss term is divided by the number of samples that carry it over the
            # whole step and all processes, which has to be known before the first backward.
            micro_batches = [next(batches) for _ in range(accum_steps)]
            local_counts = torch.stack([criterion.count_valid_samples(batch) for batch in micro_batches]).sum(dim=0)
            num_local_samples = sum(int(batch["num_instances"].shape[0]) for batch in micro_batches)
            reduced = all_reduce_sum(
                torch.cat([torch.tensor([num_local_samples], dtype=torch.long), local_counts]), context
            )
            num_step_samples = int(reduced[0])
            valid_counts = dict(zip(SUPERVISION_TERMS, reduced[1:].tolist()))

            term_sums: Dict[str, torch.Tensor] = {}
            diagnostics: Dict[str, torch.Tensor] = {}
            num_tokens = 0
            fill_ratio = 0.0

            def forward(index):
                nonlocal num_tokens, fill_ratio
                batch = micro_batches[index]
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    output = model(**forward_inputs(batch, device, normalizers))
                loss = self._compute_loss(criterion, output, batch)
                if report:
                    for name, value in loss.terms.items():
                        term_sums[name] = value.detach() if name not in term_sums else term_sums[name] + value.detach()
                    for name, value in loss.diagnostics.items():
                        diagnostics[name] = value if name not in diagnostics else diagnostics[name] + value
                num_tokens += int(batch["attention_mask"].sum())
                fill_ratio += float(batch.get("fill_ratio", 0.0)) / accum_steps
                packer_state = batch.get("packer_state")
                if packer_state is not None:
                    packer_states[int(packer_state["worker"])] = dict(packer_state)

                return criterion.step_objective(loss, valid_counts, world_size, accum_steps)

            def save():
                self._save_checkpoint(raw_model, optimizer, processor, step, packer_states, wandb_run)
                if freeze is not None and context.is_main:
                    freeze.log_verification(f"step {step}, checkpoint")

            def report_step(result: UpdateResult) -> StepEnd:
                nonlocal num_skipped_steps
                grad_norm = result.grad_norm
                if result.skipped:
                    num_skipped_steps += 1
                    if context.is_main:
                        logger.warning(
                            "Step %d: non-finite gradient norm, step skipped (%d skipped so far).",
                            step, num_skipped_steps,
                        )

                if (
                    freeze is not None
                    and context.is_main
                    and run.verify_frozen_embeddings_interval > 0
                    and step % run.verify_frozen_embeddings_interval == 0
                ):
                    freeze.log_verification(f"step {step}")

                seconds = time.monotonic() - started
                step_seconds.append(seconds)
                if report:
                    metrics = self._step_metrics(term_sums, diagnostics, valid_counts, per_sample, accum_steps)
                    if context.is_main:
                        learning_rates = {group["name"]: group["lr"] for group in optimizer.param_groups}
                        if log_console:
                            logger.info(
                                "Step %d: loss=%.6f, %s, lr=[%s], grad_norm=%.3f, samples=%d, tok/s=%.0f, "
                                "step_time=%.2fs%s, mem=%.1fGiB",
                                step,
                                metrics["loss"],
                                ", ".join(f"{name}={value:.4f}" for name, value in metrics.items() if name != "loss"),
                                ", ".join(f"{name}={value:.2e}" for name, value in learning_rates.items()),
                                float(grad_norm),
                                num_step_samples,
                                num_tokens / seconds,
                                seconds,
                                f", fill={fill_ratio:.2f}" if settings.data.packing else "",
                                torch.cuda.max_memory_allocated() / 2**30,
                            )
                        if log_wandb:
                            logged = {f"train/{name}": value for name, value in metrics.items()}
                            logged.update({f"optim/lr_{name}": value for name, value in learning_rates.items()})
                            logged.update(
                                {
                                    "optim/grad_norm": float(grad_norm),
                                    "optim/skipped_steps": num_skipped_steps,
                                    "data/samples_per_step": num_step_samples,
                                    "data/fill_ratio": fill_ratio,
                                    "throughput/tokens_per_second": num_tokens / seconds,
                                    "throughput/seconds_per_step": sum(step_seconds) / len(step_seconds),
                                    "system/peak_memory_gib": torch.cuda.max_memory_allocated() / 2**30,
                                }
                            )
                            wandb_run.log(logged, step=step)

                permanent = step % run.save_interval == 0 or step == last_step
                temporary = run.save_latest_interval > 0 and step % run.save_latest_interval == 0
                return StepEnd(save=save if permanent or temporary else None)

            return Step(
                accum_steps, forward, report_step,
                before_step=lambda: set_learning_rates(
                    optimizer, step, optim.max_steps, optim.warmup_steps, optim.lr_final_ratio
                ),
            )

        return TrainingTask(
            name=settings.model.name, module=raw_model, optimizer=optimizer,
            ddp=model if context.is_distributed else None, max_grad_norm=max_grad_norm,
            first_step=resume.step, last_step=max(resume.step, last_step), prepare=prepare,
            close=wandb_run.finish if wandb_run is not None else None,
        )

    def _step_metrics(
        self,
        term_sums: Mapping[str, torch.Tensor],
        diagnostics: Mapping[str, torch.Tensor],
        valid_counts: Mapping[str, int],
        per_sample: bool,
        accum_steps: int,
    ) -> Dict[str, float]:
        """The loss terms of a step as optimized, averaged over all processes.

        Every process calls this on the same steps (it synchronizes them). Under `sample`
        normalization a term is its sum over the step divided by the number of samples that
        carry it; under `instance` normalization it is the mean over the micro-batches.
        `loss` is the sum of the terms.
        """
        context = self.context
        names = [name for name in SUPERVISION_TERMS if name in term_sums]
        diagnostic_names = sorted(diagnostics)
        values = [term_sums[name].reshape(()).double() for name in names]
        values += [diagnostics[name].reshape(()).double() for name in diagnostic_names]
        totals = all_reduce_sum(torch.stack(values).cpu(), context).tolist()

        metrics: Dict[str, float] = {}
        for name, total in zip(names, totals):
            if per_sample:
                metrics[name] = total / max(int(valid_counts[name]), 1)
            else:
                metrics[name] = total / (accum_steps * context.world_size)
        metrics = {"loss": sum(metrics.values()), **metrics}
        metrics.update(summarize_diagnostics(dict(zip(diagnostic_names, totals[len(names) :]))))
        return metrics

    # ── checkpoints ──────────────────────────────────────────────────────────

    def _save_checkpoint(self, model, optimizer, processor, step: int, packer_states: Mapping[int, dict], wandb_run):
        """Write `step<N>/`: the model, processor and optimizer from the main process, the state of every process."""
        settings, context = self.settings, self.context
        data, optim, run = settings.data, settings.optim, settings.run
        directory = checkpoints.step_dir(run.output_dir, step)
        state = {
            "step": step,
            "world_size": context.world_size,
            "packing": (
                {
                    **self._packer_layout(),
                    "states": {int(worker): dict(value) for worker, value in packer_states.items()},
                }
                if data.packing
                else None
            ),
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.random.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
            },
            "wandb_id": wandb_run.id if wandb_run is not None else None,
            "settings": to_dict(settings),
        }
        if context.is_main:
            os.makedirs(directory, exist_ok=True)
            processor.save_pretrained(directory)
        checkpoints.save_checkpoint(
            directory,
            model if context.is_main else None,
            optimizer if context.is_main else None,
            state,
            context.rank,
        )
        barrier(context)
        if context.is_main:
            permanent = step % run.save_interval == 0 or step == optim.last_step
            logger.info("Saved checkpoint %s%s", directory, "" if permanent else " (kept until the next one)")
            if run.save_latest_interval > 0:
                checkpoints.remove_temporary_checkpoints(run.output_dir, step, run.save_interval, optim.last_step)


__all__ = ["ConCorTask"]
