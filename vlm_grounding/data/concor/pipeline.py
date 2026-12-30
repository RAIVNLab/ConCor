# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Assembles the data pipeline of a run: preprocessors, loaders, model inputs.

    dataset.get(index, rng)      ->  sample              (vlm_grounding.data.concor.datasets)
    preprocessor(sample, rng)    ->  training example    (model inputs of the processor + labels)
    collator(examples)           ->  batch               (padded batch or packed row)
    forward_inputs(batch)        ->  arguments of `ConCorModel.forward`

The model inputs of an example are built by the processor of the model
(`vlm_grounding.models.shared.hf.processing_concor.ConCorProcessor`), the same code that inference runs. Training
reads an infinite, deterministic stream over a mixture of datasets and adds the labels
(`build_training_loader`); evaluation reads one dataset in order and needs the inputs only
(`build_evaluation_loader`).
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader, Dataset

from vlm_grounding.data.concor.collator import PaddedCollator
from vlm_grounding.data.concor.frames import load_frames
from vlm_grounding.data.concor.image_preprocessor import ImagePreprocessor
from vlm_grounding.data.concor.mixture import load_mixture, mixture_dataset_names
from vlm_grounding.data.concor.packing import PackedCollator, SequencePacker
from vlm_grounding.data.concor.shared_tables import load_shared_datasets
from vlm_grounding.data.concor.source_dataset import SourceDataset
from vlm_grounding.data.concor.stream import MixtureStream, SampleLoader, build_mixture_loaders
from vlm_grounding.data.concor.validation import validate_example, validate_inputs
from vlm_grounding.data.concor.video_preprocessor import ImageVideoPreprocessor, VideoPreprocessor
from vlm_grounding.models.shared.hf.configuration_concor import ConCorConfig
from vlm_grounding.models.shared.hf.processing_concor import (
    IMAGE_PAD_TOKEN,
    VIDEO_PAD_TOKEN,
    ConCorProcessor,
    ImageInputProcessor,
    InputCollator,
    VideoInputProcessor,
    model_inputs,
)

logger = logging.getLogger(__name__)


# ── preprocessors ─────────────────────────────────────────────────────────────


def build_preprocessor(
    processor: ConCorProcessor,
    *,
    video_max_frames: Optional[int] = 35,
    frame_sampling: str = "random_window",
    long_video_fps: Optional[float] = None,
    long_video_min_duration: float = 60.0,
    action_assignment: str = "temporal_multiscale",
    uint8_pixels: bool = True,
) -> ImageVideoPreprocessor:
    """The preprocessor of training samples for a model: model inputs and labels.

    Args:
        processor: the processor of the model.
        video_max_frames: cap on the frames of a clip; `None` never caps.
        frame_sampling: how a clip above `video_max_frames` is reduced (`random_window`
            or `uniform`).
        long_video_fps, long_video_min_duration: lower frame rate for long clips.
        action_assignment: assignment of actions to action bridge tokens.
        uint8_pixels: keep pixel patches uint8; they are normalized on the device.
    """
    config = processor.config
    presence_iou_candidates = config.presence_head_type == "presence_iou"
    image_inputs, video_inputs = processor.input_processors(
        uint8_pixels=uint8_pixels,
        video_max_frames=video_max_frames,
        frame_sampling=frame_sampling,
        long_video_fps=long_video_fps,
        long_video_min_duration=long_video_min_duration,
        frame_loader=load_frames,
    )
    image_preprocessor = ImagePreprocessor(image_inputs, config.bridge_grid_levels, presence_iou_candidates)
    if video_inputs is None:
        return ImageVideoPreprocessor(image_preprocessor, None)
    video_preprocessor = VideoPreprocessor(
        video_inputs,
        config.bridge_grid_levels,
        action_temporal_levels=config.action_temporal_levels,
        action_level_copies=config.action_level_copies,
        action_token_unit=config.action_token_unit,
        action_assignment=action_assignment,
        presence_iou_candidates=presence_iou_candidates,
    )
    return ImageVideoPreprocessor(image_preprocessor, video_preprocessor)


# ── training ──────────────────────────────────────────────────────────────────


def build_training_loader(
    processor: ConCorProcessor,
    build_dataset: Callable[[str], object],
    *,
    mixture: str,
    seed: int,
    batch_size: int,
    grad_accum_steps: int,
    num_workers: int,
    packing: bool,
    pack_max_tokens: int = 16384,
    pack_max_visual_tokens: Optional[int] = 10240,
    pack_buffer_size: int = 32,
    video_max_frames: Optional[int] = 35,
    long_video_fps: Optional[float] = None,
    long_video_min_duration: float = 60.0,
    action_assignment: str = "temporal_multiscale",
    shared_tables: bool = True,
    rank: int = 0,
    local_rank: int = 0,
    world_size: int = 1,
    resume_step: int = 0,
    resume_packer_states: Optional[Mapping[int, Mapping]] = None,
) -> DataLoader:
    """The training loader: an infinite stream of padded batches or packed rows.

    One item of the loader is one micro-batch of this process. The stream is a function of
    `seed`, the mixture, `world_size` and `num_workers` only, and a run that stops after
    `resume_step` optimizer steps continues with exactly the micro-batches it would have
    seen (`vlm_grounding.data.concor.stream.MixtureStream`).

    Args:
        processor: the processor of the model.
        build_dataset: `name -> dataset` for the training split (`vlm_grounding.data.concor.datasets`).
        mixture: mixture YAML file.
        batch_size: examples per micro-batch and process, without packing.
        grad_accum_steps: micro-batches per optimizer step.
        packing: pack examples into rows of `pack_max_tokens` tokens.
        resume_packer_states: packer states of this rank from a checkpoint (with packing).
    """
    config = processor.config
    preprocessor = build_preprocessor(
        processor,
        video_max_frames=video_max_frames,
        frame_sampling="random_window",
        long_video_fps=long_video_fps,
        long_video_min_duration=long_video_min_duration,
        action_assignment=action_assignment,
    )
    groups = load_mixture(mixture)

    def build_source(name: str) -> SourceDataset:
        return SourceDataset(build_dataset(name))

    if shared_tables:
        datasets, _ = load_shared_datasets(mixture_dataset_names(groups), build_source, local_rank, world_size)
        get_source = datasets.__getitem__
    else:
        get_source = build_source
    loaders, probabilities = build_mixture_loaders(
        groups, get_source, preprocessor, functools.partial(validate_example, merge_size=config.merge_size), seed
    )
    _check_supervision(config, loaders)

    tokenizer = processor.tokenizer
    collator = PaddedCollator(pad_token_id=tokenizer.pad_token_id, action_tokens=config.has_action_tokens)
    loader_workers = max(num_workers, 1)
    micro_batches_done = resume_step * grad_accum_steps
    loader_options = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)

    if packing:
        resuming = bool(resume_packer_states)
        stream = MixtureStream(
            loaders,
            probabilities,
            seed,
            packer_factory=functools.partial(
                SequencePacker,
                max_tokens=pack_max_tokens,
                max_visual_tokens=pack_max_visual_tokens or None,
                buffer_size=pack_buffer_size,
            ),
            resume_state=resume_packer_states if resuming else None,
            worker_pointer=micro_batches_done % loader_workers if resuming else 0,
            rank=rank,
            world_size=world_size,
        )
        collate = PackedCollator(
            collator,
            image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_PAD_TOKEN),
            video_token_id=tokenizer.convert_tokens_to_ids(VIDEO_PAD_TOKEN),
            max_tokens=pack_max_tokens,
            merge_size=config.merge_size,
        )
        return DataLoader(stream, batch_size=None, collate_fn=collate, **loader_options)

    global_batch_size = batch_size * world_size
    stream = MixtureStream(
        loaders,
        probabilities,
        seed,
        global_batch_size=global_batch_size,
        start_index=micro_batches_done * global_batch_size,
        worker_pointer=micro_batches_done % loader_workers,
        rank=rank,
        world_size=world_size,
    )
    return DataLoader(stream, batch_size=batch_size, collate_fn=collator, drop_last=True, **loader_options)


def _check_supervision(config: ConCorConfig, loaders: Sequence) -> None:
    """Every dataset of the mixture must be able to train the model at hand."""
    action_only = sorted(loader.name for loader in loaders if not loader.dataset.has_objects)
    if action_only and not config.has_action_tokens:
        raise ValueError(
            f"Datasets {action_only} annotate actions only, but the model has no action bridge tokens: "
            "they would train nothing. Remove them from the mixture or use a model with action tokens."
        )
    if config.has_action_tokens and not any(loader.dataset.has_actions for loader in loaders):
        logger.warning("The model has action bridge tokens, but no dataset of the mixture annotates actions.")


# ── evaluation ────────────────────────────────────────────────────────────────

# Example entries that an evaluation batch carries as lists, next to the model inputs.
EVALUATION_METADATA_KEYS = ("text", "original_size", "sampled_frame_indices", "dataset_name", "row_index", "sample")


class _EvaluationInputs:
    """The model inputs of a dataset sample, with the sample (the ground truth) next to them.

    The model inputs do not depend on the annotation, so an evaluation example is built by
    the input processors alone; the evaluators score the predictions against the sample.
    """

    def __init__(self, image_inputs: ImageInputProcessor, video_inputs: Optional[VideoInputProcessor]):
        self.image_inputs = image_inputs
        self.video_inputs = video_inputs

    def __call__(self, sample: dict, rng=None) -> dict:
        text = sample.get("text", "")
        if sample.get("video") is None:
            example = self.image_inputs(sample["image"], text)
        elif self.video_inputs is None:
            raise ValueError("This checkpoint stores no video processor: it takes images only.")
        else:
            example = self.video_inputs(sample["video"], text)
        example["sample"] = sample
        return example


class EvaluationExamples(Dataset):
    """Map-style view of one dataset for evaluation: item `i` is the example of row `i`.

    Rows are never replaced or skipped (predictions are scored against the ground truth of
    their own row), and a sample without any object is valid. Every example carries its
    `row_index` and its dataset `sample`.
    """

    def __init__(self, dataset, inputs: Callable, validate: Callable[[dict], Optional[str]], seed: int = 42):
        self.loader = SampleLoader(
            dataset,
            inputs,
            validate,
            seed=seed,
            allow_replacement=False,
            allow_zero_instances=True,
        )

    def __len__(self) -> int:
        return len(self.loader)

    def __getitem__(self, index: int) -> dict:
        example = self.loader.get(index, epoch=0)
        example["row_index"] = int(index)
        return example


def build_evaluation_loader(
    processor: ConCorProcessor,
    dataset,
    *,
    batch_size: int = 1,
    num_workers: int = 8,
    video_fps: Optional[float] = None,
    video_max_frames: Optional[int] = None,
    seed: int = 42,
    sampler: Optional[Sequence[int]] = None,
) -> DataLoader:
    """A loader over the rows of one evaluation dataset, in order.

    Videos are sampled at the model's frame rate over the whole clip: by default the number
    of frames is not capped.

    Args:
        processor: the processor of the model.
        dataset: a dataset of the validation split (`vlm_grounding.data.concor.datasets.build_dataset`).
        batch_size: samples per padded batch.
        video_fps: frame rate of video inputs; defaults to the model's.
        video_max_frames: cap on the frames of a clip (evenly thinned); `None` = no cap.
        sampler: the rows to evaluate, e.g. the share of one process; default: all rows.
    """
    config = processor.config
    image_inputs, video_inputs = processor.input_processors(
        video_fps=video_fps, video_max_frames=video_max_frames, frame_loader=load_frames
    )
    examples = EvaluationExamples(
        dataset,
        _EvaluationInputs(image_inputs, video_inputs),
        functools.partial(validate_inputs, merge_size=config.merge_size),
        seed=seed,
    )
    return DataLoader(
        examples,
        batch_size=batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=InputCollator(
            pad_token_id=processor.tokenizer.pad_token_id,
            action_tokens=config.has_action_tokens,
            metadata_keys=EVALUATION_METADATA_KEYS,
        ),
        pin_memory=True,
    )


# ── model inputs ──────────────────────────────────────────────────────────────

_PACKED_KEYS = ("sample_ids", "position_ids", "num_visual_tokens", "sample_modality")


def forward_inputs(
    batch: Mapping[str, Any],
    device: torch.device,
    pixel_normalizers: Optional[Mapping[str, Callable[[torch.Tensor], torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Arguments of `ConCorModel.forward` for a padded batch or a packed row.

    Moves the tensors to `device`. uint8 pixel patches are rescaled and normalized there
    by `pixel_normalizers` (`vlm_grounding.data.concor.pixel_normalization.pixel_normalizers`).
    """
    inputs = model_inputs(batch, device)
    for key, modality in (("pixel_values", "image"), ("pixel_values_videos", "video")):
        patches = inputs[key]
        if patches is not None and patches.dtype == torch.uint8:
            if pixel_normalizers is None:
                raise ValueError(f"{key} holds uint8 patches; pass the pixel normalizers of the processor.")
            inputs[key] = pixel_normalizers[modality](patches)

    if batch.get("packed", False):
        for key in _PACKED_KEYS:
            value = batch.get(key)
            inputs[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        # The segment boundaries stay on the host: the attention kernels read them from there.
        inputs["cu_seqlens"] = batch["cu_seqlens"].numpy()
        inputs["max_seqlen"] = int(batch["max_seqlen"])
        inputs["head_groups"] = batch["head_groups"]
        inputs["head_token_indices"] = batch.get("head_token_indices")
    return inputs


__all__ = [
    "EVALUATION_METADATA_KEYS",
    "EvaluationExamples",
    "build_evaluation_loader",
    "build_preprocessor",
    "build_training_loader",
    "forward_inputs",
]
