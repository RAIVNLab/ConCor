# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Evaluation of a ConCor checkpoint on the correspondence benchmarks.

Three kinds of benchmarks are evaluated, each with its own thresholds:

* `image`   object correspondences in images;
* `video`   object correspondences in videos (mask tubes over the input frames);
* `action`  action correspondences in videos (temporal masks over the input frames).

A video benchmark that is listed under both `video` and `action` runs the model once; the
same forward pass gives its object and action correspondences. Videos are sampled at the
model's frame rate over the whole clip: evaluation never caps the number of frames.

Every sample is scored on its own and the metrics are averaged over the scored samples
(`vlm_grounding.evaluation.concor`). With several processes (`torchrun`), the samples are split between
them and the per-sample metrics are merged, so the result does not depend on the number of
processes up to the rounding of batched inference.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Iterable, List, Optional, Sequence

import torch

from vlm_grounding.data.concor.datasets import build_dataset, is_video_dataset
from vlm_grounding.data.concor.paths import load_data_paths
from vlm_grounding.data.concor.pipeline import build_evaluation_loader
from vlm_grounding.engine.distributed import DistributedContext
from vlm_grounding.evaluation.concor import (
    ActionEvaluator,
    ImageEvaluator,
    VideoEvaluator,
    action_ground_truth,
    image_ground_truth,
    merge_benchmarks,
    video_ground_truth,
)
from vlm_grounding.evaluation.runner import Evaluation, EvaluationTask, Metrics, Results, write_summary
from vlm_grounding.models.shared.concor.settings import EvalSettings
from vlm_grounding.models.shared.hf.modeling_concor import ConCorModel
from vlm_grounding.models.shared.hf.processing_concor import (
    ActionThresholds,
    ConCorProcessor,
    ObjectThresholds,
    decode_sample,
    model_inputs,
)

logger = logging.getLogger(__name__)

# Every metric is the mean over the samples of the union.
MERGED_BENCHMARKS: dict[str, Sequence[str]] = {"groundedref_video": ("revos", "ref_ytvos")}

def _benchmark_dir(output_dir: str, task: str, dataset_name: str) -> str:
    return os.path.join(output_dir, task, dataset_name.replace("/", "_"))


class ConCorEvaluation:
    """Prepares the benchmarks of an evaluation file for one checkpoint.

    Args:
        settings: the evaluation recipe (`vlm_grounding.engine.settings.load_eval_settings`).
        context: rank layout of this process.
    """

    def __init__(self, settings: EvalSettings, context: DistributedContext):
        if not settings.model.checkpoint:
            raise ValueError("No checkpoint to evaluate: set model.checkpoint or pass --checkpoint.")
        self.settings = settings
        self.context = context
        self.device = context.device
        checkpoint = settings.model.checkpoint
        self.model = ConCorModel.from_pretrained(checkpoint, attn_implementation=settings.model.attn_implementation)
        self.model.to(self.device).eval()
        self.config = self.model.config
        self.processor = ConCorProcessor.from_pretrained(checkpoint, config=self.config)
        self.paths = load_data_paths(settings.data.paths)

    def task(self) -> EvaluationTask:
        return EvaluationTask(
            self.model, model_inputs, self.datasets, self.finish,
            groups=("image", "video", "action"), record=self._record, autocast_dtype=torch.bfloat16,
        )

    def evaluate_dataset(
        self,
        dataset_name: str,
        object_thresholds: ObjectThresholds | None,
        action_thresholds: ActionThresholds | None,
        batch_size: int,
    ) -> dict[str, Metrics]:
        """The native single-dataset API returns objects/actions without writing a report."""
        dataset = self.dataset(dataset_name, object_thresholds, action_thresholds, batch_size)
        values = Evaluation(self.context, self.task()).evaluate_dataset(dataset)
        return {"actions" if group == "action" else "objects": metrics for group, metrics in values.items()}

    def dataset(
        self,
        dataset_name: str,
        object_thresholds: Optional[ObjectThresholds],
        action_thresholds: Optional[ActionThresholds],
        batch_size: int,
    ) -> ConCorBenchmark:
        return ConCorBenchmark(self, dataset_name, object_thresholds, action_thresholds, batch_size)

    def datasets(self, only: Optional[Sequence[str]]) -> Iterable[ConCorBenchmark]:
        settings = self.settings
        selected = None if only is None else set(only)

        def wanted(names: Sequence[str]) -> List[str]:
            return [name for name in names if selected is None or name in selected]

        image_thresholds = _object_thresholds(settings.image)
        for name in wanted(settings.image.datasets):
            yield self.dataset(name, image_thresholds, None, settings.image.batch_size)

        video_thresholds = _object_thresholds(settings.video)
        if video_thresholds.mask_upsampling != "logits":
            raise ValueError("video.mask_upsampling: the masks of videos are upsampled as logits.")
        action_thresholds = ActionThresholds(
            score=settings.action.score_threshold,
            temporal=settings.action.temporal_threshold,
            text=settings.action.text_threshold,
            nms_iou=settings.action.nms_iou_threshold,
        )
        video_names = wanted(settings.video.datasets)
        action_names = wanted(settings.action.datasets)
        for name in video_names + [name for name in action_names if name not in video_names]:
            yield self.dataset(
                name,
                video_thresholds if name in video_names else None,
                action_thresholds if name in action_names else None,
                settings.video.batch_size,
            )

    def finish(self, results: Results) -> None:
        for merged_name, parts in MERGED_BENCHMARKS.items():
            if all(part in results["video"] for part in parts):
                merged = merge_benchmarks([results["video"][part] for part in parts])
                results["video"][merged_name] = merged
                self._record("video", merged_name, merged)
        self._write_summary(results)

    def _record(self, task: str, name: str, metrics: Metrics) -> None:
        thresholds = getattr(self.settings, task)
        directory = _benchmark_dir(self.settings.output_dir, task, name)
        os.makedirs(directory, exist_ok=True)
        record = {
            "dataset": name,
            "task": task,
            "checkpoint": self.settings.model.checkpoint,
            "thresholds": {
                key: value
                for key, value in vars(thresholds).items()
                if key.endswith("threshold") or key == "mask_upsampling"
            },
            "metrics": metrics,
        }
        with open(os.path.join(directory, "metrics.json"), "w") as handle:
            json.dump(record, handle, indent=2)
        main_metrics = ", ".join(
            f"{key}={100 * value:.2f}" for key, value in metrics.items() if not key.startswith("num_")
        )
        logger.info("%s / %s (%d samples): %s", task, name, metrics["num_samples"], main_metrics)

    def _write_summary(self, results) -> None:
        """One table per task, metrics in percent."""
        titles = {
            "image": "Object correspondences in images",
            "video": "Object correspondences in videos",
            "action": "Action correspondences in videos",
        }
        write_summary(
            self.settings.output_dir, self.settings.model.checkpoint,
            {title: results[task] for task, title in titles.items()},
        )


class ConCorBenchmark:
    """ConCor loaders, shared object/action decoding, and per-rank correspondence metrics."""

    units = None

    def __init__(self, adapter, name, object_thresholds, action_thresholds, batch_size):
        self.name = name
        self.adapter = adapter
        self.context = adapter.context
        self.dataset = build_dataset(name, "validation", adapter.paths)
        self.video = is_video_dataset(name)
        self.object_thresholds = object_thresholds
        self.action_thresholds = action_thresholds
        self.batch_size = batch_size
        if action_thresholds is not None and not (self.video and adapter.config.has_action_tokens):
            raise ValueError(f"{name}: action correspondences need a video benchmark and a model with actions.")
        self.evaluators = {}
        if object_thresholds is not None:
            if self.video:
                self.evaluators["video"] = VideoEvaluator()
            else:
                self.evaluators["image"] = ImageEvaluator()
        if action_thresholds is not None:
            self.evaluators["action"] = ActionEvaluator()
        self.merged = {}

    def batches(self, unit: int):
        return build_evaluation_loader(
            self.adapter.processor, self.dataset, batch_size=self.batch_size,
            num_workers=self.adapter.settings.data.num_workers,
            sampler=list(range(unit, len(self.dataset), self.context.world_size)),
        )

    def update(self, batch, output) -> None:
        for index, (row, sample) in enumerate(zip(batch["row_index"], batch["sample"])):
            prediction = decode_sample(
                self.adapter.config, output, batch, index, self.object_thresholds, self.action_thresholds,
                to_numpy=False, objects=self.object_thresholds is not None, actions=self.action_thresholds is not None,
            )
            if not self.video:
                self.evaluators["image"].update(
                    prediction["objects"], image_ground_truth(sample, batch["original_size"][index]), row
                )
                continue
            frames = prediction["frame_indices"]
            if "video" in self.evaluators:
                self.evaluators["video"].update(prediction["objects"], video_ground_truth(sample, frames), row)
            if "action" in self.evaluators:
                self.evaluators["action"].update(prediction["actions"], action_ground_truth(sample, frames), row)

    def _path(self, task: str, rank: int) -> str:
        tag = "actions" if task == "action" else "objects"
        filename = f"{tag}_{self.name.replace('/', '_')}_rank{rank}.pt"
        return os.path.join(self.adapter.settings.output_dir, ".processes", filename)

    def save_rank(self) -> None:
        if not self.context.is_distributed:
            self.merged = self.evaluators
            return
        for task, evaluator in self.evaluators.items():
            path = self._path(task, self.context.rank)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(evaluator, path)

    def merge_rank(self, rank: int) -> None:
        if not self.context.is_distributed:
            return
        for task, evaluator in self.evaluators.items():
            path = self._path(task, rank)
            if task not in self.merged:
                self.merged[task] = type(evaluator)()
            self.merged[task].merge(torch.load(path, weights_only=False))
            os.remove(path)

    def compute(self) -> dict[str, Metrics]:
        return {task: evaluator.compute() for task, evaluator in self.merged.items()}


def _object_thresholds(section) -> ObjectThresholds:
    return ObjectThresholds(
        score=section.score_threshold,
        mask=section.mask_threshold,
        text=section.text_threshold,
        nms_iou=section.nms_iou_threshold,
        mask_upsampling=section.mask_upsampling,
    )
