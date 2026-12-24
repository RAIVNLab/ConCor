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
(`concor.evaluation`). With several processes (`torchrun`), the samples are split between
them and the per-sample metrics are merged, so the result does not depend on the number of
processes up to the rounding of batched inference.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List, Optional, Sequence

import torch

from concor.data.datasets import build_dataset, is_video_dataset
from concor.data.paths import load_data_paths
from concor.data.pipeline import build_evaluation_loader
from concor.engine.distributed import DistributedContext, barrier
from concor.engine.settings import EvalSettings
from concor.evaluation import (
    ActionEvaluator,
    ImageEvaluator,
    VideoEvaluator,
    action_ground_truth,
    image_ground_truth,
    merge_benchmarks,
    video_ground_truth,
)
from concor.modeling_concor import ConCorModel
from concor.processing_concor import ActionThresholds, ConCorProcessor, ObjectThresholds, decode_sample, model_inputs

logger = logging.getLogger(__name__)

# Benchmarks that are also reported together: every metric is the mean over the samples of the union.
MERGED_BENCHMARKS: Dict[str, Sequence[str]] = {"groundedref_video": ("revos", "ref_ytvos")}


def _benchmark_dir(output_dir: str, task: str, dataset_name: str) -> str:
    return os.path.join(output_dir, task, dataset_name.replace("/", "_"))


class Evaluation:
    """Runs the benchmarks of an evaluation file for one checkpoint.

    Args:
        settings: the evaluation recipe (`concor.engine.settings.load_eval_settings`).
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

    # ── one benchmark ────────────────────────────────────────────────────────

    @torch.inference_mode()
    def evaluate_dataset(
        self,
        dataset_name: str,
        object_thresholds: Optional[ObjectThresholds],
        action_thresholds: Optional[ActionThresholds],
        batch_size: int,
    ) -> Dict[str, Dict[str, float]]:
        """Run the model over one validation set.

        Returns `{"objects": metrics}` and / or `{"actions": metrics}`, depending on which
        thresholds are given; empty on the processes other than the main one.
        """
        context, config = self.context, self.config
        dataset = build_dataset(dataset_name, "validation", self.paths)
        is_video = is_video_dataset(dataset_name)
        if action_thresholds is not None and not (is_video and config.has_action_tokens):
            raise ValueError(f"{dataset_name}: action correspondences need a video benchmark and a model with actions.")
        object_evaluator = None
        if object_thresholds is not None:
            object_evaluator = VideoEvaluator() if is_video else ImageEvaluator()
        action_evaluator = ActionEvaluator() if action_thresholds is not None else None

        loader = build_evaluation_loader(
            self.processor,
            dataset,
            batch_size=batch_size,
            num_workers=self.settings.data.num_workers,
            sampler=list(range(context.rank, len(dataset), context.world_size)),
        )
        started = time.monotonic()
        for step, batch in enumerate(loader):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = self.model(**model_inputs(batch, self.device))
            for index, (row, sample) in enumerate(zip(batch["row_index"], batch["sample"])):
                prediction = decode_sample(
                    config,
                    output,
                    batch,
                    index,
                    object_thresholds,
                    action_thresholds,
                    to_numpy=False,
                    objects=object_thresholds is not None,
                    actions=action_thresholds is not None,
                )
                if not is_video:
                    object_evaluator.update(
                        prediction["objects"], image_ground_truth(sample, batch["original_size"][index]), row
                    )
                    continue
                frame_indices = prediction["frame_indices"]
                if object_evaluator is not None:
                    object_evaluator.update(prediction["objects"], video_ground_truth(sample, frame_indices), row)
                if action_evaluator is not None:
                    action_evaluator.update(prediction["actions"], action_ground_truth(sample, frame_indices), row)
            if context.is_main and (step + 1) % 50 == 0:
                logger.info(
                    "%s: %d / %d batches (%.1f s per batch)",
                    dataset_name,
                    step + 1,
                    len(loader),
                    (time.monotonic() - started) / (step + 1),
                )

        results = {}
        for task, evaluator in (("objects", object_evaluator), ("actions", action_evaluator)):
            if evaluator is None:
                continue
            merged = self._merge_processes(evaluator, f"{task}_{dataset_name.replace('/', '_')}")
            if merged is not None:
                results[task] = merged.compute()
        return results

    def _merge_processes(self, evaluator, tag: str):
        """Collect the per-sample metrics of all processes on the main one (through files)."""
        context = self.context
        if not context.is_distributed:
            return evaluator
        directory = os.path.join(self.settings.output_dir, ".processes")
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, tag + "_rank{}.pt")
        torch.save(evaluator, path.format(context.rank))
        barrier(context)
        if not context.is_main:
            return None
        merged = type(evaluator)()
        for rank in range(context.world_size):
            merged.merge(torch.load(path.format(rank), weights_only=False))
            os.remove(path.format(rank))
        return merged

    # ── all benchmarks ───────────────────────────────────────────────────────

    def run(self, only: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Evaluate every benchmark of the settings (or those named in `only`).

        Returns `{"image" | "video" | "action": {dataset: metrics}}` on the main process and
        writes `metrics.json` per benchmark and `summary.md` into the output folder.
        """
        settings = self.settings
        selected = None if only is None else set(only)

        def wanted(names: Sequence[str]) -> List[str]:
            return [name for name in names if selected is None or name in selected]

        results: Dict[str, Dict[str, Dict[str, float]]] = {"image": {}, "video": {}, "action": {}}

        image_thresholds = _object_thresholds(settings.image)
        for name in wanted(settings.image.datasets):
            metrics = self.evaluate_dataset(name, image_thresholds, None, settings.image.batch_size)
            self._record(results, "image", name, metrics.get("objects"), settings.image)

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
            metrics = self.evaluate_dataset(
                name,
                video_thresholds if name in video_names else None,
                action_thresholds if name in action_names else None,
                settings.video.batch_size,
            )
            self._record(results, "video", name, metrics.get("objects"), settings.video)
            self._record(results, "action", name, metrics.get("actions"), settings.action)

        if self.context.is_main:
            for merged_name, parts in MERGED_BENCHMARKS.items():
                if all(part in results["video"] for part in parts):
                    merged = merge_benchmarks([results["video"][part] for part in parts])
                    self._record(results, "video", merged_name, merged, settings.video)
            self._write_summary(results)
        return results

    def _record(self, results, task: str, name: str, metrics: Optional[Dict[str, float]], thresholds) -> None:
        if metrics is None or not self.context.is_main:
            return
        results[task][name] = metrics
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
        lines = [f"# Evaluation of `{self.settings.model.checkpoint}`", ""]
        titles = {
            "image": "Object correspondences in images",
            "video": "Object correspondences in videos",
            "action": "Action correspondences in videos",
        }
        for task, title in titles.items():
            if not results[task]:
                continue
            names = [key for key in next(iter(results[task].values())) if not key.startswith("num_")]
            lines += [
                f"## {title}",
                "",
                "| Benchmark | Samples | " + " | ".join(names) + " |",
                "|---|---|" + "---|" * len(names),
            ]
            for dataset, metrics in results[task].items():
                values = " | ".join(f"{100 * metrics[name]:.1f}" for name in names)
                lines.append(f"| {dataset} | {int(metrics['num_samples'])} | {values} |")
            lines.append("")
        os.makedirs(self.settings.output_dir, exist_ok=True)
        path = os.path.join(self.settings.output_dir, "summary.md")
        with open(path, "w") as handle:
            handle.write("\n".join(lines))
        logger.info("Wrote %s", path)


def _object_thresholds(section) -> ObjectThresholds:
    return ObjectThresholds(
        score=section.score_threshold,
        mask=section.mask_threshold,
        text=section.text_threshold,
        nms_iou=section.nms_iou_threshold,
        mask_upsampling=section.mask_upsampling,
    )


__all__ = ["Evaluation", "MERGED_BENCHMARKS"]
