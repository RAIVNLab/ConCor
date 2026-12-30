from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vlm_grounding.data.gam.frame_grid import PROTOCOL_VERSION, frame_spans_from_norm_np


@dataclass
class RawPrediction:
    sample_id: str
    video_id: str
    query: str
    duration: float
    intervals: np.ndarray
    scores: np.ndarray
    targets: np.ndarray
    source_split: str
    quality_flags: list[str]
    # --- Frame-version/v1 discrete fields (defaults keep old constructors valid). ---
    # Per-slot integer closed frame spans decoded by the constrained argmax, the
    # per-sample valid feature length T that defines the frame grid, and the
    # query's annotation scope. ``targets`` stays normalized so GT frame labels
    # are recomputed on the same grid at scoring time.
    start_idx: np.ndarray | None = None      # [K] int
    end_idx: np.ndarray | None = None        # [K] int
    valid_length: int | None = None          # T
    annotation_scope: str = "complete_set"
    source: str = "unknown"


MODEL_INPUT_KEYS = (
    "input_ids",
    "attention_mask",
    "mm_token_type_ids",
    "moment_mask",
    "pixel_values_videos",
    "video_grid_thw",
    "precomputed_video_features",
    "precomputed_video_mask",
    # Attention-pooling arm: raw [T, S, 1024] bfloat16 tokens, carried RAGGED as a list of the
    # distinct objects of the microbatch (a padded [B, Tmax, Smax, 1024] tensor is never built).
    # This whitelist is closed -- a key that is not listed here is dropped silently, which is
    # exactly how a new visual input path becomes an invisible no-op.
    "spatial_video_tokens",
    "spatial_video_index",
    "spatial_video_lengths",
    "spatial_pad_steps",
    "spatial_pad_tokens",
)

# Keys whose value is a LIST of tensors rather than a single tensor.
RAGGED_MODEL_INPUT_KEYS = frozenset({"spatial_video_tokens"})


def move_model_inputs(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key in MODEL_INPUT_KEYS:
        if key not in batch:
            continue
        value = batch[key]
        if key in {"spatial_pad_steps", "spatial_pad_tokens"}:
            moved[key] = int(value)
            continue
        if key in RAGGED_MODEL_INPUT_KEYS:
            if not isinstance(value, (list, tuple)):
                raise TypeError(
                    f"batch[{key!r}] must be a list of ragged tensors, got {type(value)}"
                )
            moved[key] = [
                item.to(device=device, non_blocking=True) for item in value
            ]
        else:
            moved[key] = value.to(device=device, non_blocking=True)
    return moved


class PredictionCollector:
    """Accumulate GAM loss diagnostics and slot predictions one physical batch at a time."""

    _terms = (
        "loss", "start_loss", "end_loss", "membership_loss", "presence_loss",
        "boundary_loss", "relevance_loss", "presence_positive_loss", "presence_negative_loss",
    )

    def __init__(self, criterion: torch.nn.Module, device: torch.device):
        self.criterion = criterion
        self.device = device
        self.predictions: list[RawPrediction] = []
        self.totals = dict.fromkeys(self._terms, 0.0)
        self.matched_frame_iou = 0.0
        self.positive_slots = 0
        self.negative_slots = 0

    def update(self, batch, output):
        device_targets = [target.to(self.device) for target in batch["targets"]]
        loss_output = self.criterion(
            output.intervals,
            output.presence_logits,
            device_targets,
            annotation_scopes=batch["annotation_scope"],
            membership_logits=output.membership_logits,
            start_logits=output.start_logits,
            end_logits=output.end_logits,
            pred_start_idx=output.pred_start_idx,
            pred_end_idx=output.pred_end_idx,
            temporal_valid_lengths=output.temporal_valid_lengths,
            temporal_mask=output.temporal_mask,
        )
        batch_size = len(batch["targets"])
        for key in self._terms:
            self.totals[key] += float(getattr(loss_output, key).detach()) * batch_size
        self.matched_frame_iou += float(loss_output.mean_matched_frame_iou.detach()) * loss_output.positive_slots
        self.positive_slots += loss_output.positive_slots
        self.negative_slots += loss_output.negative_slots_supervised

        intervals = output.intervals.detach().cpu().numpy()
        scores = output.presence_logits.detach().float().sigmoid().cpu().numpy()
        start_idx = output.pred_start_idx.detach().cpu().numpy().astype(np.int64)
        end_idx = output.pred_end_idx.detach().cpu().numpy().astype(np.int64)
        valid_lengths = output.temporal_valid_lengths.detach().cpu().numpy().astype(np.int64)
        scopes = batch["annotation_scope"]
        sources = batch.get("source", ["unknown"] * batch_size)
        for index in range(batch_size):
            self.predictions.append(
                RawPrediction(
                    sample_id=batch["sample_id"][index],
                    video_id=batch["video_id"][index],
                    query=batch["query"][index],
                    duration=float(batch["durations"][index]),
                    intervals=intervals[index].astype(np.float64),
                    scores=scores[index].astype(np.float64),
                    targets=batch["targets"][index].numpy().astype(np.float64),
                    source_split=batch["source_split"][index],
                    quality_flags=batch["quality_flags"][index],
                    start_idx=start_idx[index],
                    end_idx=end_idx[index],
                    valid_length=int(valid_lengths[index]),
                    annotation_scope=scopes[index],
                    source=sources[index],
                )
            )

    def metrics(self) -> dict[str, float]:
        examples = len(self.predictions)
        return {
            "examples": examples,
            **{name: total / max(examples, 1) for name, total in self.totals.items()},
            "mean_matched_frame_iou": self.matched_frame_iou / max(self.positive_slots, 1),
            "positive_slots": self.positive_slots,
            "negative_slots_supervised": self.negative_slots,
        }


@torch.no_grad()
def collect_predictions(
    model,
    data_loader,
    criterion: torch.nn.Module,
    device: torch.device,
) -> tuple[list[RawPrediction], dict[str, float]]:
    """Cached-feature callers retain the original API and share the same collector."""
    model.eval()
    collector = PredictionCollector(criterion, device)
    for batch in data_loader:
        collector.update(batch, model(**move_model_inputs(batch, device)))
    return collector.predictions, collector.metrics()


def save_raw_predictions(path: str | Path, predictions: list[RawPrediction]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            order = np.argsort(-prediction.scores, kind="stable")
            intervals = prediction.intervals[order]
            scores = prediction.scores[order]
            record = {
                "sample_id": prediction.sample_id,
                "video_id": prediction.video_id,
                "query": prediction.query,
                "duration": prediction.duration,
                "source_split": prediction.source_split,
                "quality_flags": prediction.quality_flags,
                "predictions": [
                    {
                        "score": float(score),
                        "interval_normalized": interval.tolist(),
                        "interval_sec": (interval * prediction.duration).tolist(),
                    }
                    for interval, score in zip(intervals, scores)
                ],
                "targets_normalized": prediction.targets.tolist(),
                "targets_sec": (prediction.targets * prediction.duration).tolist(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_frame_predictions(path: str | Path, predictions: list[RawPrediction]) -> None:
    """Write the authoritative discrete-frame prediction file for offline scoring.

    Each line stores everything a frame scorer needs to recompute every metric
    without the model: the frame protocol/version, the per-sample valid length
    T, the integer closed frame span + presence score of ALL slots (score
    descending), the query's annotation scope, and both the GT normalized
    intervals AND their derived closed frame spans on the same T grid (so the
    stored GT discrete labels are self-checkable).
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            T = int(prediction.valid_length)
            order = np.argsort(-prediction.scores, kind="stable")
            starts = prediction.start_idx[order]
            ends = prediction.end_idx[order]
            scores = prediction.scores[order]
            slots = [
                {
                    "start_idx": int(s),
                    "end_idx": int(e),
                    "num_frames": int(e - s + 1),
                    "score": float(sc),
                }
                for s, e, sc in zip(starts, ends, scores)
            ]
            gt_spans = (
                frame_spans_from_norm_np(prediction.targets, T)
                if len(prediction.targets) else np.zeros((0, 2), dtype=np.int64)
            )
            record = {
                "sample_id": prediction.sample_id,
                "video_id": prediction.video_id,
                "query": prediction.query,
                "duration": prediction.duration,
                "protocol_version": PROTOCOL_VERSION,
                "valid_length": T,
                "seconds_per_frame": (prediction.duration / T) if T > 0 else None,
                "annotation_scope": prediction.annotation_scope,
                "source": prediction.source,
                "source_split": prediction.source_split,
                "quality_flags": prediction.quality_flags,
                "num_gt": int(len(prediction.targets)),
                "slots": slots,
                "gt_frame_spans": gt_spans.tolist(),
                "targets_normalized": prediction.targets.tolist(),
                "targets_sec": (prediction.targets * prediction.duration).tolist(),
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
