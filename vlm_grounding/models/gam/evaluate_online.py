"""GAM benchmarks for the ConCor evaluation loop.

Sort by temporal length, distribute queries across four logical shards and
split each batch between two ranks. This keeps video padding and RoPE positions
consistent on 1, 2, 4 or 8 GPUs.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoProcessor, AutoTokenizer

from vlm_grounding.data.gam.online_video import (
    OnlineVideoCollator,
    OnlineVideoDataset,
    OnlineVisionEncoder,
    slice_online_batch,
)
from vlm_grounding.data.gam.prefetch import BoundedBytePrefetcher
from vlm_grounding.data.gam.queries import EpochBatchSampler, rank_half
from vlm_grounding.engine.distributed import init_distributed, shutdown_distributed
from vlm_grounding.evaluation.gam.frame_eval import DEFAULT_TIOU, score_frame_file
from vlm_grounding.evaluation.gam.predictions import (
    PredictionCollector,
    move_model_inputs,
    save_frame_predictions,
    save_raw_predictions,
)
from vlm_grounding.evaluation.runner import Evaluation, EvaluationTask, rank_units
from vlm_grounding.models.gam.multigpu_common import seed_everything, write_json
from vlm_grounding.models.gam.vtg import flash_backend
from vlm_grounding.models.gam.vtg.config import load_config
from vlm_grounding.models.gam.vtg.loss import HungarianIntervalCriterion
from vlm_grounding.models.gam.vtg.model import Qwen35MomentGrounder

REFERENCE_SHARDS = 4  # logical shards of the historical four-rank evaluator


def merge_loss_metrics(items):
    """Combine the per-unit loss dictionaries of the prediction collectors into one."""
    items = [m for m in items if m and m.get("examples")]
    if not items:
        return None
    total = sum(m["examples"] for m in items)
    slots = sum(m["positive_slots"] for m in items)
    merged = {}
    for key in items[0]:
        if key in ("examples", "positive_slots", "negative_slots_supervised"):
            merged[key] = sum(m[key] for m in items)
        elif key == "mean_matched_frame_iou":
            merged[key] = sum(m[key] * m["positive_slots"] for m in items) / max(slots, 1)
        else:
            merged[key] = sum(m[key] * m["examples"] for m in items) / total
    return merged


class Adaptive:
    """Physical microbatches of one rank-half, with online visual features attached."""

    def __init__(self, base, k, max_batch, token_budget, encoder):
        self.base = base
        self.k = k
        self.max_batch = max_batch
        self.token_budget = token_budget
        self.encoder = encoder
        self.peak_sequence = 0
        self.wait_seconds = 0.0  # wall time this rank's GPU loop waited for the next decoded batch

    def _timed(self):
        source = iter(self.base)
        while True:
            started = time.monotonic()
            try:
                batch = next(source)
            except StopIteration:
                return
            self.wait_seconds += time.monotonic() - started
            yield batch

    def __iter__(self):
        for batch in self._timed():
            real_n = batch.pop("_rank_examples")
            batch.pop("_logical_samples")
            batch.pop("_logical_positives")
            if not real_n:
                continue
            seq = (int(batch["spatial_pad_tokens"]) if self.k is None
                   else int(batch["spatial_pad_steps"]) * self.k) + batch["input_ids"].shape[1]
            self.peak_sequence = max(self.peak_sequence, seq)
            capacity = max(1, min(self.max_batch, self.token_budget // seq))
            micro = 2 ** int(math.log2(capacity))
            total = len(batch["targets"])
            slots = batch["spatial_video_index"].tolist()
            features = {}
            for start in range(0, total, micro):
                end = min(start + micro, total)
                chunk = self.encoder.attach(slice_online_batch(batch, start, end), features)
                later = {batch["spatial_object_ids"][slot] for slot in slots[end:]}
                for oid in [oid for oid in features if oid not in later]:
                    del features[oid]
                yield chunk
                del chunk

class GAMBenchmark:
    """Preserve the historical four logical shards, half-batch padding and sample order."""

    units = 2 * REFERENCE_SHARDS
    files = (("frame", "frame_predictions.jsonl"), ("seconds", "raw_seconds_predictions.jsonl"))

    def __init__(self, name, spec, args, config, context, tok, video_processor, encoder, criterion, step, attention):
        self.started = time.monotonic()
        self.name, self.args, self.context = name, args, context
        self.config, self.tok, self.encoder, self.criterion = config, tok, encoder, criterion
        self.step, self.attention = step, attention
        self.dest = Path(args.output) / name
        self.parts = self.dest / "parts"
        self.parts.mkdir(parents=True, exist_ok=True)
        data = copy.copy(config.data)
        data.val_annotations = spec["annotations"]
        data.spatial_cache_mapping_val = spec["mapping"]
        data.val_limit = None
        self.full = OnlineVideoDataset(
            data.val_annotations, data, config.model.pretrained_path, len(tok), config.model.num_slots,
            False, online_objects=spec["online_objects"], max_visual_tokens=None,
        )
        if args.smoke_limit:
            self.full.records = self.full.records[:args.smoke_limit]
            self.full._rows = self.full._rows[:args.smoke_limit]
        self.ids = [str(r["sample_id"]) for r in self.full.records]
        if len(set(self.ids)) != len(self.ids):
            raise RuntimeError(f"{name}: duplicate sample ID in evaluation data")
        side = json.loads(Path(spec["mapping"] + ".json").read_text())
        if not args.smoke_limit and len(self.ids) != side["num_records"]:
            raise RuntimeError(f"{name}: annotation/mapping count mismatch")
        self.order = np.argsort(self.full.temporal_lengths(), kind="stable").tolist()
        self.collator = OnlineVideoCollator(
            tok.pad_token_id, config.model.num_slots, self.full.plans, video_processor,
            decode_threads=args.decode_threads, chunk_frames=args.vision_chunk_frames,
        )
        self.vision_before = dict(encoder.stats)
        self.predictions, self.losses = [], []
        self.expected = self.peak_sequence = 0
        self.wait_seconds = 0.0
        self.shards = []
        self.records = {prefix: {} for prefix, _ in self.files}
        self.last_progress = 0.0
        self.collector = None

    def batches(self, unit):
        shard, part = divmod(unit, 2)
        indices = self.order[shard::REFERENCE_SHARDS]
        if not indices:
            return
        dataset = copy.copy(self.full)
        dataset.records = [self.full.records[i] for i in indices]
        dataset._rows = self.full._rows[indices]
        dataset._tokenizer = self.tok
        a, c = self.args, self.config
        sampler = EpochBatchSampler(
            len(dataset), a.microbatch, shuffle=False, drop_last=False, seed=c.training.seed + 2,
            lengths=dataset.temporal_lengths(), group_by_length=True,
        )
        def collate(examples):
            return self.collator.collate_rank(examples, rank_half(examples, part))

        if a.prefetch_gib:
            loader = BoundedBytePrefetcher(
                batch_source=sampler,
                build_batch=lambda indices: dataset.build_batch(indices, collate),
                cost_of=dataset.batch_cost_bytes,
                max_inflight_bytes=int(a.prefetch_gib * 2**30),
                max_inflight_batches=a.prefetch_batches,
                build_threads=a.prefetch_batches,
                expected_batches=len(sampler),
                name="spatial-prefetch",
            )
        else:
            loader = (dataset.build_batch(indices, collate) for indices in sampler)
        for indices in sampler:
            self.expected += len(rank_half(indices, part))
        k = None if c.model.spatial_pooler_position == "post_backbone" else c.model.spatial_pooler_num_queries
        adaptive = Adaptive(loader, k, a.microbatch, a.token_budget, self.encoder)
        self.collector = PredictionCollector(self.criterion, self.context.device)
        yield from adaptive
        self.predictions.extend(self.collector.predictions)
        self.losses.append(self.collector.metrics())
        self.collector = None
        self.peak_sequence = max(self.peak_sequence, adaptive.peak_sequence)
        self.wait_seconds += adaptive.wait_seconds

    def update(self, batch, output):
        self.collector.update(batch, output)
        now = time.monotonic()
        if now - self.last_progress >= 30:
            self._progress(len(self.predictions) + len(self.collector.predictions))
            self.last_progress = now

    def _progress(self, count):
        write_json(self.parts / f"progress_rank{self.context.rank}.json", {
            "dataset": self.name, "rank": self.context.rank, "completed_queries": count,
            "dataset_queries": len(self.ids), "updated_at": time.time(),
        })

    def save_rank(self):
        rank = self.context.rank
        if len(self.predictions) != self.expected:
            raise RuntimeError(f"{self.name}: shard coverage mismatch on rank {rank}")
        save_frame_predictions(self.parts / f"frame_rank{rank}.jsonl", self.predictions)
        save_raw_predictions(self.parts / f"seconds_rank{rank}.jsonl", self.predictions)
        stats = self.encoder.stats
        write_json(self.parts / f"rank{rank}.json", {
            "rank": rank, "units": [divmod(unit, 2) for unit in rank_units(self.context, self.units)],
            "n_queries": len(self.predictions), "loss": merge_loss_metrics(self.losses),
            "decode": self.collator.reader_stats(), "vision": dict(stats), "peak_sequence": self.peak_sequence,
            "loader_wait_seconds": self.wait_seconds,
            "vision_this_dataset": {k: stats[k] - self.vision_before[k] for k in stats},
            "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(self.context.device) / 2**30,
            "elapsed_seconds": time.monotonic() - self.started,
        })
        self._progress(len(self.predictions))
        del self.predictions, self.collator, self.full
        gc.collect()
        torch.cuda.empty_cache()

    def merge_rank(self, rank):
        summary = json.loads((self.parts / f"rank{rank}.json").read_text())
        if summary["rank"] != rank:
            raise RuntimeError(f"{self.name}: rank mismatch in shard {rank}")
        self.shards.append(summary)
        for prefix, _ in self.files:
            records = self.records[prefix]
            before = len(records)
            with (self.parts / f"{prefix}_rank{rank}.jsonl").open() as f:
                for line in f:
                    sid = str(json.loads(line)["sample_id"])
                    if sid in records:
                        raise RuntimeError(f"{self.name}: duplicate prediction {sid}")
                    records[sid] = line
            if len(records) - before != summary["n_queries"]:
                raise RuntimeError(f"{self.name}: {prefix} shard size mismatch on rank {rank}")

    def compute(self):
        expected = set(self.ids)
        if any(set(rows) != expected for rows in self.records.values()):
            raise RuntimeError(f"{self.name}: merged coverage mismatch")
        for prefix, filename in self.files:
            with (self.dest / filename).open("w") as f:
                f.writelines(self.records[prefix][sid] for sid in self.ids)
        frame_metrics = score_frame_file(
            self.dest / "frame_predictions.jsonl", self.dest / "frame_metrics.json", dataset=self.name,
            tiou_thresholds=DEFAULT_TIOU, presence_threshold=.2, nms_threshold=.5, max_candidates=10,
        )
        a = self.args
        write_json(self.dest / "eval_summary.json", {
            "dataset": self.name, "n_queries": len(self.ids), "checkpoint": a.checkpoint, "step": self.step,
            "K": self.config.model.spatial_pooler_num_queries, "world_size": self.context.world_size,
            "reference_logical_shards": REFERENCE_SHARDS, "preserve_four_rank_padding": True,
            "smoke": bool(a.smoke_limit), "presence_threshold": .2, "nms_threshold": .5, "max_candidates": 10,
            "visual_features": "online frozen vision tower (no cache)", "attention": self.attention,
            "token_budget": a.token_budget, "elapsed_seconds": time.monotonic() - self.started,
            "shards": self.shards, "engine": "vlm_grounding.evaluation.runner.Evaluation",
        })
        for rank in range(self.context.world_size):
            for prefix, _ in self.files:
                (self.parts / f"{prefix}_rank{rank}.jsonl").unlink()
        write_json(self.dest.parent / "status.json", {
            "completed_dataset": self.name, "datasets": a.datasets, "updated_at": time.time(),
        })
        logging.info("%s: evaluated and scored all %d queries", self.name, len(self.ids))
        return {"gam": frame_metrics}


def main(argv=None, *, context=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--data-manifest", required=True,
                   help="JSON: dataset -> {annotations, mapping, online_objects}")
    p.add_argument("--cuda-memory-fraction", type=float, default=.95)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--token-budget", type=int, default=640000)
    p.add_argument("--smoke-limit", type=int)
    p.add_argument("--vision-chunk-frames", type=int, default=64)
    p.add_argument("--decode-threads", type=int, default=8)
    p.add_argument("--prefetch-gib", type=float, default=8.0)
    p.add_argument("--prefetch-batches", type=int, default=2)
    p.add_argument("--attention", default="sdpa", choices=["sdpa", "auto", "fa3", "fa2"])
    a = p.parse_args(argv)
    if not a.checkpoint and not a.smoke_limit:
        raise ValueError("A completed epoch checkpoint is required for real evaluation")
    if not 0 < a.cuda_memory_fraction <= 1:
        raise ValueError("Invalid CUDA memory fraction")
    if len(set(a.datasets)) != len(a.datasets):
        raise ValueError("Each evaluation dataset must be requested only once")
    torch.set_num_threads(1)
    # CPU barriers avoid spinning CUDA kernels while rank 0 scores merged output.
    own_group = context is None
    if own_group:
        context = init_distributed(timeout_minutes=40, backend="gloo")
    try:
        if context.world_size not in (1, 2, 4, 8):
            raise ValueError("world size must be 1, 2, 4 or 8")
        torch.cuda.set_device(context.local_rank)
        torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction)
        logging.basicConfig(level=logging.INFO if context.is_main else logging.WARNING,
                            format=f"%(asctime)s rank={context.rank} %(message)s")
        task = build_task(a, context)
        Evaluation(context=context, task=task).run(only=a.datasets)
    finally:
        if own_group:
            shutdown_distributed(context)


def build_task(a, context):
    """Prepare GAM-specific checkpoint, preprocessing, decoding and reporting."""
    c = load_config(a.config)
    seed_everything(c.training.seed)
    device = context.device
    model = Qwen35MomentGrounder(c.model).to(device).eval()
    step = 0
    if a.checkpoint:
        ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        stored = dict(ck["config"]["model"])
        requested = dict(c.to_dict()["model"])
        stored.pop("pretrained_path")
        requested.pop("pretrained_path")
        if stored != requested:
            raise ValueError("Checkpoint model config does not match evaluation config")
        model.load_state_dict(ck["model"])
        step = ck["step"]
        del ck
        gc.collect()
    attention_report = flash_backend.install(a.attention, device, model, logging.getLogger())
    criterion = HungarianIntervalCriterion(c.loss).to(device)
    tok = AutoTokenizer.from_pretrained(c.model.pretrained_path, local_files_only=True)
    video_processor = AutoProcessor.from_pretrained(c.model.pretrained_path, local_files_only=True).video_processor
    encoder = OnlineVisionEncoder(model.backbone.model.visual, video_processor, device, a.vision_chunk_frames)
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(a.data_manifest).read_text())

    def datasets(only):
        for name in a.datasets:
            if only is None or name in only:
                yield GAMBenchmark(name, manifest[name], a, c, context, tok, video_processor, encoder,
                                   criterion, step, attention_report)

    def finish(results):
        write_json(root / "complete.json", {
            "datasets": list(results["gam"]), "smoke": bool(a.smoke_limit), "checkpoint": a.checkpoint,
        })

    # The GAM model controls its own precision. Retain the old no_grad context.
    return EvaluationTask(model, move_model_inputs, datasets, finish, groups=("gam",), inference_mode=False)


if __name__ == "__main__":
    main()
