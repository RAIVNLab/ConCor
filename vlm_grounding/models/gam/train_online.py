"""GAM training task for the ConCor Trainer.

Each update spans four logical batches of 16 queries. A rank takes one or more
of the eight half-batches and preserves the original loss denominators and RoPE
positions. Videos are decoded online and encoded by the frozen vision tower.
The physical token budget can change spatial resolution and microbatch size.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import signal
import time
from dataclasses import dataclass
from datetime import timedelta
from functools import partial
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoProcessor, AutoTokenizer

from vlm_grounding.data.gam.online_video import (
    OnlineVideoCollator,
    OnlineVideoDataset,
    OnlineVisionEncoder,
    manifest_digest,
    select_online_batch,
)
from vlm_grounding.data.gam.prefetch import BoundedBytePrefetcher
from vlm_grounding.data.gam.queries import EpochBatchSampler, rank_half
from vlm_grounding.engine.distributed import shutdown_distributed
from vlm_grounding.engine.trainer import Step, StepEnd, Trainer, TrainingTask
from vlm_grounding.engine.update import UpdateResult
from vlm_grounding.models.gam.multigpu_common import (
    TrainingObjective,
    _tensors_to_cpu,
    atomic_torch_save,
    local_rng,
    make_optimizer,
    make_scheduler,
    restore_rng,
    seed_everything,
    wait_for_last_microbatch,
    write_json,
)
from vlm_grounding.models.gam.pooler_diagnostics import (
    initialization_fingerprint,
    initialize_queries,
    record_gradients,
    record_initial_state,
)
from vlm_grounding.models.gam.resume_contract import state_digest, training_contract
from vlm_grounding.models.gam.run_ownership import Ownership
from vlm_grounding.models.gam.vtg import flash_backend
from vlm_grounding.models.gam.vtg.config import load_config
from vlm_grounding.models.gam.vtg.loss import HungarianIntervalCriterion
from vlm_grounding.models.gam.vtg.membudget import CgroupMemory, host_memory_usage
from vlm_grounding.models.gam.vtg.model import Qwen35MomentGrounder
from vlm_grounding.models.gam.vtg.optimizer_offload import move_states, step_with_offload
from vlm_grounding.models.gam.vtg.sequence_packing import padded_capacity, plan_rows, row_cost

UNITS = 8            # four logical batches x two halves: the original eight-rank layout
REFERENCE_WORLD = 4  # logical batches per update


def rank_units(rank: int, world: int) -> list[tuple[int, int]]:
    """(logical batch, half) units owned by ``rank``; world 8 -> [(rank // 2, rank % 2)]."""
    per_rank = UNITS // world
    return [divmod(unit, 2) for unit in range(rank * per_rank, (rank + 1) * per_rank)]


class RankTasks:
    """One task per update: this rank's units with their full logical batches."""

    def __init__(self, global_batches, units, logical_size):
        self.global_batches = global_batches
        self.units = units
        self.logical_size = logical_size

    def __iter__(self):
        size = self.logical_size
        for indices in self.global_batches:
            yield ([(pair, part, indices[pair * size:(pair + 1) * size]) for pair, part in self.units],
                   indices[0])

    def __len__(self):
        return len(self.global_batches)


class TaskBuilder:
    """Tokenise, decode and collate one update's units for this rank (prefetch thread)."""

    def __init__(self, dataset, collator, failure_log: Path, rank: int, max_failures: int):
        self.dataset = dataset
        self.collator = collator
        self.failure_log = failure_log
        self.rank = rank
        self.max_failures = max_failures
        self.failures = 0
        self.dropped_examples = 0

    def cost(self, task) -> int:
        units, dummy = task
        indices = [index for _, part, logical in units for index in rank_half(logical, part)]
        return self.dataset.batch_cost_bytes(indices or [dummy])

    def _report(self, oid, error, examples):
        self.failures += 1
        self.dropped_examples += len(examples)
        row = {"time": time.time(), "rank": self.rank, "object_id": oid,
               "path": self.collator.plans[oid].path, "error": repr(error),
               "dropped_sample_ids": [str(e["sample_id"]) for e in examples]}
        with self.failure_log.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        logging.warning("rank %d: cannot decode %s (%r); %d queries left out of this update",
                        self.rank, row["path"], error, len(examples))
        if self.failures > self.max_failures:
            raise RuntimeError(
                f"{self.failures} videos failed to decode on rank {self.rank}; this is a "
                f"storage/manifest problem, not isolated bad files. See {self.failure_log}")

    def build(self, task):
        units, dummy = task
        logical_examples, planned = {}, []
        for pair, part, logical in units:
            if not logical:
                continue
            if pair not in logical_examples:
                logical_examples[pair] = [self.dataset[index] for index in logical]
            examples = logical_examples[pair]
            selected = rank_half(examples, part)
            if selected:
                planned.append((examples, selected))
        object_ids = list(dict.fromkeys(
            e["cache_locator"]["object_id"] for _, selected in planned for e in selected))
        frames = self.collator.decode_many(object_ids)
        failed = {oid for oid, value in frames.items() if isinstance(value, BaseException)}
        for oid in failed:
            self._report(oid, frames[oid], [e for _, selected in planned for e in selected
                                             if e["cache_locator"]["object_id"] == oid])
        built = []
        for examples, selected in planned:
            usable = [e for e in selected if e["cache_locator"]["object_id"] not in failed]
            if usable:
                built.append(self.collator.collate_rank(examples, usable, frames))
        if not built:
            # Inactive rank for this update: one zero-weight example keeps it in the
            # synchronised backward, exactly like the original dummy.
            example = self.dataset[dummy]
            oid = example["cache_locator"]["object_id"]
            value = self.collator.decode_many([oid])[oid]
            if isinstance(value, BaseException):
                raise RuntimeError(f"cannot decode the zero-weight dummy {oid}") from value
            built.append(self.collator.collate_rank([example], [], {oid: value}))
        return built


@dataclass
class Chunk:
    unit: dict
    indices: list[int]
    logical_n: int
    positives: int
    scale: float
    objects: set
    capacity: int
    width: int
    tokens: int


def physical_chunks(unit, *, world, active, budget, limit, max_sequence,
                    pre_pool_queries=None, packing_kernel=None, row_tokens=None):
    """Split one rank's half-batch. Loss denominators and RoPE width belong to all 16."""
    logical_n = unit.pop("_logical_samples")
    positives = unit.pop("_logical_positives")
    scale = world / active if unit.pop("_rank_examples") else 0.
    visual_width = (unit["spatial_pad_tokens"] if pre_pool_queries is None
                    else unit["spatial_pad_steps"] * pre_pool_queries)
    width = int(visual_width) + unit["input_ids"].shape[1]
    if width > max_sequence:
        raise RuntimeError(f"Sequence {width} exceeds declared limit {max_sequence}")
    slots = unit["spatial_video_index"].tolist()
    n = len(slots)
    if packing_kernel is None:
        capacity = padded_capacity(width, budget, limit)
        costs = [width] * n
        rows = [list(range(i, min(n, i + capacity))) for i in range(0, n, capacity)]
    else:
        if pre_pool_queries is not None:
            raise ValueError("Packed batches require post_backbone pooling")
        sizes = (unit["spatial_video_steps"] * unit["spatial_video_lengths"]).tolist()
        texts = unit["attention_mask"].sum(1).tolist()
        costs = [row_cost(sizes[slot], text, width, packing_kernel) for slot, text in zip(slots, texts)]
        rows = plan_rows(costs, budget, limit, row_tokens)
        capacity = max(map(len, rows))
    for indices in rows:
        objects = {unit["spatial_object_ids"][slots[i]] for i in indices}
        yield Chunk(unit, indices, logical_n, positives, scale, objects, capacity, width,
                    sum(costs[i] for i in indices))


def main(argv=None, *, context=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--online-objects", required=True, help="path to the prepared train.objects.jsonl")
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--offload-optimizer", action="store_true")
    p.add_argument("--cuda-memory-fraction", type=float, default=.95)
    p.add_argument("--host-guard-gib", type=float, default=512)
    p.add_argument("--token-budget", type=int, required=True, help="maximum LM positions per physical microbatch")
    p.add_argument("--max-sequence", type=int, help="default: --token-budget")
    p.add_argument("--no-token-cap", action="store_true",
                   help="do not lower the resolution of videos longer than the budget (they will OOM on 80 GiB)")
    p.add_argument("--max-steps", type=int)
    p.add_argument("--resume")
    p.add_argument("--auto-resume", action="store_true", help="resume from <output>/checkpoint_last.pt if present")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--stress-activation", action="store_true")
    p.add_argument("--schedule-epochs", type=int)
    p.add_argument("--output")
    p.add_argument("--group-by-object", action="store_true")
    p.add_argument("--vision-chunk-frames", type=int, default=64)
    p.add_argument("--decode-threads", type=int, default=8)
    p.add_argument("--prefetch-gib", type=float, default=16.0)
    p.add_argument("--prefetch-batches", type=int, default=3)
    p.add_argument("--max-decode-failures", type=int, default=200)
    p.add_argument("--log-every", type=int)
    p.add_argument("--owner-id", help="GAM run identifier for heartbeat and hand-over")
    p.add_argument("--attention", default="auto", choices=["sdpa", "auto", "fa3", "fa2"],
                   help="kernel of the LM full-attention layers: sdpa = original; auto = FA3 on H100, FA2 on A100")
    a = p.parse_args(argv)

    rank = context.rank if context else int(os.environ.get("RANK", "0"))
    world = context.world_size if context else int(os.environ.get("WORLD_SIZE", "1"))
    local = context.local_rank if context else int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2, 4, 8):
        raise ValueError("world size must be 1, 2, 4 or 8 (eight units are dealt to the ranks)")
    if a.offload_optimizer and world != 1:
        raise ValueError("Optimizer offload is supported on a single GPU")
    units = rank_units(rank, world)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if not 0 < a.cuda_memory_fraction <= 1 or a.host_guard_gib <= 0:
        raise ValueError("Invalid resource limit")
    torch.cuda.set_per_process_memory_fraction(a.cuda_memory_fraction, device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    # The GAM objective uses collectives even on a single rank. ConCor creates
    # the default group only for multi-rank torchrun invocations.
    own_group = context is None or not context.is_distributed
    if own_group:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30), device_id=device)
    # A partial update can leave some ranks with many long microbatches and others with one
    # dummy. Keep that compute wait off the NCCL stream.
    tail_control_group = dist.new_group(backend="gloo", timeout=timedelta(hours=2))
    c = load_config(a.config)
    if a.token_budget < 1 or a.microbatch < 1:
        raise ValueError("Physical microbatch and token budget must be positive")
    if c.training.max_batch_tokens is not None:
        a.token_budget = min(a.token_budget, c.training.max_batch_tokens)
    a.max_sequence = a.max_sequence or a.token_budget
    epochs = int(c.training.epochs)
    if epochs < 1 or epochs != c.training.epochs:
        raise ValueError("Whole epochs only")
    if c.training.gradient_accumulation_steps != 1 or c.data.num_workers != 0:
        raise ValueError("Use logical batch_size with automatic physical splitting, and num_workers=0")
    if c.training.initialize_from is not None:
        raise ValueError("Use --resume; weights-only initialization is not enabled")
    if not c.model.freeze_vision:
        raise ValueError("The online path encodes with a frozen vision tower (model.freeze_vision)")
    logical = int(c.training.batch_size)
    global_batch = logical * REFERENCE_WORLD
    if logical != 16:
        raise ValueError("Preserve four logical batches of 16")
    if c.loss.assignment_strategy != "fixed_anchor_one_to_many" or not c.loss.anchor_force_match:
        raise ValueError("Loss reweighting requires the forced fixed-anchor matching recipe")
    seed_everything(c.training.seed)
    out = Path(a.output or c.training.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO if rank == 0 else logging.WARNING,
                        format=f"%(asctime)s rank={rank} %(message)s",
                        handlers=[logging.FileHandler(out / f"rank{rank}.log"), logging.StreamHandler()])
    if a.auto_resume and not a.resume and (out / "checkpoint_last.pt").exists():
        a.resume = str((out / "checkpoint_last.pt").resolve())
        logging.info("auto-resume from %s", a.resume)

    post = c.model.spatial_pooler_position == "post_backbone"
    text_tokens = c.data.max_query_tokens + c.model.num_slots
    max_visual_tokens = None
    if not a.no_token_cap:
        if not post:
            raise ValueError("The token cap is defined for post_backbone pooling")
        max_visual_tokens = a.token_budget - text_tokens
    tok = AutoTokenizer.from_pretrained(c.model.pretrained_path, local_files_only=True)
    video_processor = AutoProcessor.from_pretrained(c.model.pretrained_path, local_files_only=True).video_processor
    dataset = OnlineVideoDataset(c.data.train_annotations, c.data, c.model.pretrained_path, len(tok),
                                 c.model.num_slots, True, online_objects=a.online_objects,
                                 max_visual_tokens=max_visual_tokens)
    dataset._tokenizer = tok
    lengths = dataset.temporal_lengths()
    visual_costs = ([int(dataset._map_T[row]) * int(dataset._map_S[row]) for row in dataset._rows] if post
                    else [t * c.model.spatial_pooler_num_queries for t in lengths])
    sampling_lengths = lengths
    if a.group_by_object:
        keys = [(lengths[i], bytes(dataset._map_object_id[int(row)])) for i, row in enumerate(dataset._rows)]
        codes = {key: i for i, key in enumerate(sorted(set(keys)))}
        sampling_lengths = [codes[key] for key in keys]
        del keys, codes
    sampler = EpochBatchSampler(len(dataset), global_batch, True, False, c.training.seed,
                                lengths=sampling_lengths, group_by_length=True)
    batches, epoch_ends = [], []
    for epoch_index in range(epochs):
        sampler.set_epoch(epoch_index)
        epoch_batches = list(sampler)
        if c.training.incomplete_batch_last:
            epoch_batches.sort(key=lambda batch: len(batch) < global_batch)
        assert sorted(i for batch in epoch_batches for _, i in batch) == list(range(len(dataset)))
        batches.extend(epoch_batches)
        epoch_ends.append(len(batches))
    if a.stress:
        batches = sorted(batches, key=lambda b: max(visual_costs[i] for _, i in b), reverse=True)
    if a.stress_activation:
        def activation_cost(batch):
            seq = max(visual_costs[i] for _, i in batch) + text_tokens
            capacity = max(1, min(logical, a.microbatch, a.token_budget // seq))
            return (2 ** int(math.log2(capacity))) * seq
        batches = sorted(batches, key=activation_cost, reverse=True)
    planned = len(batches)
    stop = min(planned, a.max_steps or planned)

    model = Qwen35MomentGrounder(c.model)
    if c.training.spatial_query_init_seed is not None:
        bank_hash = initialize_queries(model, c.training.spatial_query_init_seed)
        if rank == 0:
            write_json(out / "initialization.json", initialization_fingerprint(model, bank_hash))
    if rank == 0:
        record_initial_state(model, out)
    model = model.to(device).train()
    if c.training.freeze_backbone:
        # Keep checkpointing active so moment token gradients can traverse the LM.
        model.backbone.requires_grad_(False)
    attention = flash_backend.training_attention(a.attention, range(world))
    attention_report = flash_backend.install(attention, device, model, logging.getLogger())
    if c.training.packing:
        from vlm_grounding.models.gam.vtg.sequence_packing import enable_packing
        checks = enable_packing(model, attention)
        attention_report = dict(attention_report, packed_self_check_relative_l2=checks)
        logging.info("GAM packing enabled: convolution width %d, row target %d",
                     model.packing_kernel, c.training.packing_row_tokens or a.token_budget)
    encoder = OnlineVisionEncoder(model.backbone.model.visual, video_processor, device, a.vision_chunk_frames)

    schedule_epochs = a.schedule_epochs or epochs
    if schedule_epochs < epochs:
        raise ValueError("LR horizon must cover requested epochs")
    schedule_steps = (planned // epochs) * schedule_epochs
    order_sha = hashlib.sha256(
        "\n".join(str(dataset.records[i]["sample_id"]) for b in batches for _, i in b).encode()
    ).hexdigest()
    # The update plan does not depend on the number of ranks, so neither does the contract:
    # a run may resume on a different GPU count (e.g. after a preemption on another cluster).
    contract = training_contract(c.to_dict(), c.data.train_annotations, order_sha, "any", schedule_steps)
    execution = {"token_budget": a.token_budget, "max_visual_tokens": max_visual_tokens,
                 "online_objects_sha256": manifest_digest(a.online_objects) if rank == 0 else None}
    if rank == 0:
        write_json(out / "training_contract.json", contract)
        write_json(out / "resolved_config.json", c.to_dict())
        write_json(
            out / "execution.json",
            vars(a)
            | execution
            | {
                "trainer": "vlm_grounding.engine.trainer.Trainer",
                "task": "gam",
                "world_size": world,
                "units_of_rank0": units,
                "global_batch_size": global_batch,
                "reference_world_size": REFERENCE_WORLD,
                "preserve_logical_padding": True,
                "seed": c.training.seed,
                "visual_features": "online frozen vision tower (no cache)",
                "online": dataset.online_summary,
                "attention": attention_report,
                "packing": c.training.packing,
                "packing_row_tokens": c.training.packing_row_tokens,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "broadcast_mask": os.environ.get("VTG_BROADCAST_MASK", "0"),
                "efficient_sdpa": os.environ.get("VTG_EFFICIENT_SDPA", "0"),
                "gpu": torch.cuda.get_device_name(device),
                "gpu_total_gib": torch.cuda.get_device_properties(device).total_memory / 2**30,
            },
        )
        logging.info("online data: %s", dataset.online_summary)
    opt = make_optimizer(model, c)
    scheduler = make_scheduler(opt, schedule_steps, c.training)
    first = 0
    elapsed_before = 0.
    previous_peaks = [0.] * world
    skipped_updates = 0
    if a.resume:
        ck = torch.load(a.resume, map_location="cpu", weights_only=False, mmap=True)
        if Path(a.resume).resolve().parent != out.resolve():
            raise ValueError("Recovery checkpoint must belong to this exact output run")
        if ck.get("training_contract", {}).get("sha256") != contract["sha256"]:
            raise ValueError("Recovery data/model/loss/optimizer/order/schedule contract differs")
        if not 0 < ck["step"] <= schedule_steps:
            raise ValueError("Recovery step is outside the original plan")
        if ck["config"]["model"] != c.to_dict()["model"]:
            raise ValueError("Resume model mismatch")
        if (ck["sampler_stress"] != a.stress or ck.get("sampler_group_by_object", False) != a.group_by_object
                or ck.get("sampler_stress_activation", False) != a.stress_activation
                or ck.get("schedule_steps") != schedule_steps
                or ck.get("token_budget") != a.token_budget or ck.get("max_visual_tokens") != max_visual_tokens):
            raise ValueError("Resume training plan mismatch (order, schedule or token budget)")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        if a.offload_optimizer:
            move_states(opt, model.parameters(), "cpu")
        scheduler.load_state_dict(ck["scheduler"])
        first = int(ck["step"])
        elapsed_before = float(ck.get("training_elapsed_seconds", 0.))
        skipped_updates = int(ck.get("skipped_updates", 0))
        states = ck.get("rank_rng_states") or []
        if len(states) == world:
            restore_rng(states[rank], device)
            previous_peaks = ck.get("gpu_peak_allocated_gib", [0.] * world)
        if rank == 0:
            restored = {}
            for name, current in [
                ("model", model.state_dict()),
                ("optimizer", opt.state_dict()),
                ("scheduler", scheduler.state_dict()),
            ]:
                before = state_digest(ck[name])
                after = state_digest(current)
                assert before == after, f"Restored {name} state differs"
                restored[name] = after
            write_json(out / f"recovery_verified_step{first}.json", {
                "status": "PASSED", "step": first, "states_identical": restored, "contract_sha256": contract["sha256"],
                "checkpoint_world_size": ck.get("world_size"), "world_size": world})
            logging.info("resumed step %d (checkpoint world %s, now %d)", first, ck.get("world_size"), world)
        del ck

    objective = TrainingObjective(model, HungarianIntervalCriterion(c.loss).to(device))
    # The single-GPU offload path can also omit DDP's redundant gradient buckets.
    runner = objective if a.offload_optimizer else DDP(
        objective, device_ids=[local], output_device=local, broadcast_buffers=False,
        find_unused_parameters=True, gradient_as_bucket_view=True, bucket_cap_mb=32,
    )
    collator = OnlineVideoCollator(tok.pad_token_id, c.model.num_slots, dataset.plans, video_processor,
                                   decode_threads=a.decode_threads, chunk_frames=a.vision_chunk_frames)
    builder = TaskBuilder(dataset, collator, out / "decode_failures.jsonl", rank, a.max_decode_failures)
    prefetcher = BoundedBytePrefetcher(
        batch_source=RankTasks(batches[first:stop], units, logical), build_batch=builder.build, cost_of=builder.cost,
        max_inflight_bytes=int(a.prefetch_gib * 2**30), max_inflight_batches=a.prefetch_batches,
        build_threads=a.prefetch_batches, name="online-prefetch")
    memory = CgroupMemory()
    base_events = memory.sample().get("events", {})
    interrupted = [False]
    handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    for sig in handlers:
        signal.signal(sig, lambda *_: interrupted.__setitem__(0, True))
    ownership = Ownership(out, a.owner_id) if (a.owner_id and rank == 0) else None
    if ownership is not None:
        ownership.start()
    start = time.monotonic()
    last_log = start
    window_examples = 0
    window_loss = 0.
    window_steps = 0
    observed_peak = list(previous_peaks)
    reserved_peak = 0.
    last_checkpoint = [start]
    log_every = a.log_every or c.training.log_every

    # Save all ranks' RNG state, but write model and optimizer only once, atomically.
    def checkpoint(step, name):
        states = [None] * world if rank == 0 else None
        dist.gather_object(local_rng(device), states, dst=0)
        if rank == 0:
            data = {"model": _tensors_to_cpu(model.state_dict()), "optimizer": _tensors_to_cpu(opt.state_dict()),
                    "scheduler": scheduler.state_dict(), "step": step,
                    "epoch": sum(len(b) for b in batches[:step]) / len(dataset), "config": c.to_dict(),
                    "world_size": world, "reference_world_size": REFERENCE_WORLD, "rank_rng_states": states,
                    "schedule_steps": schedule_steps, "sampler_stress": a.stress,
                    "sampler_stress_activation": a.stress_activation, "sampler_group_by_object": a.group_by_object,
                    "examples_seen": sum(len(b) for b in batches[:step]),
                    "spatial_pooler_num_queries": c.model.spatial_pooler_num_queries,
                    "spatial_pooler_config": model.spatial_pooler.config_dict(),
                    "token_budget": a.token_budget, "max_visual_tokens": max_visual_tokens,
                    "skipped_updates": skipped_updates, "visual_features": "online"}
            data["training_contract"] = contract
            data["training_elapsed_seconds"] = elapsed_before + time.monotonic() - start
            data["gpu_peak_allocated_gib"] = observed_peak
            path = out / name
            atomic_torch_save(data, path)
            temp = out / ".checkpoint_last.tmp"
            temp.unlink(missing_ok=True)
            temp.symlink_to(path.name)
            temp.replace(out / "checkpoint_last.pt")
        dist.barrier(device_ids=[local])
        last_checkpoint[0] = time.monotonic()

    if rank == 0:
        write_json(
            out / "data_audit.json",
            {
                "records": len(dataset),
                "planned_steps": planned,
                "sum_epoch_samples": sum(map(len, batches)),
                "sample_id_sha256": order_sha,
                "sampler": (
                    f"global{global_batch}; four logical{logical} groups in eight (group, half) "
                    f"units dealt to {world} rank(s); inactive ranks use zero-weight dummy"
                ),
                "group_by_object": a.group_by_object,
                "resumed_from_step": first,
                "executed_examples": sum(map(len, batches[first:stop])),
                "T_max": max(lengths),
                "K": c.model.spatial_pooler_num_queries,
                "max_sequence_upper_bound": max(visual_costs) + text_tokens,
                "pooling_position": c.model.spatial_pooler_position,
                "visual_tokens_max": max(visual_costs),
                "visual_tokens_per_epoch": sum(visual_costs),
                "online": dataset.online_summary,
            },
        )

    def verify_rank_weights(step):
        digest = hashlib.sha256()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                digest.update(name.encode())
                digest.update(parameter.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        hashes = [None] * world
        dist.all_gather_object(hashes, digest.hexdigest())
        if len(set(hashes)) != 1:
            raise RuntimeError(f"Rank parameter divergence: {hashes}")
        if rank == 0:
            with (out / "rank_sync_checks.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "sha256_by_rank": hashes, "all_identical": True}) + "\n")

    verify_rank_weights(first)
    previous_end = time.monotonic()
    # Trainer owns iteration, synchronized backward and optimizer commits.
    stream = iter(prefetcher)

    def prepare(step: int) -> Step:
        nonlocal reserved_peak
        unit_batches = next(stream)
        tick = time.monotonic()
        data_wait = tick - previous_end
        # Keep the cumulative high-water mark and separately capture the
        # forward/backward phase before any staged AdamW state is loaded.
        previous_peak = max(observed_peak[rank], torch.cuda.max_memory_allocated(device) / 2**30)
        reserved_peak = max(reserved_peak, torch.cuda.max_memory_reserved(device) / 2**30)
        torch.cuda.reset_peak_memory_stats(device)
        global_indices = batches[step - 1]
        active = math.ceil(len(global_indices) / logical)
        partial_update = len(global_indices) < global_batch
        # ---- physical chunks of every unit this rank owns -------------------------
        chunks = [ch for unit in unit_batches for ch in physical_chunks(
            unit, world=world, active=active, budget=a.token_budget, limit=min(a.microbatch, logical),
            max_sequence=a.max_sequence, pre_pool_queries=None if post else c.model.spatial_pooler_num_queries,
            packing_kernel=getattr(model, "packing_kernel", None), row_tokens=c.training.packing_row_tokens,
        )]
        micro, seq = max(ch.capacity for ch in chunks), max(ch.width for ch in chunks)
        local_examples = sum(len(ch.indices) for ch in chunks if ch.scale > 0)
        padded_tokens = sum(ch.width * len(ch.indices) for ch in chunks)
        executed_tokens = sum(ch.tokens for ch in chunks)
        max_row_tokens = max(ch.tokens for ch in chunks)
        chunk_count = len(chunks)

        def tail_event(stage, **fields):
            if partial_update:
                with (out / f"epoch_tail_rank{rank}.jsonl").open("a") as handle:
                    handle.write(json.dumps({"step": step, "rank": rank, "stage": stage, "unix_time": time.time(),
                                             "local_samples": local_examples, "chunks": chunk_count,
                                             "microbatch": micro, "sequence": seq, **fields}) + "\n")
        tail_event("update_start")
        loss_value = 0.
        component_values = torch.zeros(8, device=device, dtype=torch.float64)
        vision_before = encoder.stats["seconds"]
        features = {}
        nonfinite_loss = False
        detached_loss = components = None

        def forward(k):
            nonlocal detached_loss, components, nonfinite_loss
            plan = chunks[k]
            last = k == len(chunks) - 1
            chunk = encoder.attach(select_online_batch(plan.unit, plan.indices), features)
            if partial_update and last:
                tail_event("waiting_before_last_microbatch", chunk=k)
                wait_for_last_microbatch(tail_control_group, device)
                tail_event("last_microbatch_ready", chunk=k)
            loss, components = runner(chunk, plan.logical_n, plan.positives, plan.scale)
            if not torch.isfinite(loss):
                nonfinite_loss = True
                logging.warning("rank %d step %d: non-finite loss on samples %s (seq %d)", rank, step,
                                chunk["sample_id"], seq)
            detached_loss = loss.detach()
            return loss

        def after_backward(k):
            nonlocal loss_value, component_values
            loss_value += float(detached_loss) / world
            component_values += components / world
            tail_event("microbatch_complete", chunk=k, synchronized=k == chunk_count - 1)
            later = set().union(*(ch.objects for ch in chunks[k + 1:]))
            for oid in [oid for oid in features if oid not in later]:
                del features[oid]
            if k == chunk_count - 1:
                chunks.clear()
                if rank == 0 and (step <= 3 or step % log_every == 0 or step == stop):
                    record_gradients(model.spatial_pooler, out, step)

        def begin_optimizer():
            nonlocal backward_peak, optimizer_start
            backward_peak = torch.cuda.max_memory_allocated(device) / 2**30
            optimizer_start = time.monotonic()

        backward_peak = optimizer_start = 0.0

        def report_step(result: UpdateResult) -> StepEnd:
            nonlocal skipped_updates, observed_peak, window_examples, window_loss, window_steps, last_log
            vision_seconds = encoder.stats["seconds"] - vision_before
            grad = result.grad_norm
            if result.skipped:
                skipped_updates += 1
                logging.warning("rank %d step %d: non-finite gradient norm; optimizer step skipped (%d so far)",
                                rank, step, skipped_updates)
            torch.cuda.synchronize(device)
            optimizer_seconds = time.monotonic() - optimizer_start
            tail_event("optimizer_update_complete")
            update_seconds = time.monotonic() - tick
            sample = memory.sample()
            current, working, limit = host_memory_usage(sample)
            unsafe = working > min(a.host_guard_gib * 2**30, limit * 0.95) or sample.get("events", {}).get(
                "oom_kill", 0
            ) > base_events.get("oom_kill", 0)
            save_due = (
                rank == 0
                and bool(c.training.checkpoint_max_seconds)
                and time.monotonic() - last_checkpoint[0] >= c.training.checkpoint_max_seconds
            )
            taken_over_by = ownership.new_owner() if ownership is not None else None
            stats = torch.tensor([loss_value, float(interrupted[0] or unsafe or taken_over_by is not None),
                                  float(save_due), float(nonfinite_loss)], device=device, dtype=torch.float64)
            dist.all_reduce(stats)
            dist.all_reduce(component_values)
            finite = bool(torch.isfinite(stats[0])) and stats[3] == 0
            if finite and not torch.isclose(component_values[4:].sum(), stats[0], rtol=1e-5, atol=1e-6):
                raise RuntimeError("Logged loss contributions do not reconstruct the training objective")
            peak = torch.tensor(
                [
                    max(previous_peak, torch.cuda.max_memory_allocated(device) / 2**30),
                    data_wait,
                    update_seconds,
                    float(micro),
                    float(seq),
                    vision_seconds,
                    chunk_count,
                    padded_tokens,
                    executed_tokens,
                    max_row_tokens,
                    max(reserved_peak, torch.cuda.max_memory_reserved(device) / 2**30),
                    backward_peak,
                    optimizer_seconds,
                ],
                device=device,
            )
            peaks = [torch.empty_like(peak) for _ in range(world)]
            dist.all_gather(peaks, peak)
            observed_peak = [max(x, float(p[0].item())) for x, p in zip(observed_peak, peaks)]
            window_examples += len(global_indices)
            window_loss += float(stats[0]) if finite else 0.
            window_steps += 1
            if rank == 0:
                now = time.monotonic()
                status = {
                    "status": "training",
                    "step": step,
                    "planned_steps": planned,
                    "epoch": sum(len(b) for b in batches[:step]) / len(dataset),
                    "elapsed_seconds": elapsed_before + now - start,
                    "loss": float(stats[0]),
                    "grad_norm": float(grad),
                    "gpu_peak_allocated_gib": observed_peak,
                    "cgroup_current_gib": current / 2**30,
                    "cgroup_working_gib": working / 2**30,
                    "skipped_updates": skipped_updates,
                    "host_memory_source": "cgroup" if sample.get("current_bytes") is not None else "meminfo",
                    "rank_timing_and_shape": [p.tolist() for p in peaks],
                    "rank_columns": [
                        "gpu_peak_gib",
                        "data_wait_s",
                        "update_s",
                        "microbatch",
                        "sequence",
                        "vision_s",
                        "chunks",
                        "padded_tokens",
                        "executed_tokens",
                        "max_row_tokens",
                        "gpu_peak_reserved_gib",
                        "forward_backward_peak_gib",
                        "optimizer_s",
                    ],
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                }
                status["loss_components"] = {
                    name: dict(
                        zip(("start", "end", "membership", "presence"), component_values[offset : offset + 4].tolist())
                    )
                    for name, offset in [("raw", 0), ("weighted", 4)]
                }
                write_json(out / "status.json", status)
                if step <= 3 or step % log_every == 0 or step == stop:
                    row = status | {
                        "window_loss": window_loss / window_steps,
                        "examples_per_second": window_examples / (now - last_log),
                        "seconds_per_step": (now - last_log) / window_steps,
                        "rank0_microbatch": micro,
                        "rank0_sequence": seq,
                        "lr": {g["group_name"]: g["lr"] for g in opt.param_groups},
                        "decode": collator.reader_stats(),
                        "vision": dict(encoder.stats),
                        "prefetch": prefetcher.stats(),
                    }
                    with (out / "train_log.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    logging.info(
                        "step %d/%d epoch %.4f loss %.5f grad %.3f %.2f ex/s %.1f s/step "
                        "(data wait %.1f, vision %.1f) seq %d micro %d peaks %s",
                        step,
                        planned,
                        status["epoch"],
                        row["window_loss"],
                        float(grad),
                        row["examples_per_second"],
                        row["seconds_per_step"],
                        max(float(p[1]) for p in peaks),
                        max(float(p[5]) for p in peaks),
                        int(max(float(p[4]) for p in peaks)),
                        micro,
                        [round(x, 1) for x in observed_peak],
                    )
                    window_examples = 0
                    window_loss = 0.
                    window_steps = 0
                    last_log = now
            if step == first + 1:
                verify_rank_weights(step)

            def save_epoch():
                verify_rank_weights(step)
                epoch_number = epoch_ends.index(step) + 1
                checkpoint(step, f"checkpoint_epoch{epoch_number}.pt")
                if rank == 0:
                    write_json(out / f"epoch{epoch_number}_summary.json", status | {
                        "status": "epoch_complete", "epoch_number": epoch_number})

            def complete():
                nonlocal previous_end
                if stopping and rank == 0:
                    reason = (f"handed over to {taken_over_by}" if taken_over_by is not None
                              else "signal or host working memory guard")
                    write_json(out / "status.json", status | {"status": "stopped_safely", "reason": reason})
                    logging.info("stopping after step %d: %s", step, reason)
                    if taken_over_by is not None:
                        ownership.release(step, taken_over_by)
                previous_end = time.monotonic()

            stopping = bool(stats[1] > 0)
            save = None
            if step in epoch_ends:
                save = save_epoch
            elif (step == first + 1 or (c.training.checkpoint_every and step % c.training.checkpoint_every == 0)
                  or stats[2] > 0 or stopping):
                save = partial(checkpoint, step, "checkpoint_recovery.pt")
            return StepEnd(save=save, complete=complete, stop=stopping)

        return Step(chunk_count, forward, report_step, after_backward=after_backward,
                    before_step=begin_optimizer, after_step=scheduler.step)

    task = TrainingTask(
        name="gam", module=model, optimizer=opt, max_grad_norm=c.training.max_grad_norm,
        ddp=None if runner is objective else runner, first_step=first, last_step=stop,
        prepare=prepare, optimizer_step=partial(step_with_offload, opt) if a.offload_optimizer else None,
    )
    try:
        outcome = Trainer(task=task).train()
        if outcome.stopped:
            return
        # Resume the generator one last time to release its byte budget and check coverage.
        if next(stream, None) is not None:
            raise RuntimeError("Training stream exceeded the planned steps")
        step = outcome.step
        verify_rank_weights(step)
        if step < planned:
            checkpoint(step, "checkpoint_smoke.pt")
        counts = flash_backend.attention_counts(model)
        if counts is not None:
            # Every rank has its own output. No changes to model weights or the DDP graph.
            write_json(out / f"attention_rank{rank}.json", {
                "rank": rank, "step": step, "resumed_from_step": first, "backend": attention_report["backend"],
                "self_check_relative_l2": attention_report["self_check_relative_l2"],
                "packed_self_check_relative_l2": attention_report.get("packed_self_check_relative_l2", {}),
                "layer_calls_including_recompute": counts,
            })
        if rank == 0:
            final = "complete" if step == planned else "smoke_complete"
            write_json(
                out / "training_summary.json",
                {
                    "status": final,
                    "step": step,
                    "planned_steps": planned,
                    "epoch": sum(len(b) for b in batches[:step]) / len(dataset),
                    "examples_seen": sum(len(b) for b in batches[:step]),
                    "elapsed_seconds": elapsed_before + time.monotonic() - start,
                    "executed_examples": sum(map(len, batches[first:step])),
                    "resumed_from_step": first,
                    "gpu_peak_allocated_gib": observed_peak,
                    "world_size": world,
                    "token_budget": a.token_budget,
                    "max_visual_tokens": max_visual_tokens,
                    "skipped_updates": skipped_updates,
                    "decode_failures": builder.failures,
                    "dropped_examples_rank0": builder.dropped_examples,
                    "loader": {
                        "prefetch": prefetcher.stats(),
                        "decode": collator.reader_stats(),
                        "vision": dict(encoder.stats),
                    },
                    "cgroup_final": memory.sample(),
                    "online": dataset.online_summary,
                },
            )
            write_json(out / "status.json", {"status": final, "step": step, "planned_steps": planned})
    finally:
        stream.close()
        prefetcher.close()
        if ownership is not None:
            ownership.stop()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if own_group:
            shutdown_distributed()
        else:
            dist.destroy_process_group(tail_control_group)


if __name__ == "__main__":
    main()
