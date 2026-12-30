"""Load GAM queries and join them to the released video mapping by sample ID."""

from __future__ import annotations

import json
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from vlm_grounding.data.gam.config import DataConfig


class EpochBatchSampler(Sampler[list[tuple[int, int]]]):
    """Deterministic epoch-aware batches with an O(1)-decode resume cursor."""

    def __init__(
        self,
        dataset_size: int,
        batch_size: int,
        shuffle: bool,
        drop_last: bool,
        seed: int,
        lengths: list[float] | None = None,
        group_by_length: bool = False,
    ) -> None:
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self.lengths = [float(x) for x in lengths] if lengths is not None else None
        self.group_by_length = bool(group_by_length) and self.lengths is not None
        if self.group_by_length and len(self.lengths) != self.dataset_size:
            raise ValueError("lengths must match dataset_size for group_by_length")
        self.epoch = 0
        self.start_batch = 0
        if self.drop_last:
            self.batches_per_epoch = self.dataset_size // self.batch_size
        else:
            self.batches_per_epoch = math.ceil(self.dataset_size / self.batch_size)

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        if start_batch < 0 or start_batch > self.batches_per_epoch:
            raise ValueError(f"start_batch must be in [0, {self.batches_per_epoch}], got {start_batch}")
        self.epoch = int(epoch)
        self.start_batch = int(start_batch)

    def _iter_grouped(self):
        # Group nearby lengths to limit padding, then shuffle batches deterministically by epoch.
        # Every example appears exactly once when drop_last is off.
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.dataset_size, generator=generator).tolist()
        order = sorted(perm, key=lambda i: self.lengths[i])  # stable: keeps the perm shuffle within equal lengths
        if self.drop_last:
            order = order[: self.batches_per_epoch * self.batch_size]
        batches = [order[o : o + self.batch_size] for o in range(0, len(order), self.batch_size)]
        batch_gen = torch.Generator().manual_seed(self.seed + self.epoch + 1000003)
        batch_order = torch.randperm(len(batches), generator=batch_gen).tolist()
        batches = [batches[i] for i in batch_order]
        for b in range(self.start_batch, len(batches)):
            yield [(self.epoch, index) for index in batches[b]]

    def __iter__(self):
        if self.group_by_length:
            yield from self._iter_grouped()
            return
        if self.shuffle:
            generator = torch.Generator().manual_seed(self.seed + self.epoch)
            indices = torch.randperm(self.dataset_size, generator=generator).tolist()
        else:
            indices = list(range(self.dataset_size))
        if self.drop_last:
            indices = indices[: self.batches_per_epoch * self.batch_size]
        first_index = self.start_batch * self.batch_size
        for offset in range(first_index, len(indices), self.batch_size):
            batch = indices[offset : offset + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            yield [(self.epoch, index) for index in batch]

    def __len__(self) -> int:
        return max(self.batches_per_epoch - self.start_batch, 0)


def rank_half(logical: list, part: int) -> list:
    """Split each logical batch between two ranks, giving the odd sample to rank zero."""
    if part not in (0, 1):
        raise ValueError("A logical batch is shared by exactly two ranks")
    split = (len(logical) + 1) // 2
    return logical[part * split : (part + 1) * split]


def load_jsonl(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            records.append(record)
            if limit is not None and len(records) >= limit:
                break
    if not records:
        raise ValueError(f"No examples found in {path}")
    return records


class QueryDataset(Dataset, ABC):
    """Tokenize text and prepare targets. The collator handles video I/O."""

    @abstractmethod
    def locator(self, index: int) -> dict[str, Any]:
        """Describe the video and its spatial and temporal dimensions."""

    def __init__(
        self,
        annotations: str | Path,
        data_config: DataConfig,
        pretrained_path: str,
        moment_token_start: int,
        num_slots: int,
        training: bool,
    ) -> None:
        self.annotations = str(annotations)
        self.data_config = data_config
        self.pretrained_path = pretrained_path
        self.moment_token_start = int(moment_token_start)
        self.num_slots = int(num_slots)
        self.training = bool(training)

        limit = data_config.train_limit if training else data_config.val_limit
        self.records = load_jsonl(annotations, limit=limit)

        mapping_path = data_config.spatial_cache_mapping_train if training else data_config.spatial_cache_mapping_val
        if not mapping_path:
            raise ValueError(f"Online video data requires data.spatial_cache_mapping_{'train' if training else 'val'}")
        with np.load(str(mapping_path) + ".npz", allow_pickle=False) as blob:
            map_sample_id = blob["sample_id"]
            self._map_object_id = blob["object_id"]
            self._map_T = blob["T"]
            self._map_S = blob["S"]
            self._map_h = blob["spatial_h"]
            self._map_w = blob["spatial_w"]
        with open(str(mapping_path) + ".json", encoding="utf-8") as handle:
            self.mapping_sidecar = json.load(handle)

        # The join key is sample_id, so the mapping stays valid under --train-limit and under
        # any record ordering.  Every record must resolve: a missing one is a hard error, never
        # a silent skip and never a fall back to the old mean features.
        row_by_sample_id = {sid.decode(): row for row, sid in enumerate(map_sample_id.tolist())}
        rows: list[int] = []
        unresolved: list[str] = []
        seen: set[str] = set()
        for record in self.records:
            sid = str(record["sample_id"])
            if sid in seen:
                raise ValueError(f"Duplicate sample_id: {sid}")
            seen.add(sid)
            moments = int(record.get("num_moments", len(record["intervals_sec"])))
            if moments != len(record["intervals_sec"]) or not 0 <= moments <= self.num_slots:
                raise ValueError(f"{sid} has invalid num_moments={moments}")
            row = row_by_sample_id.get(sid)
            if row is None:
                unresolved.append(sid)
            else:
                rows.append(row)
        if unresolved:
            raise RuntimeError(
                f"{len(unresolved)} of {len(self.records)} annotation records have no entry in "
                f"{mapping_path}.npz (first 5: {unresolved[:5]}). Check the released GAM mapping files."
            )
        self._rows = np.asarray(rows, dtype=np.int64)
        if self.mapping_sidecar.get("annotation_path") and os.path.realpath(
            self.mapping_sidecar["annotation_path"]
        ) != os.path.realpath(self.annotations):
            raise RuntimeError(
                "mapping artifact was built for "
                f"{self.mapping_sidecar['annotation_path']} but this dataset loads "
                f"{self.annotations}"
            )

        self._tokenizer = None

    def __len__(self) -> int:
        return len(self.records)

    def _get_tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.pretrained_path, local_files_only=True)
        return self._tokenizer

    def temporal_lengths(self) -> list[int]:
        """Authoritative ``T`` per record, straight from the video plan."""
        return [int(self._map_T[int(row)]) for row in self._rows]

    @staticmethod
    def _unwrap_index(index) -> int:
        """The EpochBatchSampler yields ``(epoch, idx)`` tuples (``__getitem__`` unwraps them);
        the byte-cost and build paths see the same raw index and must unwrap identically."""
        if isinstance(index, tuple):
            _, index = index
        return int(index)

    def build_batch(self, indices: list, collator) -> dict[str, Any]:
        """``[sample index] -> collated batch``.  Runs on a prefetch worker thread.
        Indices are passed to ``__getitem__`` verbatim (it accepts the sampler's tuples)."""
        return collator([self[index] for index in indices])

    def __getitem__(self, index: int | tuple[int, int]) -> dict[str, Any]:
        if isinstance(index, tuple):
            _, index = index
        index = int(index)
        record = self.records[index]
        tokenizer = self._get_tokenizer()
        encoded = tokenizer(
            str(record["query"]),
            add_special_tokens=True,
            truncation=True,
            max_length=self.data_config.max_query_tokens,
            return_tensors="pt",
        )
        query_ids = encoded["input_ids"].squeeze(0)
        moment_ids = torch.arange(
            self.moment_token_start,
            self.moment_token_start + self.num_slots,
            dtype=torch.long,
        )
        input_ids = torch.cat((query_ids, moment_ids), dim=0)
        attention_mask = torch.ones_like(input_ids)
        moment_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        moment_mask[-self.num_slots :] = True

        duration = float(record["video_duration"])
        targets = (torch.tensor(record["intervals_sec"], dtype=torch.float32).reshape(-1, 2) / duration).clamp(0.0, 1.0)

        locator = self.locator(index)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "moment_mask": moment_mask,
            "cache_locator": locator,
            "targets": targets,
            "duration": duration,
            "sample_id": record["sample_id"],
            "qid": int(record.get("qid", index)),
            "video_id": record["video_id"],
            "video_relpath": locator["shard_rel"],
            "video_path": f"{locator['shard_rel']}#{locator['object_id']}",
            "query": record["query"],
            "source": record.get("source", "unknown"),
            "source_split": record.get("source_split", "unknown"),
            "annotation_scope": record.get("annotation_scope", "complete_set"),
            "quality_flags": record.get("quality_flags", []),
            "frame_indices": [],
            "decoder_fps": 0.0,
        }
