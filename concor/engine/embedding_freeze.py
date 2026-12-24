# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Train only the bridge-token rows of the token embedding table.

ConCor adds one embedding row per bridge token to the Qwen3.5 vocabulary. With
`freeze_pretrained_embeddings`, the pretrained rows stay exactly at their pretrained values
and only the new rows are trained; the rest of the model is unaffected.

The table remains one trainable parameter. A gradient hook zeroes the gradient of every
pretrained row before it is accumulated (and before DistributedDataParallel reduces it), so
with zero weight decay the AdamW moments of those rows stay zero and their update is exactly
zero.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class PretrainedEmbeddingFreeze:
    """Freezes every row of `embedding` except the contiguous block `trainable_token_ids`."""

    def __init__(self, embedding: nn.Embedding, trainable_token_ids: Sequence[int]):
        token_ids = sorted({int(token_id) for token_id in trainable_token_ids})
        if not token_ids:
            raise ValueError("No trainable token ids: there is nothing left to train in the embedding table.")
        first, last = token_ids[0], token_ids[-1]
        if last - first + 1 != len(token_ids):
            raise ValueError("The trainable token ids must form one contiguous block.")
        if last >= embedding.weight.shape[0]:
            raise ValueError(f"Token id {last} is outside the embedding table ({embedding.weight.shape[0]} rows).")
        self.embedding = embedding
        self.first_trainable = first
        self.last_trainable = last
        self._hook = None
        self._snapshot: Optional[torch.Tensor] = None

    @property
    def num_trainable_rows(self) -> int:
        return self.last_trainable - self.first_trainable + 1

    def install(self) -> None:
        """Register the gradient hook (idempotent)."""
        if self._hook is not None:
            return
        first, last = self.first_trainable, self.last_trainable

        def zero_pretrained_rows(grad: torch.Tensor) -> torch.Tensor:
            if first > 0:
                grad[:first].zero_()
            if last + 1 < grad.shape[0]:
                grad[last + 1 :].zero_()
            return grad

        self._hook = self.embedding.weight.register_hook(zero_pretrained_rows)
        logger.info(
            "Frozen %d pretrained embedding rows; rows %d..%d (%d bridge-token rows) stay trainable.",
            self.embedding.weight.shape[0] - self.num_trainable_rows,
            first,
            last,
            self.num_trainable_rows,
        )

    def reset_optimizer_state(self, optimizer: torch.optim.Optimizer) -> None:
        """Zero the AdamW moments of the frozen rows after an optimizer state was restored.

        A zero gradient keeps a row fixed only while its moments are zero too, which a state
        saved by a run without the freeze would violate.
        """
        state = optimizer.state.get(self.embedding.weight)
        if not state:
            return
        rows = slice(self.first_trainable, self.last_trainable + 1)
        for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            moment = state.get(key)
            if torch.is_tensor(moment) and moment.shape == self.embedding.weight.shape:
                trainable = moment[rows].clone()
                moment.zero_()
                moment[rows] = trainable

    def snapshot(self) -> None:
        """Keep a CPU copy of the table for `verify`."""
        self._snapshot = self.embedding.weight.detach().to("cpu", copy=True)

    @torch.no_grad()
    def verify(self, chunk_rows: int = 32768) -> Optional[Dict[str, float]]:
        """Compare the table with the snapshot.

        Returns `None` without a snapshot; otherwise how many frozen rows and how many
        trainable rows changed, and the largest absolute change of each kind.
        """
        if self._snapshot is None:
            return None
        current = self.embedding.weight.detach()
        num_rows = current.shape[0]
        is_trainable = torch.zeros(num_rows, dtype=torch.bool)
        is_trainable[self.first_trainable : self.last_trainable + 1] = True

        frozen_changed = trainable_changed = 0
        max_frozen_change = max_trainable_change = 0.0
        for start in range(0, num_rows, chunk_rows):
            end = min(start + chunk_rows, num_rows)
            change = (
                (current[start:end].float() - self._snapshot[start:end].to(current.device).float())
                .abs()
                .amax(dim=1)
                .cpu()
            )
            trainable = is_trainable[start:end]
            if (~trainable).any():
                frozen_changed += int((change[~trainable] > 0).sum())
                max_frozen_change = max(max_frozen_change, float(change[~trainable].max()))
            if trainable.any():
                trainable_changed += int((change[trainable] > 0).sum())
                max_trainable_change = max(max_trainable_change, float(change[trainable].max()))
        return {
            "frozen_rows": num_rows - self.num_trainable_rows,
            "frozen_rows_changed": frozen_changed,
            "max_frozen_change": max_frozen_change,
            "trainable_rows": self.num_trainable_rows,
            "trainable_rows_changed": trainable_changed,
            "max_trainable_change": max_trainable_change,
        }

    def log_verification(self, tag: str) -> None:
        """Log whether the pretrained rows are still bit-identical to the snapshot."""
        stats = self.verify()
        if stats is None:
            return
        if stats["frozen_rows_changed"] == 0:
            logger.info(
                "Embedding freeze (%s): %d pretrained rows unchanged; %d/%d bridge-token rows updated.",
                tag,
                stats["frozen_rows"],
                stats["trainable_rows_changed"],
                stats["trainable_rows"],
            )
        else:
            logger.error(
                "Embedding freeze (%s) VIOLATED: %d/%d pretrained rows changed (max |change| %.3e).",
                tag,
                stats["frozen_rows_changed"],
                stats["frozen_rows"],
                stats["max_frozen_change"],
            )


__all__ = ["PretrainedEmbeddingFreeze"]
