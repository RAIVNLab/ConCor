# coding=utf-8
# Copyright 2026 The ConCor authors. Licensed under the Apache License, Version 2.0.
"""Training checkpoints.

A checkpoint is a directory `step<N>/`:

    config.json, model.safetensors   the model, loadable with `ConCorModel.from_pretrained`
    tokenizer and processor files    the processor, loadable with `ConCorProcessor.from_pretrained`
    *_concor.py                      the code of the model, for `trust_remote_code=True`
    optimizer.pt                     optimizer state
    trainer_state/rank<r>.pt         step counters, data-stream state and RNG state of rank r

Every file is written to a temporary name and renamed, and rank 0 writes its state file
last, so a directory that holds the weights and `trainer_state/rank0.pt` is complete. A
job that is killed while saving leaves an incomplete directory, which resuming skips.
"""

from __future__ import annotations

import glob
import logging
import os
import re
import shutil
import tempfile
from typing import Dict, List, Optional, Tuple

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)

STATE_DIR = "trainer_state"
_STEP_DIR = re.compile(r"^step(\d+)$")


def step_dir(output_dir: str, step: int) -> str:
    return os.path.join(output_dir, f"step{step}")


def atomic_torch_save(obj, path: str) -> None:
    """`torch.save` through a temporary file, so `path` is either absent or complete."""
    temporary = f"{path}.tmp{os.getpid()}"
    torch.save(obj, temporary)
    os.replace(temporary, path)


def save_model(model: torch.nn.Module, directory: str) -> None:
    """Write `config.json` and the weights into `directory`, each file atomically."""
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory, prefix=".saving_") as temporary:
        model.save_pretrained(temporary)
        for name in sorted(os.listdir(temporary)):
            os.replace(os.path.join(temporary, name), os.path.join(directory, name))


def save_checkpoint(
    directory: str,
    model: Optional[torch.nn.Module],
    optimizer: Optional[torch.optim.Optimizer],
    trainer_state: dict,
    rank: int,
) -> None:
    """Write this rank's part of a checkpoint.

    Rank 0 passes the model and the optimizer (identical on all ranks) and writes them
    before its own state file; the other ranks pass `None` and write only their state.
    """
    os.makedirs(os.path.join(directory, STATE_DIR), exist_ok=True)
    if model is not None:
        save_model(model, directory)
    if optimizer is not None:
        atomic_torch_save(optimizer.state_dict(), os.path.join(directory, "optimizer.pt"))
    atomic_torch_save(trainer_state, os.path.join(directory, STATE_DIR, f"rank{rank}.pt"))


def has_weights(directory: str) -> bool:
    return os.path.isfile(os.path.join(directory, "config.json")) and (
        os.path.isfile(os.path.join(directory, "model.safetensors"))
        or os.path.isfile(os.path.join(directory, "model.safetensors.index.json"))
    )


def is_complete(directory: str) -> bool:
    """True when the checkpoint can be resumed from."""
    return has_weights(directory) and os.path.isfile(os.path.join(directory, STATE_DIR, "rank0.pt"))


def list_checkpoints(output_dir: str) -> List[Tuple[int, str]]:
    """`(step, directory)` of every `step<N>` directory in `output_dir`, ascending."""
    if not os.path.isdir(output_dir):
        return []
    found = []
    for name in os.listdir(output_dir):
        match = _STEP_DIR.match(name)
        if match and os.path.isdir(os.path.join(output_dir, name)):
            found.append((int(match.group(1)), os.path.join(output_dir, name)))
    return sorted(found)


def latest_checkpoint(output_dir: str) -> Optional[str]:
    """The newest complete checkpoint in `output_dir`, or `None`."""
    for _, directory in reversed(list_checkpoints(output_dir)):
        if is_complete(directory):
            return directory
        logger.warning("Skipping incomplete checkpoint (interrupted save): %s", directory)
    return None


def remove_temporary_checkpoints(output_dir: str, keep_step: int, save_interval: int, final_step: int) -> None:
    """Delete the checkpoints that only exist for resuming.

    Checkpoints at multiples of `save_interval` and at `final_step` are permanent;
    `keep_step` is the checkpoint that was just written.
    """
    for step, directory in list_checkpoints(output_dir):
        if step == keep_step or step % save_interval == 0 or step == final_step:
            continue
        shutil.rmtree(directory, ignore_errors=True)
        logger.info("Removed temporary checkpoint %s", directory)


def read_state_dict(directory: str) -> Dict[str, torch.Tensor]:
    """The weights stored in a checkpoint directory, on the CPU."""
    single = os.path.join(directory, "model.safetensors")
    if os.path.isfile(single):
        return load_file(single)
    shards = sorted(glob.glob(os.path.join(directory, "model-*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No model weights in {directory}")
    state: Dict[str, torch.Tensor] = {}
    for shard in shards:
        state.update(load_file(shard))
    return state


def read_trainer_state(directory: str, rank: int) -> Optional[dict]:
    """State of `rank`, falling back to rank 0 when the run now uses more ranks."""
    for candidate in (rank, 0):
        path = os.path.join(directory, STATE_DIR, f"rank{candidate}.pt")
        if os.path.isfile(path):
            return torch.load(path, map_location="cpu", weights_only=False)
    return None


def initialize_from_weights(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> Tuple[List[str], List[str]]:
    """Start a new run from the weights of another model (e.g. one without action bridge tokens).

    Parameters are matched by name. A token embedding table with fewer rows than the model
    (a checkpoint without action bridge tokens) fills the leading rows; the remaining rows
    keep their fresh initialization, and so do modules the checkpoint does not have. Any
    other shape mismatch is an error. Returns `(missing_keys, unexpected_keys)`.
    """
    own_state = model.state_dict()
    compatible = {}
    for name, tensor in state.items():
        target = own_state.get(name)
        if target is not None and tuple(target.shape) != tuple(tensor.shape):
            grows = (
                target.dim() == tensor.dim()
                and target.dim() >= 1
                and target.shape[1:] == tensor.shape[1:]
                and target.shape[0] > tensor.shape[0]
            )
            if not grows:
                raise ValueError(
                    f"Shape mismatch for {name}: checkpoint {tuple(tensor.shape)} vs model {tuple(target.shape)}"
                )
            merged = target.detach().clone()
            merged[: tensor.shape[0]] = tensor.to(device=merged.device, dtype=merged.dtype)
            logger.info("Grew %s from %s to %s rows.", name, tensor.shape[0], target.shape[0])
            tensor = merged
        compatible[name] = tensor
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    return list(missing), list(unexpected)


__all__ = [
    "STATE_DIR",
    "atomic_torch_save",
    "has_weights",
    "initialize_from_weights",
    "is_complete",
    "latest_checkpoint",
    "list_checkpoints",
    "read_state_dict",
    "read_trainer_state",
    "remove_temporary_checkpoints",
    "save_checkpoint",
    "save_model",
    "step_dir",
]
