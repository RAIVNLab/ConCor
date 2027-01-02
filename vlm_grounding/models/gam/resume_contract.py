"""Resume only this run's exact data, model, objective and optimizer schedule."""

import hashlib
import json
from pathlib import Path


def training_contract(config, annotation_path, sample_order_sha256, world, schedule_steps):
    with Path(annotation_path).open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            digest.update(block)
        annotation_sha = digest.hexdigest()
    training = dict(config["training"])
    training.pop("output_dir", None)
    value = dict(
        model=config["model"],
        loss=config["loss"],
        training=training,
        annotation_sha256=annotation_sha,
        sample_order_sha256=sample_order_sha256,
        world_size=world,
        schedule_steps=schedule_steps,
    )
    value["sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return value


def validate_resume(checkpoint, contract, path, output):
    if Path(path).resolve().parent != Path(output).resolve():
        raise ValueError("Recovery checkpoint must belong to this exact output run")
    if checkpoint.get("training_contract", {}).get("sha256") != contract["sha256"]:
        raise ValueError("Recovery data/model/loss/optimizer/order/schedule contract differs")
    if not 0 < checkpoint["step"] <= contract["schedule_steps"]:
        raise ValueError("Recovery step is outside the original plan")


def state_digest(value):
    import torch

    digest = hashlib.sha256()

    def visit(item):
        if torch.is_tensor(item):
            t = item.detach().cpu().contiguous()
            digest.update(str((t.dtype, tuple(t.shape))).encode())
            digest.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            for x in item:
                visit(x)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()
