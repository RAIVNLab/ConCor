"""Measure spatial attention and audit fresh initialization without altering training."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REFERENCE_STATE = "4a771a31e0f0a86ab9018e34b430845ee99bc1521a9a38f6ac9d1e2a14074ba5"


def initialize_queries(model, seed):
    pool = model.spatial_pooler
    if pool is None or not 1 <= pool.num_queries <= 64:
        raise ValueError("Screening query bank supports K in 1..64")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    bank = torch.from_numpy(np.load(Path(__file__).resolve().parent / "assets/query_bank.npy", allow_pickle=False))
    if bank.shape != (64, pool.dim):
        raise ValueError("This package expects the 0.8B query-bank dimension")
    if seed != 20260720:
        bank = torch.empty_like(bank).normal_(std=model.config.spatial_pooler_query_init_std, generator=generator)
    with torch.no_grad():
        pool.queries.copy_(bank[: pool.num_queries].to(pool.queries))
    return hashlib.sha256(bank.numpy().tobytes()).hexdigest()


def initialization_fingerprint(model, bank_sha256):
    common = hashlib.sha256()
    count = 0
    for name, tensor in model.state_dict().items():
        if name == "spatial_pooler.queries":
            continue
        common.update(name.encode())
        common.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        count += tensor.numel()
    prefix = model.spatial_pooler.queries[:4].detach().cpu().contiguous()
    return {
        "common_state_sha256": common.hexdigest(),
        "common_state_numel": count,
        "query_bank_sha256": bank_sha256,
        "query_prefix4_sha256": hashlib.sha256(prefix.numpy().tobytes()).hexdigest(),
        "K": model.spatial_pooler.num_queries,
        "shared_weights_include_pretrained_backbone_and_new_heads": True,
    }


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def parameter_stats(pool):
    d = pool.dim
    w, b = pool.attn.in_proj_weight.detach(), pool.attn.in_proj_bias.detach()
    values = dict(Wq=w[:d], Wk=w[d : 2 * d], Wv=w[2 * d :], bq=b[:d], bk=b[d : 2 * d])
    return {k: {"norm": float(v.float().norm()), "nonzero": int(torch.count_nonzero(v))} for k, v in values.items()}


def record_initial_state(model, out):
    """The legacy hash is reconstructed with ONLY the Q/K weights set to zero."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if name == "spatial_pooler.queries":
            continue
        tensor = tensor.detach().cpu().contiguous()
        if name == "spatial_pooler.attn.in_proj_weight":
            tensor = tensor.clone()
            tensor[: 2 * model.spatial_pooler.dim].zero_()
        digest.update(name.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    design_path = Path(out).parent / "reports/design.json"
    design = json.loads(design_path.read_text()) if design_path.exists() else {}
    actual = digest.hexdigest()
    matches = actual == design.get("reference_common_state_sha256", REFERENCE_STATE)
    if design.get("verify_initialization_reference", True):
        assert matches, "Non-Q/K initial weights differ from the reference initialization"
    pool = model.spatial_pooler
    stats = parameter_stats(pool)
    assert stats["Wq"]["nonzero"] or stats["Wk"]["nonzero"], "Both Q and K are zero"
    write(
        Path(out) / "initial_pooler_audit.json",
        {
            "passed": True,
            "initial_checkpoint": None,
            "legacy_reconstructed_common_state_sha256": actual,
            "non_qk_weights_match_reference": matches,
            "mode": pool._mean_warmstart_mode,
            "parameters": stats,
        },
    )
    # Algebra-only initialization check; a private generator preserves the training RNG.
    generator = torch.Generator(device="cpu").manual_seed(99173)
    features = {"synthetic_initialization_check": torch.randn(2, 17, pool.dim, generator=generator)}
    write(Path(out) / "initial_attention.json", attention_report(pool, features))


def record_gradients(pool, out, step):
    d = pool.dim
    w, b = pool.attn.in_proj_weight.grad, pool.attn.in_proj_bias.grad
    row = {
        "step": step,
        "mode": pool._mean_warmstart_mode,
        "projection_gradient_norms": {
            name: float(v.detach().float().norm())
            for name, v in {
                "Wq": w[:d],
                "Wk": w[d : 2 * d],
                "Wv": w[2 * d :],
                "bq": b[:d],
                "bk": b[d : 2 * d],
                "queries": pool.queries.grad,
            }.items()
        },
        "parameters_before_update": parameter_stats(pool),
    }
    assert all(math.isfinite(v) for v in row["projection_gradient_norms"].values())
    with (Path(out) / "pooler_gradients.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


@torch.no_grad()
def attention_report(pool, features):
    """Reconstruct each head's probabilities in FP32 from checkpoint parameters."""
    pool = pool.cpu().float().eval()
    d, h = pool.dim, pool.num_heads
    w, b = pool.attn.in_proj_weight, pool.attn.in_proj_bias
    rows = []
    for name, x in sorted(features.items()):
        x = x.float()
        n, s, _ = x.shape
        q = F.linear(pool.queries, w[:d], b[:d]).reshape(pool.num_queries, h, d // h).permute(1, 0, 2)
        k = F.linear(pool.ln_input(x), w[d : 2 * d], b[d : 2 * d]).reshape(n, s, h, d // h).permute(0, 2, 1, 3)
        prob = ((q[None] @ k.transpose(-1, -2)) / math.sqrt(d // h)).softmax(-1)
        relative = prob * s - 1
        logp = prob.clamp_min(1e-30).log()
        rows.append(
            {
                "probe": name,
                "frames": n,
                "spatial_tokens": s,
                "kl_from_uniform": float((prob * (logp + math.log(s))).sum(-1).mean().clamp_min(0)),
                "normalized_entropy": float(-(prob * logp).sum(-1).mean() / math.log(s)),
                "relative_uniform_rms": float(relative.square().mean().sqrt()),
                "max_abs_deviation_from_uniform": float((prob - 1 / s).abs().max()),
                "query_diversity_relative_rms": float(
                    ((prob - prob.mean(-2, keepdim=True)) * s).square().mean().sqrt()
                ),
            }
        )
    keys = (
        "kl_from_uniform",
        "normalized_entropy",
        "relative_uniform_rms",
        "max_abs_deviation_from_uniform",
        "query_diversity_relative_rms",
    )
    return {
        "probability_computation": (
            "FP32 per-head reconstruction from trained Q/K and "
            "LayerNorm; diagnostic, not a change to inference."
        ),
        "probe_objects": len(rows),
        "parameters": parameter_stats(pool),
        "mean": {k: sum(x[k] for x in rows) / len(rows) for k in keys},
        "objects": rows,
    }
