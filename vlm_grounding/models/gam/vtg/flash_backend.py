"""FlashAttention-3 (H100 / Hopper) or FlashAttention-2 (A100 / Ampere) for the six
bidirectional full-attention layers of the Qwen3.5 language model.

The original run used PyTorch SDPA with its built-in flash kernel
(``vtg.efficient_sdpa.flash_key_padding_attention``).  Those layers attend over every visual
token of a video (up to ~384k here), so they are most of the training time.  This module
swaps only the kernel; the attention itself is unchanged:

* same inputs, same ``1/sqrt(head_dim)`` scale, non-causal, grouped KV heads (8 query / 2 KV);
* same key-padding handling as the original: padded KEYS are removed per sample, queries keep
  their positions;
* only ``Qwen3_5Attention`` (language model) is rerouted.  The vision tower calls the same
  registry entry and stays on its stock path, as when the original feature cache was made;
* anything this path does not cover (CPU, causal, dropout, float32, additive masks) falls
  through to the previously registered function.

``install`` runs a numerical self-check against the previous SDPA path on every rank
(outputs and gradients, with and without padding) and refuses to continue if they disagree,
so a silent layout / scale / GQA mismatch cannot train a different model.
"""
from __future__ import annotations

import importlib.util
import logging
import math
import os
import platform
import sys
from pathlib import Path

import torch

# Match the ConCor-2 release. Never resolve a mutable branch from a training worker.
FA3_REPO = "kernels-community/flash-attn3"
FA3_REVISION = "e29f138fc363b396e5d2706c8a5f6fa7d36f41e0"
SELF_CHECK_TOLERANCE = 3e-2  # relative L2; BF16 kernels agree to ~1e-2


def resolve_kind(requested: str | None, device) -> str | None:
    """'auto' -> fa3 on Hopper (sm90), fa2 on Ampere (sm80), else None (keep SDPA)."""
    kind = (requested or "sdpa").strip().lower()
    if kind in ("", "0", "off", "none", "sdpa"):
        return None
    if kind == "auto":
        major = torch.cuda.get_device_capability(device)[0]
        return {9: "fa3", 8: "fa2"}.get(major)
    if kind not in ("fa3", "fa2"):
        raise ValueError(f"attention backend must be auto, fa3, fa2 or sdpa, got {requested!r}")
    return kind


def training_attention(requested: str, devices) -> str:
    """Choose one locally available backend for all training ranks. Explicit choices stay strict."""
    if requested != "auto":
        return requested
    kinds = {resolve_kind("auto", device) for device in devices}
    if len(kinds) != 1 or None in kinds:
        return "sdpa"
    kind = kinds.pop()
    try:
        _load(kind)
    except (ImportError, OSError) as exc:
        logging.warning("%s unavailable, using SDPA: %s", kind.upper(), exc)
        return "sdpa"
    return kind


def fa3_snapshot() -> Path:
    """Look up the pinned Hub snapshot or a manually staged, offline copy."""
    if root := os.environ.get("VTG_FA3_KERNEL_DIR"):
        return Path(root).expanduser()
    from huggingface_hub.constants import HF_HUB_CACHE

    return Path(HF_HUB_CACHE) / ("models--" + FA3_REPO.replace("/", "--")) / "snapshots" / FA3_REVISION


def fa3_variant() -> str:
    """Return the native extension directory for the current PyTorch ABI."""
    if not torch.version.cuda or sys.platform != "linux":
        raise OSError("GAM FA3 needs a CUDA-enabled PyTorch build on Linux")
    major, minor = torch.__version__.split(".")[:2]
    abi = "cxx11" if torch.compiled_with_cxx11_abi() else "cxx98"
    cuda = torch.version.cuda.replace(".", "")
    return f"torch{major}{minor}-{abi}-cu{cuda}-{platform.machine()}-linux"


def _load_fa3():
    """Load the pre-staged kernels-community/flash-attn3 variant. No network I/O."""
    variant = fa3_snapshot() / "build" / fa3_variant()
    init = variant / "__init__.py"
    if not init.is_file() or not list(variant.glob("_flash_attn3_*.so")):
        raise FileNotFoundError(
            f"No matching FlashAttention-3 build under {variant}. "
            "Run python -m vlm_grounding.tools.gam.prepare_fa3 --download once or set VTG_FA3_KERNEL_DIR "
            "to an offline snapshot containing build/."
        )
    name = "vtg_flash_attn3_" + variant.name.replace("-", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, init)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load the FA3 package at {init}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name].flash_attn_func, str(variant)


def load_varlen_fa3():
    _, location = _load_fa3()
    module = sys.modules["vtg_flash_attn3_" + Path(location).name.replace("-", "_")]
    if not hasattr(module, "flash_attn_varlen_func"):
        raise RuntimeError("GAM packing needs a FlashAttention-3 build with flash_attn_varlen_func")
    return module.flash_attn_varlen_func


def _load(kind: str):
    if kind == "fa3":
        return _load_fa3()
    from flash_attn import __version__, flash_attn_func

    return flash_attn_func, f"flash_attn {__version__}"


def record_attention(module, path: str) -> None:
    """Count layer dispatches, including recomputation, on the calling GAM instance only."""
    counts = getattr(module, "_gam_attention_counts", None)
    if counts is not None:
        counts[path] += 1


def track_attention(lm, attention_class) -> None:
    """Start after the numerical probes so self-checks cannot count as training."""
    counts = {"regular": 0, "packed_varlen": 0, "fallback": 0}
    lm._gam_attention_counts = counts
    for module in lm.modules():
        if isinstance(module, attention_class):
            module._gam_attention_counts = counts


def attention_counts(model) -> dict | None:
    counts = getattr(model.backbone.model.language_model, "_gam_attention_counts", None)
    return None if counts is None else dict(counts)


def make_attention(flash_attn_func, previous, text_attention_class):
    def flash_full_attention(module, query, key, value, attention_mask,
                             dropout=0., scaling=None, is_causal=None, **kwargs):
        if (not isinstance(module, text_attention_class) or query.device.type != "cuda"
                or dropout != 0. or is_causal is not False
                or query.dtype not in (torch.bfloat16, torch.float16)
                or not (attention_mask is None
                        or (attention_mask.dtype == torch.bool and attention_mask.ndim == 4
                            and attention_mask.shape[1:3] == (1, 1)))):
            record_attention(module, "fallback")
            return previous(module, query, key, value, attention_mask,
                            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs)
        record_attention(module, "regular")
        # [B, heads, L, D] -> [B, L, heads, D]; KV keep their fewer heads (native GQA).
        q, k, v = query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        if attention_mask is None or bool(attention_mask.all()):
            output = flash_attn_func(q, k, v, softmax_scale=scaling, causal=False)
        else:
            # One sample at a time with its padded keys removed (exact; same rule as the
            # original SDPA path). unbind has one stack backward.
            results = []
            for qi, ki, vi, mask in zip(q.unbind(0), k.unbind(0), v.unbind(0), attention_mask.unbind(0)):
                valid = mask[0, 0].nonzero().flatten()
                if valid.numel() != ki.shape[0]:
                    ki, vi = ki.index_select(0, valid), vi.index_select(0, valid)
                results.append(flash_attn_func(qi.unsqueeze(0), ki.unsqueeze(0), vi.unsqueeze(0),
                                               softmax_scale=scaling, causal=False))
            output = torch.cat(results)
        return output.contiguous(), None

    return flash_full_attention


def self_check(new, reference, module, device) -> dict:
    """Outputs and gradients of ``new`` vs the SDPA ``reference`` on random BF16 inputs."""
    heads = int(module.config.num_attention_heads)
    kv_heads = int(module.config.num_key_value_heads)
    dim = int(module.head_dim)
    length, batch = 3000, 2  # > 2048: the reference takes its own flash path
    generator = torch.Generator(device="cpu").manual_seed(20260720)

    def draw(*shape):
        return torch.randn(*shape, generator=generator).to(device=device, dtype=torch.bfloat16)

    base = [draw(batch, heads, length, dim), draw(batch, kv_heads, length, dim), draw(batch, kv_heads, length, dim)]
    weight = draw(batch, length, heads, dim).float()
    padded = torch.ones(batch, 1, 1, length, dtype=torch.bool, device=device)
    padded[1, 0, 0, 1000:1500] = False  # padding in the middle, like video pad before the text
    report = {}
    for name, mask in (("no_padding", None), ("key_padding", padded)):
        values = {}
        for label, function in (("new", new), ("reference", reference)):
            inputs = [x.clone().requires_grad_(True) for x in base]
            with torch.enable_grad():
                output, _ = function(module, *inputs, mask, dropout=0., scaling=module.scaling, is_causal=False)
                (output.float() * weight).sum().backward()
            values[label] = [output.detach().float()] + [x.grad.float() for x in inputs]
        for part, a, b in zip(("output", "grad_q", "grad_k", "grad_v"), values["new"], values["reference"]):
            if a.shape != b.shape:
                raise RuntimeError(f"attention self-check: {part} shape {tuple(a.shape)} vs {tuple(b.shape)}")
            report[f"{name}.{part}"] = float((a - b).norm() / b.norm().clamp_min(1e-12))
    return report


def install(requested: str | None, device, model, logger: logging.Logger | None = None) -> dict:
    """Register the flash kernel for the language-model full attention. Returns a report."""
    kind = resolve_kind(requested, device)
    if kind is None:
        return {"backend": "sdpa (PyTorch flash kernel, original path)", "requested": requested}
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    name = model.backbone.model.language_model.config._attn_implementation
    if name != "sdpa":
        raise ValueError(f"expected attention_implementation 'sdpa', got {name!r}")
    from .efficient_sdpa import install as install_backend
    lm = model.backbone.model.language_model
    module = next(m for m in lm.modules() if isinstance(m, qwen.Qwen3_5Attention))
    previous = ALL_ATTENTION_FUNCTIONS[module.config._attn_implementation]
    if kind == "fa3" and torch.cuda.get_device_capability(device)[0] != 9:
        raise RuntimeError("GAM FA3 requires an NVIDIA Hopper GPU (compute capability 9.x)")
    if getattr(previous, "_vtg_flash_kind", None) == kind:
        return previous._vtg_report
    flash_attn_func, source = _load(kind)
    function = make_attention(flash_attn_func, previous, qwen.Qwen3_5Attention)
    errors = self_check(function, previous, module, device)
    worst = max(errors.values())
    report = {"backend": kind, "source": source, "requested": requested, "self_check_relative_l2": errors,
              "self_check_tolerance": SELF_CHECK_TOLERANCE, "gpu": torch.cuda.get_device_name(device)}
    if any(not math.isfinite(value) or value >= SELF_CHECK_TOLERANCE for value in errors.values()):
        raise RuntimeError(f"{kind} disagrees with the SDPA reference: {errors}")
    function._vtg_flash_kind = kind
    function._vtg_report = report
    install_backend(lm, "gam_" + kind, function)
    track_attention(lm, qwen.Qwen3_5Attention)
    if logger is not None:
        logger.info("full attention -> %s (%s); self-check max relative L2 %.2e", kind, source, worst)
    return report
