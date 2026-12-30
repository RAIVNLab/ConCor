"""Translate validated GAM recipes to the original worker/checkpoint schema."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import yaml

from vlm_grounding.engine.resources import resource_path


def add_options(parser, train):
    """Existing flags are aliases of typed settings. Keep launch-only options separate."""
    option = parser.add_argument
    option("--paths", dest="data.paths", help="local GAM paths file")
    option("--manifest", dest="data.manifest")
    option("--name", dest="run.name", help="folder name under the configured output_root")
    option("--gpus", dest="run.gpus", type=int, help="1, 2, 4 or 8 (default: all visible)")
    option("--attention", dest="model.attn_implementation", choices=["sdpa", "auto", "fa3", "fa2"])
    option("--k", dest="model.spatial_pooler_num_queries", type=int)
    option(
        "--frame-bce-backend",
        dest=("loss" if train else "grounding") + ".frame_bce_backend",
        choices=["gam", "concor2"],
    )
    option("--cuda-memory-fraction", dest="run.cuda_memory_fraction", type=float)
    option("--host-guard-gib", dest="run.host_guard_gib", type=float)
    option("--decode-threads", dest="data.decode_threads", type=int)
    option("--prefetch-gib", dest="data.prefetch_gib", type=float)
    option("--vision-chunk-frames", dest="data.vision_chunk_frames", type=int)
    if train:
        option("mode", nargs="?", default="train", choices=["check", "train", "eval", "train-eval"])
        option("--output_dir", "--output-dir", dest="run.output_dir")
        option(
            "--packing",
            dest="data.packing",
            action=argparse.BooleanOptionalAction,
            help="use the shared ConCor segmented encoder",
        )
        option("--packing-row-tokens", dest="data.pack_max_tokens", type=int)
        option("--token-budget", dest="data.token_budget", type=int)
        option("--epochs", dest="optim.epochs", type=int)
        option("--offload-optimizer", dest="run.offload_optimizer", action=argparse.BooleanOptionalAction)
        option("--resume", dest="run.resume")
        option("--auto-resume", dest="run.auto_resume", action=argparse.BooleanOptionalAction)
        option("--smoke-steps", dest="run.smoke_steps", type=int)
        option("--smoke-order", dest="run.smoke_order", choices=["normal", "longest", "activation"])
        option("--log-every", dest="run.log_interval", type=int)
        option("--checkpoint-seconds", dest="run.checkpoint_seconds", type=float)
        # The original train-eval command also evaluates checkpoints produced by this invocation.
        option("--datasets", nargs="+", default=None)
        option("--eval-epochs", type=int, nargs="+", default=None)
        option("--eval-checkpoint", default=None)
        option("--eval-smoke-limit", type=int, default=None)
        option("--eval-token-budget", type=int, default=640000)
    else:
        option("--prefetch-batches", dest="data.prefetch_batches", type=int)
        option("--eval-token-budget", "--token-budget", dest="data.token_budget", type=int)
        option("--smoke-limit", dest="run.smoke_limit", type=int)
        option("--extra", nargs=argparse.REMAINDER, default=[], help="additional GAM evaluation worker arguments")


def paths_file(data):
    from vlm_grounding.data.gam.manifest import paths_file as resolve

    return resolve(data.paths)


def run_folder(settings, paths):
    from vlm_grounding.models.gam.settings import GAMEvalSettings

    output = settings.output_dir if isinstance(settings, GAMEvalSettings) else settings.run.output_dir
    return Path(output).expanduser().resolve() if output else Path(paths["output_root"]) / settings.run.name


def eval_datasets(manifests, selected, *, scoring=True, allow_empty=False):
    """Both standalone evaluation and train-eval use the same manifest and scoring protocol."""
    available = sorted(
        p.name.removesuffix(".objects.jsonl")
        for p in manifests.glob("*.objects.jsonl")
        if p.name != "train.objects.jsonl"
    )
    names = selected or available
    if (not names and not allow_empty) or not set(names) <= set(available):
        raise ValueError(f"Check the evaluation sets in {manifests}. Missing: {sorted(set(names) - set(available))}")
    if len(names) != len(set(names)):
        raise ValueError("Each evaluation dataset must be requested only once")
    if scoring:
        from vlm_grounding.evaluation.gam import EVAL_TASKS

        undeclared = set(names) - EVAL_TASKS.keys()
        if undeclared:
            raise ValueError(f"Unsupported GAM scoring datasets: {sorted(undeclared)}")
    return names


def worker_config(settings, *, saved=None, overrides=None):
    """Keep launcher fields out of GAM's strict model and resume contracts.

    On resume, reuse the saved worker file. A default invocation inherits the saved
    values, while explicitly selected recipe fields may not change the training plan.
    """
    from vlm_grounding.engine.settings import read_yaml
    from vlm_grounding.models.gam.settings import GAMTrainSettings
    from vlm_grounding.models.gam.vtg.config import online_defaults

    path = saved or settings.model.config
    # Resolved recipes saved by earlier runs may point at the former bundled preset.
    if path in ("configs/gam/model.yaml", "configs/model.yaml") and not resource_path(path).exists():
        path = None
    cfg = read_yaml(resource_path(path)) if path else online_defaults().to_dict()
    sections = ("model", "data", "training", "loss", "evaluation")
    if not isinstance(cfg, dict) or not all(isinstance(cfg.get(s), dict) for s in sections):
        raise ValueError(f"{path}: expected a GAM worker template, not a launcher recipe")

    def set_value(setting, section, key, value, default=None):
        if value is None:
            return
        if saved is not None:
            if (overrides is None or setting in overrides) and cfg[section].get(key, default) != value:
                raise ValueError(f"Cannot change {setting} when resuming a run")
            return
        cfg[section][key] = value

    set_value(
        "model.spatial_pooler_num_queries",
        "model",
        "spatial_pooler_num_queries",
        settings.model.spatial_pooler_num_queries,
    )
    if isinstance(settings, GAMTrainSettings):
        data, run = settings.data, settings.run
        for key, value in asdict(settings.optim).items():
            set_value(f"optim.{key}", "training", key, value)
        set_value("run.seed", "training", "seed", run.seed)
        set_value("run.checkpoint_seconds", "training", "checkpoint_max_seconds", run.checkpoint_seconds)
        set_value("run.save_interval", "training", "checkpoint_every", run.save_interval)
        if data.packing is False and saved is None:
            cfg["training"].pop("packing_row_tokens", None)
        set_value("data.packing", "training", "packing", data.packing, False)
        set_value("data.pack_max_tokens", "training", "packing_row_tokens", data.pack_max_tokens)
        set_value("loss.frame_bce_backend", "loss", "frame_bce_backend", settings.loss.frame_bce_backend, "gam")
    else:
        set_value("grounding.frame_bce_backend", "loss", "frame_bce_backend", settings.grounding.frame_bce_backend)
    return cfg


def save_recipe(settings, folder, stage):
    """Save the resolved launcher recipe beside the worker's original train.yaml/eval.yaml."""
    path = folder / "config" / f"{stage}_recipe.yaml"
    path.write_text(yaml.safe_dump(asdict(settings), sort_keys=False))
