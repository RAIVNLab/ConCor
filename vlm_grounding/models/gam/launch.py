"""Prepare GAM manifests on rank zero and launch through Python or an existing torchrun job."""

from __future__ import annotations

import json
import os
import socket
import sys
import time
from datetime import timedelta
from pathlib import Path

import yaml

from vlm_grounding.data.gam.manifest import check_scope, load_paths, localize_mapping, manifest_dir, scope_files
from vlm_grounding.evaluation.gam import EVAL_SCOPES, write_gam_summary
from vlm_grounding.models.gam.common import (
    child_env,
    decode_threads,
    ensure_manifest,
    memory_sample,
    run_child,
    write,
)
from vlm_grounding.models.gam.recipe import eval_datasets, paths_file, run_folder, save_recipe, worker_config
from vlm_grounding.models.gam.vtg.config import load_config, omit_execution_defaults

# Default visual and text tokens per forward/backward pass, by GPU memory in GiB.
DEFAULT_TOKEN_BUDGET = {80: 384000, 48: 216000, 40: 176000}


def train(settings, args):
    return launch_gam(settings, args, _prepare_train)


def evaluate(settings, args):
    return launch_gam(settings, args, _prepare_eval)


def score_gam(folder, output, checkpoint, names, env, guard, *, suffix=""):
    """Run both GAM scorers once on the merged files, then write the shared report."""
    fixed = [sys.executable, "-m", "vlm_grounding.evaluation.gam.score", "--input", str(output), "--datasets", *names]
    paper = [
        sys.executable, "-m", "vlm_grounding.evaluation.gam.score_paper", "--run", str(folder), "--results", str(output)
    ]
    run_child(fixed, folder, f"score{suffix}", env, guard)
    run_child(paper, folder, f"score_paper{suffix}", env, guard)
    write_gam_summary(output, checkpoint)


def torchrun_size(run):
    """Single-node GAM splits its eight logical units among one, two, four or eight ranks."""
    if "LOCAL_RANK" not in os.environ:
        return None
    world = int(os.environ.get("WORLD_SIZE", "0"))
    if world not in (1, 2, 4, 8) or int(os.environ.get("LOCAL_WORLD_SIZE", "0")) != world:
        raise ValueError("GAM requires a single torchrun node with 1, 2, 4 or 8 ranks")
    if run.gpus is not None and run.gpus != world:
        raise ValueError(f"run.gpus={run.gpus} conflicts with torchrun WORLD_SIZE={world}")
    return world


def _worker(context, operation, argv):
    if operation == "train":
        from vlm_grounding.models.gam.train_online import main
    elif operation == "evaluate":
        from vlm_grounding.models.gam.evaluate_online import main
    else:
        raise ValueError(f"Unknown GAM worker {operation!r}")
    main(argv, context=context)


def launch_gam(settings, args, prepare):
    """Only rank 0 prepares manifests, owns the run directory and invokes the scorers.

    Plain Python keeps the existing monitored subprocess. Under torchrun, rank 0 sends
    the prepared arguments to existing workers. No rank starts another torchrun job.
    """
    world = torchrun_size(settings.run)
    if world is None:

        def spawn(operation, argv, folder, stage, env, guard, gpus):
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                f"--nproc_per_node={gpus}",
                "--module",
                f"vlm_grounding.models.gam.{operation}_online",
                *argv,
            ]
            run_child(command, folder, stage, env, guard)

        return prepare(settings, args, spawn)

    os.environ.update(child_env())
    import torch.distributed as dist

    from vlm_grounding.engine.distributed import init_distributed, shutdown_distributed

    settings.run.gpus = world
    training = getattr(args, "mode", None) in ("train", "train-eval")
    context = init_distributed(backend="nccl" if training else "gloo")
    try:
        # Planning and scoring may take minutes. Keep waiting ranks off the GPU.
        group = dist.new_group(backend="gloo", timeout=timedelta(hours=6)) if context.is_distributed else None

        def broadcast(request):
            payload = [request]
            if context.is_distributed:
                dist.broadcast_object_list(payload, src=0, group=group)
            return payload[0]

        if not context.is_main:
            while (request := broadcast(None)) is not None:
                _worker(context, *request)
            return

        workers_running = False

        def run(operation, argv, folder, stage, env, guard, gpus):
            nonlocal workers_running
            workers_running = True
            broadcast((operation, argv))
            _worker(context, operation, argv)
            workers_running = False

        try:
            prepare(settings, args, run)
        finally:
            # Release idle ranks even when preflight or scoring failed. During a failed
            # collective let torchrun tear down the job instead of issuing another one.
            if not workers_running:
                broadcast(None)
    finally:
        shutdown_distributed(context)


def _check_runtime(run, paths):
    import torch

    visible = torch.cuda.device_count()
    gpus = run.gpus or visible
    if gpus not in (1, 2, 4, 8) or gpus > visible:
        raise ValueError(f"Use 1, 2, 4 or 8 GPUs (requested {gpus}, visible {visible})")
    model = json.loads((Path(paths["pretrained_model"]) / "config.json").read_text())
    if model["text_config"]["hidden_size"] != 1024:
        raise ValueError("GAM requires the Qwen3.5-0.8B backbone")
    return gpus


def _write_config(cfg, stage, name, folder, paths, specs, checked, *, train=None):
    """Write the same checkpoint-compatible worker config for both launch modes."""
    for sub in ("config", "reports", "results", "logs"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    directory = folder / "config"
    # The released worker schema requires this directory even for online video decoding.
    stub = directory / "online_stub_cache"
    (stub / "_manifests").mkdir(parents=True, exist_ok=True)

    def local(scope, annotations, mapping):
        index = localize_mapping(annotations, mapping, directory / "mappings" / scope, checked[scope])
        return {"annotations": annotations, "mapping": index}

    manifest = {
        scope: {**spec, **local(scope, spec["annotations"], spec["mapping"])}
        for scope, spec in specs.items()
    }
    # The worker schema requires both paths, even for a training-only or evaluation-only job.
    if train is not None:
        (folder / "runs").mkdir(exist_ok=True)
        training = local("train", *train)
    else:
        training = next(iter(manifest.values()))
    validation = next(iter(manifest.values()), training)
    cfg["experiment_name"] = name
    cfg["model"]["pretrained_path"] = paths["pretrained_model"]
    cfg["training"]["output_dir"] = str(folder / "runs")
    cfg["data"].update(
        dataset_root=paths["data_root"],
        spatial_cache_root=str(stub),
        train_annotations=training["annotations"],
        spatial_cache_mapping_train=training["mapping"],
        val_annotations=validation["annotations"],
        spatial_cache_mapping_val=validation["mapping"],
    )
    config = directory / f"{stage}.yaml"
    config.write_text(yaml.safe_dump(omit_execution_defaults(cfg), sort_keys=False))
    load_config(config)
    write(directory / "evaluation_manifest.json", manifest)
    write(folder / "reports/data_checked.json", checked)
    return config


def _prepare_train(settings, args, run_worker):
    run, data = settings.run, settings.data
    if run.smoke_steps is not None and args.mode not in ("train", "train-eval"):
        raise ValueError("run.smoke_steps is only valid with training")
    location = paths_file(data)
    paths = load_paths(location)
    manifests = ensure_manifest(location, paths, data.manifest, ['train'])
    if args.mode in ('eval', 'train-eval') and (args.datasets or not any(
            p.name != 'train.objects.jsonl' for p in manifests.glob('*.objects.jsonl'))):
        ensure_manifest(location, paths, data.manifest, args.datasets or EVAL_SCOPES)
    folder = run_folder(settings, paths)
    train_ann, train_map, train_objects = scope_files(paths, manifests, 'train')
    specs, names = {}, []
    if args.mode != 'train':
        names = eval_datasets(manifests, args.datasets, scoring=args.mode != 'check' and not args.eval_smoke_limit,
                              allow_empty=args.mode == 'check')
        for name in names:
            annotations, mapping, objects = scope_files(paths, manifests, name)
            specs[name] = {'annotations': annotations, 'mapping': mapping, 'online_objects': objects}
    checked = {'train': check_scope(train_ann, train_map, train_objects, args.mode == 'check')}
    for name, spec in specs.items():
        checked[name] = check_scope(spec['annotations'], spec['mapping'], spec['online_objects'], args.mode == 'check')
    if args.mode == 'check':
        print(json.dumps({'passed': True, 'data': checked, 'note': 'Read-only check without model or GPU.'}, indent=2))
        return

    import torch

    gpus = _check_runtime(run, paths)
    if run.offload_optimizer and gpus != 1:
        raise ValueError('--offload-optimizer is a single-GPU option')
    gpu_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    owner_id = None
    if args.mode in ('train', 'train-eval') and run.auto_resume:
        # One job per run folder; a job with more GPUs takes the run over cleanly (run_ownership.py).
        from vlm_grounding.models.gam.run_ownership import claim
        owner_id = os.environ.get('GAM_JOB_ID') or f'{socket.gethostname()}-{os.getpid()}'
        if claim(folder / 'runs', owner_id, gpus, log=lambda m: print(f'[ownership] {m}', flush=True)) == 'yield':
            print(f'Another job is starting or training in {folder}. This launcher will exit.', flush=True)
            return
    resume = run.resume
    if run.auto_resume and not resume and (folder / 'runs/checkpoint_last.pt').exists():
        resume = str((folder / 'runs/checkpoint_last.pt').resolve())
    resuming = bool(resume)
    if args.mode == 'eval':
        cfg = yaml.safe_load((folder / 'config/train.yaml').read_text())
    else:
        cfg = worker_config(settings, saved=folder / 'config/train.yaml' if resuming else None,
                            overrides=None if args.explicit_config else args.overrides)
    token_budget = data.token_budget
    if resuming and (folder / 'config/launch.json').exists():
        recorded = json.loads((folder / 'config/launch.json').read_text())['token_budget']
        assert data.token_budget in (None, recorded), 'A resumed run keeps its token budget'
        token_budget = recorded
    if token_budget is None:
        budgets = sorted(DEFAULT_TOKEN_BUDGET.items(), reverse=True)
        token_budget = next((v for g, v in budgets if gpu_gib >= g * .93), None)
        assert token_budget, f'No default token budget for a {gpu_gib:.0f} GiB GPU; pass --token-budget'
    assert cfg['training']['batch_size'] == 16 and cfg['training']['gradient_accumulation_steps'] == 1, \
        'The recipe is four logical batches of 16 (64 queries per update)'
    assert cfg['training']['epochs'] >= 1 and int(cfg['training']['epochs']) == cfg['training']['epochs']
    if run.smoke_steps:
        assert run.smoke_steps < ((checked['train']['records'] + 63) // 64) * int(cfg['training']['epochs']), \
            'Smoke steps must stop before the full training plan completes'
    if args.mode != 'eval' and not resuming:
        folder.mkdir(parents=True, exist_ok=bool(run.auto_resume))
    cfg['training']['max_batch_tokens'] = token_budget  # recorded in the config and the resume contract
    memory = memory_sample()
    guard = min(run.host_guard_gib, memory['limit_gib'] * .95)
    available_gib = (guard - memory['host_working_gib'] - 64) / gpus
    prefetch_gib = max(2., min(data.prefetch_gib, memory['limit_gib'] * .25 / gpus, available_gib))
    threads = decode_threads(data.decode_threads, gpus)
    stage = "eval" if args.mode == "eval" else "train"
    config = _write_config(cfg, stage, run.name, folder, paths, specs, checked, train=(train_ann, train_map))
    if args.mode != 'eval':
        if not resuming:
            save_recipe(settings, folder, 'train')
        write(folder / 'config/launch.json', {
            'token_budget': token_budget, 'gpus': gpus, 'gpu_gib': gpu_gib, 'manifest': data.manifest,
            'decode_threads': threads, 'prefetch_gib': prefetch_gib, 'argv': sys.argv,
        })
    env = child_env()
    common = ['--config', str(config), '--cuda-memory-fraction', str(run.cuda_memory_fraction),
              '--decode-threads', str(threads), '--vision-chunk-frames', str(data.vision_chunk_frames)]
    eval_attention = args.eval_attention
    if args.mode in ['train', 'train-eval']:
        from vlm_grounding.models.gam.vtg.flash_backend import training_attention

        attention = training_attention(settings.model.attn_implementation, range(gpus))
        if eval_attention == 'auto':
            eval_attention = attention  # Explicit --attention auto shares the resolved backend.
        command = [*common, '--attention', attention, '--online-objects', train_objects, '--microbatch', '16',
                   '--token-budget', str(token_budget), '--host-guard-gib', str(guard), '--group-by-object',
                   '--prefetch-gib', str(prefetch_gib)]
        if resume:
            command += ['--resume', str(Path(resume).resolve())]
        if run.offload_optimizer:
            command += ['--offload-optimizer']
        if owner_id:
            command += ['--owner-id', owner_id]
        if run.smoke_steps:
            command += ['--max-steps', str(run.smoke_steps)]
        if run.smoke_order == 'longest':
            command += ['--stress']
        if run.smoke_order == 'activation':
            command += ['--stress-activation']
        if run.log_interval:
            command += ['--log-every', str(run.log_interval)]
        run_worker('train', command, folder, 'training', env, guard, gpus)
        state = json.loads((folder / 'runs/status.json').read_text())
        if state.get('status') == 'stopped_safely' and str(state.get('reason', '')).startswith('handed over'):
            write(folder / 'status.json', {
                'stage': 'handed_over', 'step': state.get('step'), 'reason': state['reason'],
            })
            print(f"Run {state['reason']} after step {state.get('step')}; this job is done.", flush=True)
            return
        summary = json.loads((folder / 'runs/training_summary.json').read_text())
        assert summary['status'] == ('smoke_complete' if run.smoke_steps else 'complete'), summary
        if run.smoke_steps and args.mode == 'train':
            write(folder / 'status.json', {'stage': 'smoke_complete', 'steps': summary['step']})
            return
    if args.mode in ['eval', 'train-eval']:
        if args.eval_checkpoint or run.smoke_steps:
            custom = Path(args.eval_checkpoint) if args.eval_checkpoint else folder / 'runs/checkpoint_smoke.pt'
            jobs = [('custom', custom)]
        else:
            jobs = [(f'epoch{e}', folder / f'runs/checkpoint_epoch{e}.pt')
                    for e in (args.eval_epochs or range(1, int(cfg['training']['epochs']) + 1))]
        for tag, checkpoint in jobs:
            assert checkpoint.is_file(), checkpoint
            output = folder / f'results/{tag}'
            command = [*common, '--attention', eval_attention, '--checkpoint', str(checkpoint), '--output', str(output),
                       '--data-manifest', str(folder / 'config/evaluation_manifest.json'), '--microbatch', '16',
                       '--token-budget', str(args.eval_token_budget), '--datasets', *names]
            if args.eval_smoke_limit:
                command += ['--smoke-limit', str(args.eval_smoke_limit)]
            run_worker('evaluate', command, folder, f'eval_{tag}', env, guard, gpus)
            if not args.eval_smoke_limit:
                score_gam(folder, output, checkpoint, names, env, guard, suffix=f'_{tag}')
    write(folder / 'status.json', {'stage': 'complete', 'mode': args.mode, 'completed_at': time.time()})
    print(f'Finished: {folder}', flush=True)


def _prepare_eval(settings, args, run_worker):
    run, data = settings.run, settings.data
    checkpoint = Path(settings.model.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing GAM checkpoint: {checkpoint}")
    location = paths_file(data)
    paths = load_paths(location)
    manifests = manifest_dir(paths, data.manifest)
    if settings.grounding.datasets or not any(manifests.glob('*.objects.jsonl')):
        ensure_manifest(location, paths, data.manifest, settings.grounding.datasets or EVAL_SCOPES)
    folder = run_folder(settings, paths)
    names = eval_datasets(manifests, settings.grounding.datasets)
    specs, checked = {}, {}
    for name in names:
        annotations, mapping, objects = scope_files(paths, manifests, name)
        specs[name] = {'annotations': annotations, 'mapping': mapping, 'online_objects': objects}
        checked[name] = check_scope(annotations, mapping, objects, True)

    gpus = _check_runtime(run, paths)
    config = _write_config(worker_config(settings), "eval", run.name, folder, paths, specs, checked)
    save_recipe(settings, folder, 'eval')
    write(folder / 'config/launch_eval.json', {'checkpoint': str(checkpoint), 'gpus': gpus, 'manifest': data.manifest,
                                               'eval_token_budget': data.token_budget, 'argv': sys.argv})
    guard = min(run.host_guard_gib, memory_sample()['limit_gib'] * .95)
    env = child_env()
    output = folder / ('results_smoke' if run.smoke_limit else 'results')
    command = ['--config', str(config), '--cuda-memory-fraction', str(run.cuda_memory_fraction),
               '--decode-threads', str(decode_threads(data.decode_threads, gpus)),
               '--vision-chunk-frames', str(data.vision_chunk_frames),
               '--attention', settings.model.attn_implementation,
               '--checkpoint', str(checkpoint), '--output', str(output),
               '--data-manifest', str(folder / 'config/evaluation_manifest.json'), '--microbatch', '16',
               '--token-budget', str(data.token_budget), '--datasets', *names,
               '--prefetch-gib', str(data.prefetch_gib), '--prefetch-batches', str(data.prefetch_batches)]
    command += args.extra
    if run.smoke_limit:
        command += ['--smoke-limit', str(run.smoke_limit)]
    run_worker('evaluate', command, folder, 'eval_smoke' if run.smoke_limit else 'eval', env, guard, gpus)
    if not run.smoke_limit:
        score_gam(folder, output, checkpoint, names, env, guard)
        print((folder / 'logs/score_paper.log').read_text().rstrip().rsplit('\n\n', 1)[-1])
    write(folder / 'status.json', {'stage': 'complete', 'mode': 'eval', 'checkpoint': str(checkpoint)})
    print(f'Finished: {folder}', flush=True)
