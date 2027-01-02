"""Helpers shared by the launchers in this folder: paths, data checks, child processes."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from vlm_grounding.data.gam.manifest import manifest_dir
from vlm_grounding.engine.resources import ROOT


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def ensure_manifest(paths_file, paths, name, scopes):
    """Build missing manifest scopes and return the manifest directory."""
    folder = manifest_dir(paths, name)
    missing = [scope for scope in scopes if not (folder / f'{scope}.objects.jsonl').is_file()]
    if missing:
        print(f'Manifest {name}: preparing {missing} (python -m vlm_grounding.tools.gam.prepare_data)', flush=True)
        subprocess.run([sys.executable, '-m', 'vlm_grounding.tools.gam.prepare_data', '--paths', str(paths_file),
                        '--name', name, '--scopes', *missing], check=True)
    return folder


def memory_sample():
    from vlm_grounding.models.gam.vtg.membudget import CgroupMemory, host_memory_usage
    memory = CgroupMemory()
    sample = memory.sample()
    current, working, limit = host_memory_usage(sample)
    return {'timestamp': time.time(), 'host_current_gib': current / 2**30, 'host_working_gib': working / 2**30,
            'limit_gib': limit / 2**30, 'events': sample.get('events', {}), 'cgroup_version': memory.version}


def child_env():
    from huggingface_hub.constants import HF_HUB_CACHE

    env = os.environ.copy()
    # Give all workers the same resolved cache and kernel locations.
    env["HF_HUB_CACHE"] = str(Path(HF_HUB_CACHE).expanduser().resolve())
    if env.get("VTG_FA3_KERNEL_DIR"):
        env["VTG_FA3_KERNEL_DIR"] = str(Path(env["VTG_FA3_KERNEL_DIR"]).expanduser().resolve())
    # Use the same vlm_grounding package for the launcher and its workers.
    env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT), env.get('PYTHONPATH'))))
    env.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VTG_BROADCAST_MASK="1",
        VTG_EFFICIENT_SDPA="1",
        MAX_JOBS="4",
        TORCHINDUCTOR_COMPILE_THREADS="2",
        NCCL_DEBUG="WARN",
        NUMPY_MADVISE_HUGEPAGE="0",
    )
    return env


def decode_threads(requested, gpus):
    if requested:
        return requested
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    limit = Path("/sys/fs/cgroup/cpu.max")
    if limit.is_file():
        quota, period = limit.read_text().split()
        if quota != "max":
            count = min(count, int(quota) / int(period))
    return int(max(2, min(16, (count - 2 * gpus) // gpus)))


def run_child(command, folder, stage, env, guard):
    """Run one stage in its own process group; log to <folder>/logs/<stage>.log; stop it if the host
    memory guard is reached or this launcher is interrupted."""
    log = folder / 'logs' / f'{stage}.log'
    log.parent.mkdir(exist_ok=True)
    print(f'{stage}: ' + ' '.join(map(str, command)), flush=True)
    child = None

    def stop():
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()

    def interrupted(sig, frame):
        stop()
        write(folder / 'status.json', {'stage': 'stopped', 'signal': sig})
        raise SystemExit(128 + sig)

    old = {sig: signal.signal(sig, interrupted) for sig in [signal.SIGTERM, signal.SIGINT]}
    before = memory_sample()['events']
    started = time.time()
    try:
        with log.open('a') as stream:
            child = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        write(folder / 'status.json', {'stage': stage, 'pid': child.pid, 'started_at': started, 'command': command})
        with (folder / 'logs' / f'{stage}_resources.jsonl').open('a') as samples:
            while child.poll() is None:
                row = memory_sample()
                try:
                    output = subprocess.check_output(
                        ['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu,power.draw',
                         '--format=csv,noheader,nounits'], text=True, timeout=5)
                    row['gpus'] = [line.strip() for line in output.splitlines()]
                except (OSError, subprocess.SubprocessError):
                    row['gpus'] = None
                samples.write(json.dumps(row) + '\n')
                samples.flush()
                write(folder / 'health.json', row)
                if row['host_working_gib'] > guard or row['events'].get('oom_kill', 0) > before.get('oom_kill', 0):
                    raise RuntimeError("Host-memory guard reached; stopping only this launcher's process group")
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        if child.returncode:
            raise RuntimeError(f'{stage} failed ({child.returncode}); see {log}')
        write(folder / 'logs' / f'{stage}_complete.json',
              {'exit_code': 0, 'elapsed_seconds': time.time() - started, 'command': command})
    except BaseException as error:
        stop()
        if not isinstance(error, SystemExit):
            write(folder / 'status.json', {'stage': 'failed', 'error': repr(error), 'log': str(log)})
        raise
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def load_gam_checkpoint(checkpoint):
    """Read an existing GAM .pt on CPU, including its NumPy RNG state."""
    import numpy as np
    import torch

    # The training checkpoint also stores NumPy's RNG state.
    with torch.serialization.safe_globals(
        [
            np.ndarray,
            np.dtype,
            type(np.dtype(np.uint32)),
            (np.core.multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
            np.core.multiarray._reconstruct,
        ]
    ):
        return torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
