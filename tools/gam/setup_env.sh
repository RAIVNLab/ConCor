#!/usr/bin/env bash
# Build the Python environment (Python 3.11, torch 2.8.0 + CUDA 12.8) with uv.
#   bash tools/gam/setup_env.sh [ENV_DIR]        default: ./env
# Needs: uv (https://docs.astral.sh/uv/), a CUDA compiler (nvcc) for causal-conv1d, about 8 GB of disk.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ENV="${1:-$REPO/env}"
export UV_LINK_MODE=copy
uv venv --python 3.11 "$ENV"
PY="$ENV/bin/python"
uv pip install --python "$PY" torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$PY" -r "$REPO/tools/gam/requirements.txt" nvidia-cuda-nvcc-cu12==12.8.93 setuptools wheel packaging
# causal-conv1d has no wheel for this torch build: compile it against the installed torch (about 4 minutes).
CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS=16 uv pip install --python "$PY" --no-deps --no-build-isolation \
    --no-binary causal-conv1d "causal-conv1d==1.6.2.post1"
uv pip install --python "$PY" --no-deps --no-build-isolation -e "$REPO"
"$PY" - <<'PYEOF'
import torch, transformers, fla, tilelang, decord, av, numpy, triton
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpus", torch.cuda.device_count())
print("transformers", transformers.__version__, "fla", fla.__version__, "tilelang", tilelang.__version__, "triton", triton.__version__)
print("decord", decord.__version__, "av", av.__version__, "numpy", numpy.__version__)
PYEOF
echo "Environment ready: $ENV"
