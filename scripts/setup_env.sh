#!/usr/bin/env bash
# One-time environment setup (alternative to run.sh's automatic setup).
# usage: bash scripts/setup_env.sh            (CUDA_TAG=cu124 bash scripts/setup_env.sh for an older driver)
# uses conda if available, otherwise a venv in .venv inside the repository
set -e
CUDA_TAG=${CUDA_TAG:-cu126}
ENV_NAME=${ENV_NAME:-storm}

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if command -v conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if ! conda env list | grep -q "^${ENV_NAME} "; then
        conda create -y -n "${ENV_NAME}" python=3.11
    fi
    conda activate "${ENV_NAME}"
else
    # no conda: plain venv inside the project folder
    python3 --version
    if [ ! -d "$ROOT/.venv" ]; then
        python3 -m venv "$ROOT/.venv" || { echo "python3 -m venv failed (python3-venv missing?)"; exit 1; }
    fi
    source "$ROOT/.venv/bin/activate"
fi
unset PYTHONPATH

pip install --upgrade pip
pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
pip install "gymnasium>=1.1" highway-env yacs tensorboardX tensorboard einops tqdm colorama opencv-python-headless pyyaml ruamel.yaml

# DreamerV3 uses torch.compile, which needs a C compiler on the machine
if ! command -v gcc >/dev/null && ! command -v cc >/dev/null; then
    echo "WARNING: no C compiler found; run DreamerV3 with compilation off: set DREAMER_ARGS='--compile False' (see scripts/run_all.sh)"
fi

# headless render check (must not be all black)
cd "$ROOT"
SDL_VIDEODRIVER=offscreen python - <<'EOF'
from highway_wrapper import HighwayPixelEnv
env = HighwayPixelEnv(traffic="dense")
obs, _ = env.reset()
obs, *_ = env.step(1)
print("render check: shape", obs.shape, "mean pixel", round(float(obs.mean()), 1), "(should be ~100, not 0)")
import torch
print("torch", torch.__version__, "built for CUDA", torch.version.cuda)
EOF
echo "Setup done."
