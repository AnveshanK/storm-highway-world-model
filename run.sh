#!/usr/bin/env bash
# One experiment per machine. First call creates .venv and installs everything (needs internet, ~3 GB).
#
#   ./run.sh run1          STORM (as in the paper)
#   ./run.sh run2          STORM + 5-head dynamics ensemble (our ablation)
#   ./run.sh run3          STORM with a GRU instead of the Transformer
#   ./run.sh run4          DreamerV3 (dreamerv3-torch, PyTorch reimplementation)
#   ./run.sh run1 test     ~5-10 min check that everything works on this machine (deleted afterwards)
#
# Every run: highway-env, 64x64 RGB, light traffic until env step 50,000, then dense, 102k steps, seed 1.
# Options (environment variables): GPU_ID=1 to pick another GPU, PYTHON=python3.11 to pick the interpreter,
# FORCE=1 to start over when a previous run with the same name exists (runs cannot be resumed).
set -eo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
unset PYTHONPATH

RUN=$1; MODE=${2:-full}
case "$RUN" in
    run1) EXP=base;    DESC="STORM" ;;
    run2) EXP=ens;     DESC="STORM + 5-head ensemble" ;;
    run3) EXP=gru;     DESC="STORM with GRU" ;;
    run4) EXP=dreamer; DESC="DreamerV3" ;;
    *) sed -n '2,13p' "$0"; exit 1 ;;
esac
[ "$MODE" = "full" ] || [ "$MODE" = "test" ] || { echo "second argument must be 'test' or nothing"; exit 1; }

# ---------------------------------------------------------------- checks
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: NVIDIA driver missing"; exit 1; }
PY=${PYTHON:-python3}
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), sys.version' 2>/dev/null \
    || { echo "need Python >= 3.10 (found: $($PY --version 2>&1)); set PYTHON=python3.11 or similar"; exit 1; }

GPU_ID=${GPU_ID:-0}
GPU_NAME=$(nvidia-smi -i "$GPU_ID" --query-gpu=name --format=csv,noheader)
GPU_MEM=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
CC=$(nvidia-smi -i "$GPU_ID" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | tr -d ' ' || true)
DRV_CUDA=$(nvidia-smi | grep -oE "CUDA Version: [0-9]+\.[0-9]+" | grep -oE "[0-9]+\.[0-9]+" || echo 0)
echo "GPU $GPU_ID: $GPU_NAME, ${GPU_MEM} MiB, compute capability ${CC:-?}, driver supports CUDA $DRV_CUDA"

ver_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
if ver_ge "$DRV_CUDA" 12.8; then CUDA_TAG=cu128
elif [[ "$CC" == 12.* || "$GPU_NAME" == *"RTX 50"* ]]; then
    echo "This GPU (Blackwell) needs a driver that supports CUDA >= 12.8 (yours: $DRV_CUDA). Update the NVIDIA driver."; exit 1
elif ver_ge "$DRV_CUDA" 12.6; then CUDA_TAG=cu126
elif ver_ge "$DRV_CUDA" 12.4; then CUDA_TAG=cu124
else echo "NVIDIA driver too old (supports CUDA $DRV_CUDA, need >= 12.4). Update the driver."; exit 1
fi

# ---------------------------------------------------------------- venv (once)
if [ ! -f .venv/.installed ]; then
    echo "== creating .venv and installing (PyTorch $CUDA_TAG) =="
    "$PY" -m venv .venv || { echo "venv creation failed; on Ubuntu: sudo apt install python3-venv"; exit 1; }
    source .venv/bin/activate
    pip install --upgrade pip
    pip install torch torchvision --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
    pip install "gymnasium==1.4.0" "highway-env==1.12.2" yacs tensorboardX tensorboard einops tqdm colorama \
        opencv-python-headless pyyaml ruamel.yaml
    echo "$CUDA_TAG" > .venv/.installed
else
    source .venv/bin/activate
fi

export CUDA_VISIBLE_DEVICES=$GPU_ID
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
[ -n "$DISPLAY" ] || export SDL_VIDEODRIVER=offscreen   # headless: render offscreen (never 'dummy': black frames)

python - <<'EOF'
import torch
from highway_wrapper import HighwayPixelEnv
env = HighwayPixelEnv(traffic="dense"); obs, _ = env.reset(); obs, *_ = env.step(1); env.close()
assert obs.max() > 0, "highway-env renders black frames"
assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
x = torch.randn(256, 256, device="cuda"); (x @ x).sum().item()
print(f"check ok: frames render (mean pixel {obs.mean():.0f}), torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
EOF

# ---------------------------------------------------------------- run
NAME="${RUN}-${EXP}"
if [ "$MODE" = "test" ]; then NAME="test-${NAME}"; fi
mkdir -p logs runs ckpt
if [ -e "runs/$NAME" ] && [ "$MODE" = "full" ]; then
    if [ "${FORCE:-0}" = "1" ]; then
        ts=$(date +%Y%m%d-%H%M%S); mv "runs/$NAME" "runs/$NAME.old-$ts"; [ -e "ckpt/$NAME" ] && mv "ckpt/$NAME" "ckpt/$NAME.old-$ts"
    else
        echo "runs/$NAME already exists (runs cannot be resumed). Use FORCE=1 ./run.sh $RUN to start over."; exit 1
    fi
fi
rm -rf "runs/$NAME" "ckpt/$NAME"

BUF=""
if [ "$EXP" != "dreamer" ] && [ "$GPU_MEM" -lt 5500 ]; then
    BUF="-buffer_on_cpu"; echo "GPU has < 5.5 GB: replay buffer kept in RAM (same algorithm, saves ~1.2 GB GPU memory)"
fi
if [ "$EXP" = "dreamer" ] && [ "$GPU_MEM" -lt 6000 ]; then
    echo "WARNING: DreamerV3 used ~4.4 GB on a 6 GB GPU; it may run out of memory on this ${GPU_MEM} MiB GPU"
fi

if [ "$MODE" = "test" ]; then
    STORM_STEPS="-max_steps 1500 -shift_step 1300"; DREAMER_STEPS="--steps 3000 --shift_step 2800"
else
    STORM_STEPS="-shift_step 50000"; DREAMER_STEPS="--shift_step 50000"
fi

echo "== $RUN: $DESC ($MODE) -> runs/$NAME, log logs/$NAME.log, started $(date) =="
start=$(date +%s)
if [ "$EXP" = "dreamer" ]; then
    (cd dreamerv3 && python -u dreamer.py --configs highway --logdir "../runs/$NAME" --seed 1 $DREAMER_STEPS) 2>&1 | tee "logs/$NAME.log"
else
    python -u train.py -n "$NAME" -seed 1 -config_path "config_files/highway_${EXP}.yaml" -env_name highway-fast-v0 \
        -traffic light -shift_traffic dense $STORM_STEPS $BUF 2>&1 | tee "logs/$NAME.log"
fi
mins=$(( ($(date +%s) - start) / 60 ))

if [ "$MODE" = "test" ]; then
    rows=$(($(wc -l < "runs/$NAME/episodes.csv") - 1))
    echo "== TEST PASSED in ${mins} min: ${rows} episodes logged. Start the real run with: ./run.sh $RUN =="
    rm -rf "runs/$NAME" "ckpt/$NAME" "logs/$NAME.log"
    exit 0
fi

# ---------------------------------------------------------------- pack results to send back
tar czf "results_${NAME}.tar.gz" --exclude train_eps --exclude eval_eps "runs/$NAME" "logs/$NAME.log" $( [ -d "ckpt/$NAME" ] && echo "ckpt/$NAME" )
echo "== $RUN finished in $((mins/60)) h $((mins%60)) min. Send back: $ROOT/results_${NAME}.tar.gz =="
