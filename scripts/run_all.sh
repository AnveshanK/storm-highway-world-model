#!/usr/bin/env bash
# Runs every experiment in parallel on the available GPU(s).
# Each run: 50k steps light traffic, then dense traffic, 102k steps total (paper budget).
#
#   bash scripts/run_all.sh                                  # all runs, shared over the visible GPUs
#   CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_all.sh         # spread over 2 GPUs
#   BENCH=1 bash scripts/run_all.sh                          # ~15 min speed test of the same set, prints the ETA per run
#   EXPERIMENTS="base ens" SEEDS="1 2" bash scripts/run_all.sh   # subset
#   DREAMER_ARGS="--compile False" bash scripts/run_all.sh   # if torch.compile fails (no C compiler)
#
# experiments: base = STORM, ens = STORM + 5-head ensemble (ablation), gru = STORM with a GRU,
#              dreamer = DreamerV3 (dreamerv3-torch, PyTorch reimplementation) on the same env
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate          # venv made by setup_env.sh
elif command -v conda >/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "${ENV_NAME:-storm}"
else
    source ../.venv/bin/activate       # venv one level up
fi
unset PYTHONPATH
export SDL_VIDEODRIVER=offscreen
export OMP_NUM_THREADS=2  # many processes share the CPU

RUN_GROUPS=${EXPERIMENTS:-"base ens gru dreamer"}  # (not GROUPS: that is a reserved bash variable)
SEEDS=${SEEDS:-"1 2 3"}
BENCH=${BENCH:-0}
BENCH_STEPS=50000   # never reached; the benchmark is stopped after BENCH_WAIT seconds
BENCH_WAIT=${BENCH_WAIT:-600}     # warm-up allowance before measuring
BENCH_WINDOW=${BENCH_WINDOW:-300} # measuring window
TAG=${TAG:-light2dense}

# GPUs to use
IFS=',' read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
echo "GPUs in this job: ${GPUS[*]}"
mkdir -p logs

pids=(); names=(); i=0
for g in $RUN_GROUPS; do
    for s in $SEEDS; do
        gpu=${GPUS[$((i % ${#GPUS[@]}))]}
        if [ "$BENCH" = "1" ]; then
            name="bench-${g}-seed${s}"; extra="-max_steps ${BENCH_STEPS} -shift_step 1500"
        else
            name="${g}-${TAG}-seed${s}"; extra="-shift_step 50000"
        fi
        if [ "$g" = "dreamer" ]; then
            if [ "$BENCH" = "1" ]; then dextra="--steps ${BENCH_STEPS} --shift_step 1500"; else dextra="--shift_step 50000"; fi
            (cd dreamerv3 && CUDA_VISIBLE_DEVICES=$gpu python -u dreamer.py --configs highway \
                --logdir "../runs/${name}" --seed "$s" $dextra ${DREAMER_ARGS:-} > "../logs/${name}.log" 2>&1) &
        else
            CUDA_VISIBLE_DEVICES=$gpu python -u train.py -n "$name" -seed "$s" \
                -config_path "config_files/highway_${g}.yaml" -env_name highway-fast-v0 \
                -traffic light -shift_traffic dense $extra > "logs/${name}.log" 2>&1 &
        fi
        pids+=($!); names+=("$name"); i=$((i+1))
        echo "started $name on GPU $gpu (pid $!)"
    done
done

if [ "$BENCH" = "1" ]; then
    # measure training speed while all runs share the GPU(s):
    # let warm-up / prefill / compilation finish, then time the training phase from each run's episode log
    sleep "$BENCH_WAIT"
    python - "$BENCH_WINDOW" "${names[@]}" <<'EOF'
import sys, time
window, names = int(sys.argv[1]), sys.argv[2:]
def env_step(n):
    try:
        rows = open(f"runs/{n}/episodes.csv").read().strip().splitlines()[1:]
        return int(rows[-1].split(",")[0]) if rows else 0
    except FileNotFoundError:
        return 0
start = {n: env_step(n) for n in names}; t0 = time.time()
time.sleep(window)
dt = time.time() - t0
print(f"== training speed with {len(names)} runs in parallel (measured over {dt:.0f}s) ==")
rates = {}
for n in names:
    r = (env_step(n) - start[n]) / dt; rates[n] = r
    print(f"{n:28s} {r:5.2f} steps/s  -> 102k steps in ~{102000/max(r,1e-6)/3600:5.1f} h")
slow = min(rates, key=rates.get)
print(f"ETA for the whole job (slowest run, {slow}): ~{102000/max(rates[slow],1e-6)/3600:.1f} h")
EOF
    for p in "${pids[@]}"; do pkill -TERM -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done  # DreamerV3 runs inside a subshell
    wait
    rm -rf runs/bench-* ckpt/bench-*
    exit 0
fi

wait
echo "all runs finished"
