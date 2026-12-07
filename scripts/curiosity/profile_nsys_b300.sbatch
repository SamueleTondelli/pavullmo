#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-nsys
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:b300:1
#SBATCH --time=00:20:00
#SBATCH --output=slurm-nsys-%j.out

# Submit 1-GPU Nsight Systems trace from ~/pavullmo:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/nsys-bs16-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
#
# Submit 1-GPU trace at a larger batch size (e.g. BATCH_SIZE=64):
#   sbatch --export=ALL,BATCH_SIZE=64 -o "$HOME/logs/slurm/nsys-bs64-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
#
# Submit 4-GPU DDP trace (auto-detects 4 GPUs; leaves 4 GPUs free on a shared node):
#   sbatch --gres=gpu:b300:4 --cpus-per-task=32 --export=ALL,BATCH_SIZE=64 \
#     -o "$HOME/logs/slurm/nsys-ddp4-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
#
# Submit 8-GPU full-node DDP trace (when the whole node is free):
#   sbatch --gres=gpu:b300:8 --cpus-per-task=64 --export=ALL,BATCH_SIZE=64 \
#     -o "$HOME/logs/slurm/nsys-ddp8-%j.out" scripts/curiosity/profile_nsys_b300.sbatch

set -euo pipefail

if [[ -n "${REPO_DIR:-}" && -f "$REPO_DIR/scripts/curiosity/common.sh" ]]; then
    :
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$SLURM_SUBMIT_DIR"
elif [[ -f "$PWD/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$PWD"
elif [[ -f "$HOME/pavullmo/scripts/curiosity/common.sh" ]]; then
    REPO_DIR="$HOME/pavullmo"
else
    echo "ERROR: Could not locate pavullmo repository." >&2
    exit 1
fi
export REPO_DIR

# shellcheck disable=SC1091
source "$REPO_DIR/scripts/curiosity/common.sh"
require_compute_node
resolve_team_dir
setup_job_scratch
configure_b300_triton

if type module >/dev/null 2>&1; then
    module load nsight-systems/2026.4.1 2>/dev/null || module load nsight-systems 2>/dev/null || true
fi
if ! command -v nsys >/dev/null 2>&1; then
    echo "ERROR: 'nsys' not found in PATH after loading nsight-systems module." >&2
    exit 1
fi

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$PYTHON_BIN" || ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: Python/torchrun environment missing under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
    exit 1
fi

CONFIG="${CONFIG:-curiosity_300m_smoke_config}"
TRAIN_DATASET="${TRAIN_DATASET:-fw2hq_smoke_train}"
VAL_DATASET="${VAL_DATASET:-fw2hq_smoke_val}"
BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
ALLOCATED_GPUS="$(detect_allocated_gpus)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$ALLOCATED_GPUS}"
PROFILE_STEPS="${PROFILE_STEPS:-16}"
PROFILE_START_STEP="${PROFILE_START_STEP:-11}"
PROFILE_STOP_STEP="${PROFILE_STOP_STEP:-15}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
COMPILE_MODEL="${COMPILE_MODEL:-true}"
NSYS_TRACE="${NSYS_TRACE:-cuda,nvtx,osrt}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE BATCH_SIZE GRAD_ACCUM_STEPS PROFILE_STEPS PROFILE_START_STEP PROFILE_STOP_STEP OMP_NUM_THREADS; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
if [[ ! "$WARMUP_STEPS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: WARMUP_STEPS ($WARMUP_STEPS) must be a non-negative integer." >&2
    exit 2
fi
if [[ "$COMPILE_MODEL" != "true" && "$COMPILE_MODEL" != "false" ]]; then
    echo "ERROR: COMPILE_MODEL ($COMPILE_MODEL) must be 'true' or 'false'." >&2
    exit 2
fi
if (( NPROC_PER_NODE < 1 || NPROC_PER_NODE > ALLOCATED_GPUS )); then
    echo "ERROR: NPROC_PER_NODE ($NPROC_PER_NODE) must be within 1..$ALLOCATED_GPUS allocated GPUs." >&2
    exit 2
fi
if (( WARMUP_STEPS >= PROFILE_STEPS )); then
    echo "ERROR: WARMUP_STEPS ($WARMUP_STEPS) must be < PROFILE_STEPS ($PROFILE_STEPS)." >&2
    exit 2
fi
if (( PROFILE_START_STEP < 1 || PROFILE_STOP_STEP < PROFILE_START_STEP || PROFILE_STOP_STEP > PROFILE_STEPS )); then
    echo "ERROR: Expected 1 <= PROFILE_START_STEP ($PROFILE_START_STEP) <= PROFILE_STOP_STEP ($PROFILE_STOP_STEP) <= PROFILE_STEPS ($PROFILE_STEPS)." >&2
    exit 2
fi

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NSYS_TMPDIR="$TMPDIR"
export PAVULLMO_NVTX=1
export PAVULLMO_PROFILE_START_STEP="$PROFILE_START_STEP"
export PAVULLMO_PROFILE_STOP_STEP="$PROFILE_STOP_STEP"

if [[ "$NPROC_PER_NODE" -eq 1 ]]; then
    STRATEGY="${DISTRIBUTED_STRATEGY:-none}"
    LAUNCHER=("$PYTHON_BIN" "$REPO_DIR/src/pavullmo/pretrain.py")
else
    STRATEGY="${DISTRIBUTED_STRATEGY:-ddp}"
    LAUNCHER=("$TORCHRUN_BIN" --standalone "--nproc_per_node=$NPROC_PER_NODE" "$REPO_DIR/src/pavullmo/pretrain.py")
fi
if [[ "$STRATEGY" != "none" && "$STRATEGY" != "ddp" ]]; then
    echo "ERROR: DISTRIBUTED_STRATEGY ($STRATEGY) must be 'none' or 'ddp'." >&2
    exit 2
fi

toml_quote() {
    local val="$1"
    if [[ "$val" == *$'\n'* || "$val" == *$'\r'* ]]; then
        echo "ERROR: Override value cannot contain newlines." >&2
        exit 2
    fi
    val="${val//\\/\\\\}"
    val="${val//\"/\\\"}"
    printf '"%s"' "$val"
}

RUN_TAG="${RUN_TAG:-nsys_300m_ngpu${NPROC_PER_NODE}_bs${BATCH_SIZE}_job${SLURM_JOB_ID:-local}}"
PROFILE_RUN_OUTPUT="$JOB_SCRATCH/profile_runs"
PROFILE_RUNS_CSV="$PROFILE_RUN_OUTPUT/profile_internal_runs.csv"
NSYS_SCRATCH_DIR="$JOB_SCRATCH/nsys_out"
NSYS_SCRATCH_PREFIX="$NSYS_SCRATCH_DIR/$RUN_TAG"
NSYS_OUT_DIR="$CURIOSITY_TEAM_DIR/results/profiles"

mkdir -p "$PROFILE_RUN_OUTPUT" "$NSYS_SCRATCH_DIR" "$NSYS_OUT_DIR"

OVERRIDE_ARGS=(
    --override "name=$(toml_quote "$RUN_TAG")"
    --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
    --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
    --override "runtime.dataset_dir=$(toml_quote "${CURIOSITY_TEAM_DIR}/datasets/tokens")"
    --override "runtime.output_dir=$(toml_quote "${PROFILE_RUN_OUTPUT}")"
    --override "runtime.runs_csv=$(toml_quote "${PROFILE_RUNS_CSV}")"
    --override "training.batch_size=${BATCH_SIZE}"
    --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
    --override "training.max_steps=${PROFILE_STEPS}"
    --override "optimizer.schedule.warmup_steps=${WARMUP_STEPS}"
    --override "checkpoint.interval_steps=0"
    --override "checkpoint.save_training_state=false"
    --override "evaluation.interval_steps=${PROFILE_STEPS}"
    --override "evaluation.steps=4"
    --override "logging.diagnostics_interval=${PROFILE_STEPS}"
    --override "logging.throughput_interval_steps=5"
    --override "runtime.compile_model=${COMPILE_MODEL}"
    --override "distributed.strategy=$(toml_quote "$STRATEGY")"
)

echo "=== CURIOSITY NSIGHT SYSTEMS PROFILING ==="
echo "Host:              $(hostname -s)"
echo "nsys:              $(nsys --version | head -n 1)"
echo "Config:            $CONFIG"
echo "GPUs (nproc):      $NPROC_PER_NODE (strategy=$STRATEGY)"
echo "Batch size:        $BATCH_SIZE (grad_accum=$GRAD_ACCUM_STEPS)"
echo "Profile steps:     $PROFILE_START_STEP..$PROFILE_STOP_STEP of $PROFILE_STEPS (warmup=$WARMUP_STEPS)"
echo "Trace:             $NSYS_TRACE (PAVULLMO_NVTX=1)"
echo "TRITON_PTXAS_PATH: ${TRITON_PTXAS_PATH:-<bundled>}"
nvidia-smi -L

nsys profile \
    --trace="$NSYS_TRACE" \
    --capture-range=cudaProfilerApi \
    --capture-range-end=stop \
    --sample=none \
    --cpuctxsw=none \
    --force-overwrite=true \
    --output="$NSYS_SCRATCH_PREFIX" \
    "${LAUNCHER[@]}" --config "$CONFIG" "${OVERRIDE_ARGS[@]}"

REP_PATH="${NSYS_SCRATCH_PREFIX}.nsys-rep"
if [[ ! -f "$REP_PATH" ]]; then
    echo "ERROR: Expected Nsight Systems report missing: $REP_PATH" >&2
    exit 1
fi

DEST_REP="$NSYS_OUT_DIR/${RUN_TAG}.nsys-rep"
DEST_STATS="$NSYS_OUT_DIR/${RUN_TAG}_stats.txt"
cp -f "$REP_PATH" "$DEST_REP"

echo "=== NSIGHT SYSTEMS SUMMARY ($DEST_REP) ==="
nsys stats --force-export=true \
    --report nvtx_sum \
    --report nvtx_gpu_proj_sum \
    --report cuda_gpu_kern_sum \
    --report cuda_gpu_mem_time_sum \
    --report cuda_api_sum \
    --format table \
    "$REP_PATH" | tee "$DEST_STATS"

ls -lh "$DEST_REP" "$DEST_STATS"
du -sh "$HOME"
