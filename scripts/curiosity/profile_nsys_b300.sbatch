#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-nsys
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:b300:1
#SBATCH --time=00:20:00
#SBATCH --output=slurm-nsys-%j.out

# Submit 1-GPU Nsight Systems trace from ~/pavullmo:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/nsys-bs16-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
#
# Submit 1-GPU trace at a larger batch size (e.g. BATCH_SIZE=64):
#   sbatch --export=ALL,BATCH_SIZE=64 -o "$HOME/logs/slurm/nsys-bs64-%j.out" scripts/curiosity/profile_nsys_b300.sbatch
#
# Submit 8-GPU DDP trace:
#   sbatch --gres=gpu:b300:8 --cpus-per-task=64 --export=ALL,NPROC_PER_NODE=8,BATCH_SIZE=64 \
#     -o "$HOME/logs/slurm/nsys-ddp-%j.out" scripts/curiosity/profile_nsys_b300.sbatch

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
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
PROFILE_STEPS="${PROFILE_STEPS:-16}"
PROFILE_START_STEP="${PROFILE_START_STEP:-11}"
PROFILE_STOP_STEP="${PROFILE_STOP_STEP:-15}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
COMPILE_MODEL="${COMPILE_MODEL:-true}"
NSYS_TRACE="${NSYS_TRACE:-cuda,nvtx,osrt}"

if (( WARMUP_STEPS >= PROFILE_STEPS )); then
    echo "ERROR: WARMUP_STEPS ($WARMUP_STEPS) must be < PROFILE_STEPS ($PROFILE_STEPS)." >&2
    exit 2
fi
if (( PROFILE_START_STEP < 1 || PROFILE_STOP_STEP < PROFILE_START_STEP || PROFILE_STOP_STEP > PROFILE_STEPS )); then
    echo "ERROR: Expected 1 <= PROFILE_START_STEP ($PROFILE_START_STEP) <= PROFILE_STOP_STEP ($PROFILE_STOP_STEP) <= PROFILE_STEPS ($PROFILE_STEPS)." >&2
    exit 2
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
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

RUN_TAG="${RUN_TAG:-nsys_300m_ngpu${NPROC_PER_NODE}_bs${BATCH_SIZE}_job${SLURM_JOB_ID:-local}}"
PROFILE_RUN_OUTPUT="$JOB_SCRATCH/profile_runs"
PROFILE_RUNS_CSV="$PROFILE_RUN_OUTPUT/profile_internal_runs.csv"
NSYS_SCRATCH_DIR="$JOB_SCRATCH/nsys_out"
NSYS_SCRATCH_PREFIX="$NSYS_SCRATCH_DIR/$RUN_TAG"
NSYS_OUT_DIR="$CURIOSITY_TEAM_DIR/results/profiles"

mkdir -p "$PROFILE_RUN_OUTPUT" "$NSYS_SCRATCH_DIR" "$NSYS_OUT_DIR"

OVERRIDES="name=${RUN_TAG};train_dataset.path=${TRAIN_DATASET};validation_dataset.path=${VAL_DATASET}"
OVERRIDES="${OVERRIDES};runtime.dataset_dir=${CURIOSITY_TEAM_DIR}/datasets/tokens"
OVERRIDES="${OVERRIDES};runtime.output_dir=${PROFILE_RUN_OUTPUT};runtime.runs_csv=${PROFILE_RUNS_CSV}"
OVERRIDES="${OVERRIDES};training.batch_size=${BATCH_SIZE};training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
OVERRIDES="${OVERRIDES};training.max_steps=${PROFILE_STEPS};optimizer.schedule.warmup_steps=${WARMUP_STEPS}"
OVERRIDES="${OVERRIDES};checkpoint.interval_steps=0;checkpoint.save_training_state=false"
OVERRIDES="${OVERRIDES};evaluation.interval_steps=${PROFILE_STEPS};evaluation.steps=4"
OVERRIDES="${OVERRIDES};logging.diagnostics_interval=${PROFILE_STEPS};logging.throughput_interval_steps=5"
OVERRIDES="${OVERRIDES};runtime.compile_model=${COMPILE_MODEL};distributed.strategy=${STRATEGY}"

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
    "${LAUNCHER[@]}" --config "$CONFIG" --override "$OVERRIDES"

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
