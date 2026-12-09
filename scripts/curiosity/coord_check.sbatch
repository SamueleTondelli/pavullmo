#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-coord-check
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:b300:1
#SBATCH --time=00:30:00
#SBATCH --output=slurm-coord-check-%j.out

# Wave 2A: Multi-width Stable+Nontrivial coordinate check across widths 256..1024.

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
resolve_team_dir_optional
setup_job_scratch
configure_b300_triton

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: python not found under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
    exit 1
fi

TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
if [[ -z "${DATASET_DIR:-}" ]]; then
    if [[ -d "$REPO_DIR/artifacts/datasets/$TRAIN_DATASET" ]]; then
        DATASET_DIR="$REPO_DIR/artifacts/datasets"
    elif [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR/datasets/tokens/$TRAIN_DATASET" ]]; then
        DATASET_DIR="$CURIOSITY_TEAM_DIR/datasets/tokens"
    else
        DATASET_DIR="$REPO_DIR/artifacts/datasets"
    fi
fi

if [[ -z "${RUNS_CSV:-}" ]]; then
    if [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR" && -w "$CURIOSITY_TEAM_DIR" ]]; then
        RUNS_CSV="$CURIOSITY_TEAM_DIR/results/pretrain_runs.csv"
    else
        RUNS_CSV="$REPO_DIR/artifacts/results/pretrain_runs.csv"
    fi
fi

if [[ ! -f "$DATASET_DIR/$TRAIN_DATASET/metadata.json" ]]; then
    echo "ERROR: Train dataset artifact missing: $DATASET_DIR/$TRAIN_DATASET/metadata.json" >&2
    exit 1
fi

WIDTHS="${WIDTHS:-256,512,768,1024}"
N_BLOCKS="${N_BLOCKS:-6}"
HEAD_DIM="${HEAD_DIM:-64}"
FFN_MULT="${FFN_MULT:-4.0}"
NUM_KV_RATIO="${NUM_KV_RATIO:-2}"
STEPS="${STEPS:-50}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEQ_LEN="${SEQ_LEN:-256}"
MUON_LR="${MUON_LR:-0.012}"
MWD="${MWD:-0.05}"
ADAMW_LR="${ADAMW_LR:-0.002}"
MODES="${MODES:-match_rms_adamw,spectral_mup,muon_hyperball,adamw}"

RESULTS_DIR="$(dirname "$RUNS_CSV")"
mkdir -p "$RESULTS_DIR"
JOB_TAG="${SLURM_JOB_ID:-local}"

echo "=== WAVE 2A: MULTI-WIDTH COORDINATE CHECK ==="
echo "Host:      $(hostname -s)"
echo "Dataset:   $DATASET_DIR/$TRAIN_DATASET"
echo "Widths:    $WIDTHS (n_blocks=$N_BLOCKS, head_dim=$HEAD_DIM, ffn_mult=$FFN_MULT, steps=$STEPS)"
echo "Modes:     $MODES"
filter_healthy_gpus "$PYTHON_BIN" 1
nvidia-smi -L

"$PYTHON_BIN" "$REPO_DIR/src/pavullmo/coord_check.py" \
    --widths "$WIDTHS" \
    --n-blocks "$N_BLOCKS" \
    --head-dim "$HEAD_DIM" \
    --ffn-mult "$FFN_MULT" \
    --num-kv-ratio "$NUM_KV_RATIO" \
    --steps "$STEPS" \
    --batch-size "$BATCH_SIZE" \
    --seq-len "$SEQ_LEN" \
    --lr "$MUON_LR" \
    --mwd "$MWD" \
    --adamw-lr "$ADAMW_LR" \
    --modes "$MODES" \
    --dataset "$DATASET_DIR/$TRAIN_DATASET" \
    --device cuda \
    --out-csv "$RESULTS_DIR/coord_check_${JOB_TAG}.csv" \
    --out-json "$RESULTS_DIR/coord_check_${JOB_TAG}.json"
