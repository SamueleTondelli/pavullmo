#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-vmap-mup
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:b300:1
#SBATCH --time=00:45:00
#SBATCH --signal=B:TERM@60
#SBATCH --output=slurm-vmap-mup-%j.out

# Wave 4A (1x B300): Vectorized torch.func.vmap muP & hyperparameter grid sweeps.
#   mup_transfer : widths 256,512,768 (8x SwiGLU, 2:1 GQA, head_dim=128) across
#                  match_rms_adamw, spectral_mup, muon_hyperball, adamw
#   scale_hp     : olmicro_10m..100m presets across (lr x mwd) grid to warm-start scaling LRs
#   all          : runs both sequentially
#
# Example submission:
#   DATASET_DIR=/home/cic-zketb/smoke_work/datasets/tokens \
#   OUTPUT_DIR=/home/cic-zketb/smoke_work/runs \
#   RUNS_CSV=/home/cic-zketb/smoke_work/results/pretrain_runs.csv \
#   TRAIN_DATASET=fw2hq_full_train VAL_DATASET=fw2hq_full_val \
#     SWEEP_PHASE=mup_transfer bash scripts/curiosity/submit_wave4.sh --dry-run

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
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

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

SWEEP_PHASE="${SWEEP_PHASE:-mup_transfer}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"

if [[ -z "${DATASET_DIR:-}" ]]; then
    if [[ -d "$REPO_DIR/artifacts/datasets/$TRAIN_DATASET" ]]; then
        DATASET_DIR="$REPO_DIR/artifacts/datasets"
    elif [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR/datasets/tokens/$TRAIN_DATASET" ]]; then
        DATASET_DIR="$CURIOSITY_TEAM_DIR/datasets/tokens"
    elif [[ -n "${CURIOSITY_TEAM_DIR:-}" ]]; then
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
if [[ ! -f "$DATASET_DIR/$VAL_DATASET/metadata.json" ]]; then
    echo "ERROR: Validation dataset artifact missing: $DATASET_DIR/$VAL_DATASET/metadata.json" >&2
    exit 1
fi

RESULTS_DIR="$(dirname "$RUNS_CSV")"
mkdir -p "$RESULTS_DIR"
JOB_TAG="${SLURM_JOB_ID:-local}"
filter_healthy_gpus "$PYTHON_BIN" 1

run_mup_transfer() {
    local widths="${WIDTHS:-256,512,768}"
    local n_blocks="${N_BLOCKS:-4}"
    local head_dim="${HEAD_DIM:-128}"
    local ffn_mult="${FFN_MULT:-8.0}"
    local num_kv_ratio="${NUM_KV_RATIO:-2}"
    local seq_len="${SEQ_LEN:-1024}"
    local lrs="${LRS:-0.002,0.004,0.008,0.012,0.016,0.024,0.032,0.048}"
    local adamw_lrs="${ADAMW_LRS:-0.001,0.002,0.004,0.008,0.012}"
    local mwds="${MWDS:-0.05}"
    local modes="${MODES:-match_rms_adamw,spectral_mup,muon_hyperball,adamw}"
    local residual_kind="${RESIDUAL_KIND:-standard}"
    local steps="${STEPS:-200}"
    local batch_size="${BATCH_SIZE:-8}"
    local val_batches="${VAL_BATCHES:-16}"
    local vmap_chunk="${VMAP_CHUNK:-0}"

    echo "=== WAVE 4A (mup_transfer): VMAP VECTORIZED muP TRANSFER CHECK ==="
    echo "Widths: $widths | n_blocks=$n_blocks head_dim=$head_dim ffn_mult=$ffn_mult kv_ratio=$num_kv_ratio residual=$residual_kind"
    echo "Modes:  $modes | LRs=$lrs | steps=$steps bs=$batch_size seq_len=$seq_len"
    nvidia-smi -L

    "$PYTHON_BIN" "$REPO_DIR/src/pavullmo/vmap_mup_sweep.py" \
        --widths "$widths" \
        --n-blocks "$n_blocks" \
        --head-dim "$head_dim" \
        --ffn-mult "$ffn_mult" \
        --num-kv-ratio "$num_kv_ratio" \
        --seq-len "$seq_len" \
        --residual-kind "$residual_kind" \
        --lrs "$lrs" \
        --adamw-lrs "$adamw_lrs" \
        --mwds "$mwds" \
        --modes "$modes" \
        --steps "$steps" \
        --batch-size "$batch_size" \
        --val-batches "$val_batches" \
        --vmap-chunk "$vmap_chunk" \
        --dataset "$DATASET_DIR/$TRAIN_DATASET" \
        --val-dataset "$DATASET_DIR/$VAL_DATASET" \
        --device cuda \
        --out-csv "$RESULTS_DIR/vmap_mup_transfer_${JOB_TAG}.csv" \
        --out-json "$RESULTS_DIR/vmap_mup_transfer_${JOB_TAG}.json"
}

run_scale_hp() {
    local presets="${PRESETS:-olmicro_10m_config,olmicro_25m_config,olmicro_50m_config,olmicro_100m_config}"
    local lrs="${SCALE_LRS:-0.004,0.008,0.012,0.016,0.024,0.032}"
    local mwds="${SCALE_MWDS:-0.015,0.025,0.05}"
    local modes="${SCALE_MODES:-match_rms_adamw}"
    local residual_kind="${RESIDUAL_KIND:-standard}"
    local steps="${SCALE_STEPS:-250}"
    local batch_size="${SCALE_BATCH_SIZE:-8}"
    local val_batches="${VAL_BATCHES:-16}"
    local vmap_chunk="${SCALE_VMAP_CHUNK:-6}"

    echo "=== WAVE 4A (scale_hp): VMAP OLMICRO 10M-100M LR x MWD GRID ==="
    echo "Presets: $presets | LRs=$lrs | MWDs=$mwds | modes=$modes residual=$residual_kind | chunk=$vmap_chunk"
    nvidia-smi -L

    "$PYTHON_BIN" "$REPO_DIR/src/pavullmo/vmap_mup_sweep.py" \
        --presets "$presets" \
        --residual-kind "$residual_kind" \
        --lrs "$lrs" \
        --mwds "$mwds" \
        --modes "$modes" \
        --steps "$steps" \
        --batch-size "$batch_size" \
        --val-batches "$val_batches" \
        --vmap-chunk "$vmap_chunk" \
        --dataset "$DATASET_DIR/$TRAIN_DATASET" \
        --val-dataset "$DATASET_DIR/$VAL_DATASET" \
        --device cuda \
        --out-csv "$RESULTS_DIR/vmap_scale_hp_${JOB_TAG}.csv" \
        --out-json "$RESULTS_DIR/vmap_scale_hp_${JOB_TAG}.json"
}

case "$SWEEP_PHASE" in
    mup_transfer) run_mup_transfer ;;
    scale_hp)     run_scale_hp ;;
    all)
        run_mup_transfer
        echo
        run_scale_hp
        ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected mup_transfer, scale_hp, or all)." >&2
        exit 2
        ;;
esac
