#!/usr/bin/env bash
# Submit (or preview via --dry-run) the 300M Peri-LN clean no-decay pretraining
# baseline (261215_pretrain_nodecay) on Curiosity via pretrain_ddp.sbatch.
#
# Config preset: curiosity_300m_pretrain_nodecay_config.toml
#   - Architecture: 300M (18x768, GQA 6:3, qk_norm, split_qkv, peri_ln=true,
#     peri_ln_init=gpt_scaled, ffn_bias=false)
#   - Optimizer: muon_adamw, lr=0.006, muon.lr_multiplier=2.0 (0.012),
#     muon.weight_decay=0.05, norm_lr_multiplier=1.0, z_loss=1e-4
#   - Schedule: WSD with warmup=219, decay_fraction=0.0 (constant plateau LR)
#   - Checkpoints: every 2000 steps + final, keep_last=6, save_training_state=true
#
# Usage:
#   # Preview submission:
#   bash scripts/curiosity/submit_pretrain_nodecay.sh --dry-run
#
#   # Submit full 10B run on 8x B300 (~70 min):
#   bash scripts/curiosity/submit_pretrain_nodecay.sh
#
#   # Submit on 4x B300 (auto-sets grad_accum_steps=2):
#   SLURM_GPUS=4 SLURM_TIME=03:00:00 bash scripts/curiosity/submit_pretrain_nodecay.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,23p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"
resolve_log_dir

RUN_NAME="${RUN_NAME:-261215_pretrain_nodecay}"
TRAIN_NAME="${TRAIN_NAME:-fw2hq_full_v2_train}"
VAL_NAME="${VAL_NAME:-fw2hq_full_v2_val}"

MAX_STEPS="${MAX_STEPS:-0}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2000}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-6}"
WALLTIME="${SLURM_TIME:-02:00:00}"

GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
if [[ -n "${SLURM_GPUS:-}" && "$SLURM_GPUS" =~ ^[1-9][0-9]*$ ]] && (( 8 % SLURM_GPUS == 0 )); then
    GRAD_ACCUM_STEPS="$(( 8 / SLURM_GPUS ))"
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "ERROR: 'sbatch' not found in PATH. Run on Curiosity slogin01 or pass --dry-run." >&2
        exit 1
    fi
    mkdir -p "$LOG_DIR"
fi

override_str="name=${RUN_NAME};train_dataset.path=${TRAIN_NAME};validation_dataset.path=${VAL_NAME};training.grad_accum_steps=${GRAD_ACCUM_STEPS};training.max_steps=${MAX_STEPS};checkpoint.interval_steps=${CHECKPOINT_INTERVAL};checkpoint.keep_last=${CHECKPOINT_KEEP_LAST}"

pretrain_cmd=(
    sbatch
    --parsable
    "--job-name=pav-${RUN_NAME}"
    "--time=${WALLTIME}"
    "-o" "${LOG_DIR}/${RUN_NAME}-%j.out"
)
if [[ -n "${SLURM_GPUS:-}" ]]; then
    pretrain_cmd+=("--gres=gpu:b300:${SLURM_GPUS}" "--cpus-per-task=$(( SLURM_GPUS * 8 ))")
fi
if [[ -n "${SLURM_EXCLUDE:-}" ]]; then
    pretrain_cmd+=("--exclude=${SLURM_EXCLUDE}")
fi
pretrain_cmd+=(
    "$REPO_DIR/scripts/curiosity/pretrain_ddp.sbatch"
    --config curiosity_300m_pretrain_nodecay_config
    --override "$override_str"
)

echo "=== 300M Peri-LN Clean No-Decay Pretrain Baseline ==="
echo "Repository:  $REPO_DIR"
echo "SLURM logs:  $LOG_DIR"
echo "Run name:    $RUN_NAME"
echo "Preset:      curiosity_300m_pretrain_nodecay_config"
echo "Dataset:     $TRAIN_NAME / $VAL_NAME"
echo "Checkpoints: interval=$CHECKPOINT_INTERVAL, keep_last=$CHECKPOINT_KEEP_LAST, save_training_state=true"
echo "Budget:      max_steps=$MAX_STEPS, grad_accum=$GRAD_ACCUM_STEPS, time=$WALLTIME"
echo

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "${pretrain_cmd[@]}"
    printf '\n'
else
    pretrain_job="$("${pretrain_cmd[@]}")"
    pretrain_job="${pretrain_job%%;*}"
    echo "Submitted pretrain job: job_id=${pretrain_job}"
    echo "Log file: ${LOG_DIR}/${RUN_NAME}-${pretrain_job}.out"
    echo "Monitor with: squeue --me"
fi
