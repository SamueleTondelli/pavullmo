#!/usr/bin/env bash
# Submit (or preview via --dry-run) the Tokenizer v2 300M Peri-LN + decoupled
# Muon/AdamW pretraining run on Curiosity via pretrain_ddp.sbatch.
#
# Settled defaults (full 10B epoch on fw2hq_full_v2_{train,val}):
#   - model.peri_ln = true (post-sublayer RMSNorm on attn and FFN residuals)
#   - optimizer.lr = 0.006 (AdamW base LR)
#   - optimizer.muon.lr_multiplier = 2.0 (muon_lr = 0.012, matching 10B winner)
#   - optimizer.muon.weight_decay = 0.05
#   - logging.activation_probe_interval = 250
#   - diagnostics/eos/hessian intervals = 100/100/500 (matching eos_w3_10b runs)
#
# Usage:
#   # Preview full 10B submission:
#   bash scripts/curiosity/submit_tokv2_periln_decouple.sh --dry-run
#
#   # Submit full 10B run (8x B300, ~70 min):
#   bash scripts/curiosity/submit_tokv2_periln_decouple.sh
#
#   # Quick 1.6B directional check (~15 min):
#   MAX_STEPS=1596 EVAL_INTERVAL_STEPS=149 DIAGNOSTICS_INTERVAL=30 EOS_PROBE_INTERVAL=30 \
#     HESSIAN_PROBE_INTERVAL=150 ACTIVATION_PROBE_INTERVAL=150 SLURM_TIME=00:45:00 \
#     RUN_NAME=tokv2_300m_periln_alr6e-3_mlr2x_mwd0.05_1.6b \
#     bash scripts/curiosity/submit_tokv2_periln_decouple.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,25p' "$0"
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

TRAIN_NAME="${TRAIN_NAME:-fw2hq_full_v2_train}"
VAL_NAME="${VAL_NAME:-fw2hq_full_v2_val}"

PERI_LN="${PERI_LN:-true}"
LR="${LR:-0.006}"
MUON_LR_MULT="${MUON_LR_MULT:-2.0}"
MUON_WD="${MUON_WD:-0.05}"
WARMUP_STEPS="${WARMUP_STEPS:-219}"

MAX_STEPS="${MAX_STEPS:-0}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-500}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-100}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-100}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-500}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-250}"
WALLTIME="${SLURM_TIME:-02:00:00}"

RUN_NAME="${RUN_NAME:-tokv2_300m_periln_alr6e-3_mlr2x_mwd0.05_10b}"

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

override_str="name=${RUN_NAME};train_dataset.path=${TRAIN_NAME};validation_dataset.path=${VAL_NAME};model.peri_ln=${PERI_LN};optimizer.lr=${LR};optimizer.muon.lr_multiplier=${MUON_LR_MULT};optimizer.muon.weight_decay=${MUON_WD};optimizer.schedule.warmup_steps=${WARMUP_STEPS};training.grad_accum_steps=${GRAD_ACCUM_STEPS};training.max_steps=${MAX_STEPS};evaluation.interval_steps=${EVAL_INTERVAL_STEPS};logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL};logging.eos_probe_interval=${EOS_PROBE_INTERVAL};logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL};logging.activation_probe_interval=${ACTIVATION_PROBE_INTERVAL}"

pretrain_cmd=(
    sbatch
    --parsable
    "--job-name=pavullmo-${RUN_NAME}"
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
    --config curiosity_300m_eos_sweep_config
    --override "$override_str"
)

echo "=== Tokenizer v2 300M Peri-LN + Decoupled Muon/AdamW Plan ==="
echo "Repository:  $REPO_DIR"
echo "SLURM logs:  $LOG_DIR"
echo "Dataset:     $TRAIN_NAME / $VAL_NAME"
echo "Model:       peri_ln=$PERI_LN"
echo "Optimizer:   lr=$LR, muon.lr_multiplier=$MUON_LR_MULT, muon.weight_decay=$MUON_WD, warmup=$WARMUP_STEPS"
echo "Logging:     diag=$DIAGNOSTICS_INTERVAL, eos=$EOS_PROBE_INTERVAL, hessian=$HESSIAN_PROBE_INTERVAL, act=$ACTIVATION_PROBE_INTERVAL"
echo "Schedule:    max_steps=$MAX_STEPS, eval_interval=$EVAL_INTERVAL_STEPS, grad_accum=$GRAD_ACCUM_STEPS, time=$WALLTIME"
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
