#!/usr/bin/env bash
# Submit (or preview via --dry-run) the 3-stage Tokenizer v2 pipeline on Curiosity:
#   1. Train fw2hq_16k_v2 (character_coverage=0.9995, split_digits=1, preserve_whitespace=1)
#   2. Tokenize full fw2-hq-filtered into fw2hq_full_v2_train / fw2hq_full_v2_val
#   3. Run 300M baseline pretraining on fw2hq_full_v2_{train,val} (keeps v1 artifacts intact)
#
# Default pretrain matches the 1.6B-token 300M baseline_4e-3 configuration
# (lr=0.004, muon.weight_decay=0.05, warmup_steps=219, max_steps=1596 — most
# stable dynamics at the same final loss in Wave-3 10B validation).
# For a full 10B-token run matching eos_w3_10b_alr4e-3_mwd0.05:
#   MAX_STEPS=0 SLURM_TIME=02:00:00 EVAL_INTERVAL_STEPS=500 RUN_NAME=tokv2_300m_baseline_10b \
#     bash scripts/curiosity/submit_tokenizer_v2_baseline.sh
#
# Usage:
#   bash scripts/curiosity/submit_tokenizer_v2_baseline.sh --dry-run
#   bash scripts/curiosity/submit_tokenizer_v2_baseline.sh
#   SLURM_GPUS=4 bash scripts/curiosity/submit_tokenizer_v2_baseline.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,16p' "$0"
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
if [[ "$DRY_RUN" -eq 0 ]]; then
    resolve_team_dir
else
    CURIOSITY_TEAM_DIR="${CURIOSITY_TEAM_DIR:-/home/cic-zketb/smoke_work}"
fi
resolve_log_dir

TOK_NAME="${TOK_NAME:-fw2hq_16k_v2}"
MODEL_PREFIX="${MODEL_PREFIX:-$CURIOSITY_TEAM_DIR/tokenizers/$TOK_NAME}"
CHARACTER_COVERAGE="${CHARACTER_COVERAGE:-0.9995}"
SPLIT_DIGITS="${SPLIT_DIGITS:-1}"
PRESERVE_WHITESPACE="${PRESERVE_WHITESPACE:-1}"

TRAIN_NAME="${TRAIN_NAME:-fw2hq_full_v2_train}"
VAL_NAME="${VAL_NAME:-fw2hq_full_v2_val}"
TRAIN_TOKENS="${TRAIN_TOKENS:-0}"
VAL_TOKENS="${VAL_TOKENS:-20000000}"

RUN_NAME="${RUN_NAME:-tokv2_300m_alr4e-3_1.6b}"
MAX_STEPS="${MAX_STEPS:-1596}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-149}"
LR="${LR:-0.004}"
MUON_WD="${MUON_WD:-0.05}"
WARMUP_STEPS="${WARMUP_STEPS:-219}"
WALLTIME="${SLURM_TIME:-00:45:00}"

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

echo "=== Tokenizer v2 + 300M Baseline Queue Plan ==="
echo "Repository:  $REPO_DIR"
echo "Team dir:    $CURIOSITY_TEAM_DIR"
echo "SLURM logs:  $LOG_DIR"
echo "Tokenizer:   $MODEL_PREFIX (cc=$CHARACTER_COVERAGE, split_digits=$SPLIT_DIGITS, preserve_whitespace=$PRESERVE_WHITESPACE)"
echo "Dataset:     $TRAIN_NAME / $VAL_NAME (train_tokens=$TRAIN_TOKENS, val_tokens=$VAL_TOKENS)"
echo "Pretrain:    $RUN_NAME (max_steps=$MAX_STEPS, lr=$LR, muon_wd=$MUON_WD, grad_accum=$GRAD_ACCUM_STEPS, time=$WALLTIME)"
echo

# 1. Train tokenizer v2
tok_cmd=(
    env
    "MODEL_PREFIX=${MODEL_PREFIX}"
    "CHARACTER_COVERAGE=${CHARACTER_COVERAGE}"
    "SPLIT_DIGITS=${SPLIT_DIGITS}"
    "PRESERVE_WHITESPACE=${PRESERVE_WHITESPACE}"
    sbatch
    --parsable
    "--job-name=fw2hq-train-${TOK_NAME}"
    "-o" "${LOG_DIR}/train-tok-v2-%j.out"
    "--export=ALL"
    "$REPO_DIR/scripts/curiosity/train_tokenizer_fw2hq.sbatch"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run 1/3] '
    printf '%q ' "${tok_cmd[@]}"
    printf '\n'
    tok_job="<JOBID_TOK>"
else
    tok_job="$("${tok_cmd[@]}")"
    tok_job="${tok_job%%;*}"
    echo "Submitted 1/3 train tokenizer: job_id=${tok_job}"
fi

# 2. Tokenize full fw2-hq-filtered with v2 tokenizer
tokenize_cmd=(
    env
    "TOKENIZER_PATH=${MODEL_PREFIX}/tokenizer.model"
    "TRAIN_NAME=${TRAIN_NAME}"
    "VAL_NAME=${VAL_NAME}"
    "TRAIN_TOKENS=${TRAIN_TOKENS}"
    "VAL_TOKENS=${VAL_TOKENS}"
    sbatch
    --parsable
    "--job-name=fw2hq-tokenize-v2"
    "--dependency=afterok:${tok_job}"
    "-o" "${LOG_DIR}/tokenize-full-v2-%j.out"
    "--export=ALL"
    "$REPO_DIR/scripts/curiosity/tokenize_fw2hq.sbatch"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run 2/3] '
    printf '%q ' "${tokenize_cmd[@]}"
    printf '\n'
    tokenize_job="<JOBID_TOKENIZE>"
else
    tokenize_job="$("${tokenize_cmd[@]}")"
    tokenize_job="${tokenize_job%%;*}"
    echo "Submitted 2/3 tokenize dataset: job_id=${tokenize_job} (afterok:${tok_job})"
fi

# 3. Baseline 300M pretrain run on v2 dataset
override_str="name=${RUN_NAME};train_dataset.path=${TRAIN_NAME};validation_dataset.path=${VAL_NAME};optimizer.lr=${LR};optimizer.muon.weight_decay=${MUON_WD};optimizer.schedule.warmup_steps=${WARMUP_STEPS};training.grad_accum_steps=${GRAD_ACCUM_STEPS};training.max_steps=${MAX_STEPS};evaluation.interval_steps=${EVAL_INTERVAL_STEPS}"

pretrain_cmd=(
    sbatch
    --parsable
    "--job-name=pavullmo-${RUN_NAME}"
    "--time=${WALLTIME}"
    "--dependency=afterok:${tokenize_job}"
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

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run 3/3] '
    printf '%q ' "${pretrain_cmd[@]}"
    printf '\n'
else
    pretrain_job="$("${pretrain_cmd[@]}")"
    pretrain_job="${pretrain_job%%;*}"
    echo "Submitted 3/3 baseline pretrain: job_id=${pretrain_job} (afterok:${tokenize_job})"
    echo
    echo "Queued chain: tok=${tok_job} -> tokenize=${tokenize_job} -> pretrain=${pretrain_job}"
    echo "Monitor with: squeue --me"
fi
