#!/usr/bin/env bash
# Submit (or preview via --dry-run) the 4-GPU Chat / Instruct ITA-Bench
# evaluation of sft_final against Instruct baselines on Curiosity via
# eval_4gpu.sbatch.
#
# Suites:
#   - itabench_chat_ifeval: itabench_leaderboard_ifeval_it (full 542 prompts by default)
#   - itabench_chat_gsm8k:  itabench_gsm8k_generation_it-it (full 1,319 test prompts by default)
#
# Models (default):
#   - pavullmo-sft-final (sft_300m_4k_mtfinal_bs256_6_muon_lr6e3_mlr1, chat.py template)
#   - Qwen/Qwen2.5-0.5B-Instruct
#   - HuggingFaceTB/SmolLM2-360M-Instruct
#   With --include-1b: also Qwen/Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct
#
# Usage:
#   # Preview sbatch submission:
#   bash scripts/curiosity/submit_eval_chat.sh --dry-run
#
#   # Submit 4-GPU chat evaluation on Curiosity:
#   bash scripts/curiosity/submit_eval_chat.sh
#
#   # Include 1.5B/1.7B Instruct baselines:
#   bash scripts/curiosity/submit_eval_chat.sh --include-1b
#
#   # Fast 50-example smoke check:
#   bash scripts/curiosity/submit_eval_chat.sh --smoke

set -euo pipefail

DRY_RUN=0
INCLUDE_1B="${INCLUDE_1B:-0}"
IFEVAL_LIMIT="${IFEVAL_LIMIT:-0}"
GSM8K_LIMIT="${GSM8K_LIMIT:-0}"
EVAL_NAME="${EVAL_NAME:-}"
SMOKE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        --include-1b)
            INCLUDE_1B=1
            shift
            ;;
        --smoke)
            SMOKE=1
            IFEVAL_LIMIT=50
            GSM8K_LIMIT=50
            shift
            ;;
        --name)
            EVAL_NAME="${2:-}"
            shift 2
            ;;
        --name=*)
            EVAL_NAME="${1#--name=}"
            shift
            ;;
        -h|--help)
            sed -n '2,28p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "$EVAL_NAME" ]]; then
    if [[ "$SMOKE" -eq 1 ]]; then
        EVAL_NAME="sft_final_chat_smoke"
    elif [[ "$INCLUDE_1B" == "1" ]]; then
        EVAL_NAME="sft_final_chat_all"
    else
        EVAL_NAME="sft_final_chat_eval"
    fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"
resolve_log_dir

SLURM_GPUS="${SLURM_GPUS:-4}"
if [[ ! "$SLURM_GPUS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: SLURM_GPUS ($SLURM_GPUS) must be a positive integer." >&2
    exit 2
fi
WALLTIME="${SLURM_TIME:-01:30:00}"

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "ERROR: 'sbatch' not found in PATH. Run on Curiosity slogin01 or pass --dry-run." >&2
        exit 1
    fi
    mkdir -p "$LOG_DIR"
fi

EXPORT_VARS="ALL,EVAL_MODE=chat,EVAL_NAME=${EVAL_NAME},INCLUDE_1B=${INCLUDE_1B},IFEVAL_LIMIT=${IFEVAL_LIMIT},GSM8K_LIMIT=${GSM8K_LIMIT}"
if [[ -n "${SFT_RUN_DIR:-}" ]]; then
    EXPORT_VARS+=",SFT_RUN_DIR=${SFT_RUN_DIR}"
fi
if [[ -n "${TOKENIZER_PATH:-}" ]]; then
    EXPORT_VARS+=",TOKENIZER_PATH=${TOKENIZER_PATH}"
fi

eval_cmd=(
    sbatch
    --parsable
    "--job-name=pav-eval-${EVAL_NAME}"
    "--gres=gpu:b300:${SLURM_GPUS}"
    "--cpus-per-task=$(( SLURM_GPUS * 8 ))"
    "--time=${WALLTIME}"
    "--export=${EXPORT_VARS}"
    "-o" "${LOG_DIR}/${EVAL_NAME}-%j.out"
    "$REPO_DIR/scripts/curiosity/eval_4gpu.sbatch"
)

echo "=== 4-GPU Curiosity Chat Evaluation ==="
echo "Repository:   $REPO_DIR"
echo "SLURM logs:   $LOG_DIR"
echo "Eval name:    $EVAL_NAME"
echo "GPUs / time:  ${SLURM_GPUS}x B300 / $WALLTIME"
echo "Include 1.5B: $INCLUDE_1B"
echo "Limits:       ifeval=$IFEVAL_LIMIT, gsm8k=$GSM8K_LIMIT (0=full split)"
echo

if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '[dry-run] '
    printf '%q ' "${eval_cmd[@]}"
    printf '\n'
else
    eval_job="$("${eval_cmd[@]}")"
    eval_job="${eval_job%%;*}"
    echo "Submitted evaluation job: job_id=${eval_job}"
    echo "Log file: ${LOG_DIR}/${EVAL_NAME}-${eval_job}.out"
    echo "Monitor with: squeue --me"
fi
