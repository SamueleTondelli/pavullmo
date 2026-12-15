#!/usr/bin/env bash
# Order and submit (or preview via --dry-run) Wave-3 10B-token validation jobs,
# one sequential 02:00:00 job per selector in RUNS via --dependency=afterany.
#
# Default RUNS:
#   baseline_4e-3 tscaled_1.2e-2 fixed_1.2e-2 muonh_1.2e-2
#
# Usage:
#   bash scripts/curiosity/submit_validate_10b.sh --dry-run
#   RUNS="baseline_4e-3 tscaled_1.2e-2" bash scripts/curiosity/submit_validate_10b.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,9p' "$0"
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
SBATCH_SCRIPT="$REPO_DIR/scripts/curiosity/validate_10b.sbatch"
resolve_log_dir
RUNS_STR="${RUNS:-baseline_4e-3 tscaled_1.2e-2 fixed_1.2e-2 muonh_1.2e-2}"
WALLTIME="${SLURM_TIME:-02:00:00}"

read -r -a RUN_LIST <<< "$RUNS_STR"
if (( ${#RUN_LIST[@]} == 0 )); then
    echo "ERROR: RUNS must list at least one selector." >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "ERROR: 'sbatch' not found in PATH. Run on Curiosity slogin01 or pass --dry-run." >&2
        exit 1
    fi
    mkdir -p "$LOG_DIR"
fi

FORWARD_VARS=()
for var in \
    DATASET_DIR OUTPUT_DIR RUNS_CSV TRAIN_DATASET VAL_DATASET \
    MAX_STEPS GRAD_ACCUM_STEPS EVAL_INTERVAL_STEPS CLEAN_CHECKPOINTS DIAGNOSTICS_INTERVAL EOS_PROBE_INTERVAL \
    HESSIAN_PROBE_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE \
    ACTIVATION_PROBE_INTERVAL ACTIVATION_PROBE_BATCH_SIZE \
    NPROC_PER_NODE RUN_NAME RUN_LR RUN_MLR RUN_NLM RUN_MWD RUN_HYPERBALL \
    EXCLUDE_CUDA_DEVICES ALLOW_DEGRADED_GPUS SKIP_GPU_PREFLIGHT
do
    if [[ -n "${!var:-}" ]]; then
        FORWARD_VARS+=("${var}=${!var}")
    fi
done
if [[ -n "${SLURM_GPUS:-}" && -z "${GRAD_ACCUM_STEPS:-}" && "$SLURM_GPUS" =~ ^[1-9][0-9]*$ ]] && (( 8 % SLURM_GPUS == 0 )); then
    FORWARD_VARS+=("GRAD_ACCUM_STEPS=$(( 8 / SLURM_GPUS ))")
fi

echo "=== Ordered Wave-3 10B-Token Validation Queue Plan ==="
echo "Repository:    $REPO_DIR"
echo "Sbatch script: $SBATCH_SCRIPT"
echo "SLURM logs:    $LOG_DIR"
echo "Runs:          ${RUN_LIST[*]}"
if (( ${#FORWARD_VARS[@]} > 0 )); then
    echo "Env forward:   ${FORWARD_VARS[*]}"
fi
echo

prev_job=""
submitted=()
for selector in "${RUN_LIST[@]}"; do
    env_cmd=(env "VAL10B_RUN=${selector}")
    for kv in "${FORWARD_VARS[@]}"; do
        env_cmd+=("$kv")
    done

    cmd=(
        "${env_cmd[@]}"
        sbatch
        --parsable
        "--job-name=pavullmo-w3-${selector}"
        "--time=${WALLTIME}"
        "-o" "${LOG_DIR}/val10b-${selector}-%j.out"
        "--export=ALL"
    )
    if [[ -n "${SLURM_GPUS:-}" ]]; then
        cmd+=("--gres=gpu:b300:${SLURM_GPUS}" "--cpus-per-task=$(( SLURM_GPUS * 8 ))")
    fi
    if [[ -n "${SLURM_EXCLUDE:-}" ]]; then
        cmd+=("--exclude=${SLURM_EXCLUDE}")
    fi
    if [[ -n "$prev_job" ]]; then
        cmd+=("--dependency=afterany:${prev_job}")
    fi
    cmd+=("$SBATCH_SCRIPT")

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] '
        printf '%q ' "${cmd[@]}"
        printf '\n'
        prev_job="<JOBID_${selector}>"
    else
        job_id="$("${cmd[@]}")"
        job_id="${job_id%%;*}"
        echo "Submitted ${selector}: job_id=${job_id} (time=${WALLTIME}${prev_job:+, afterany:${prev_job}})"
        prev_job="$job_id"
        submitted+=("${selector}:${job_id}")
    fi
done

if [[ "$DRY_RUN" -eq 0 && ${#submitted[@]} -gt 0 ]]; then
    echo
    echo "Queued Wave-3 chain: ${submitted[*]}"
    echo "Monitor with: squeue --me"
fi
