#!/usr/bin/env bash
# Order and submit (or preview via --dry-run) Wave-2 Curiosity jobs:
#   coord_check (1x B300, ~10-20m): Multi-width coordinate check across 256..1024
#   -> hyperball (8x B300, ~50m):    4-run MuonH LR sweep (8e-3..2.4e-2)
#
# Usage:
#   bash scripts/curiosity/submit_wave2.sh --dry-run
#   bash scripts/curiosity/submit_wave2.sh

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
resolve_log_dir
PHASES_STR="${PHASES:-coord_check hyperball}"

read -r -a PHASE_LIST <<< "$PHASES_STR"
if (( ${#PHASE_LIST[@]} == 0 )); then
    echo "ERROR: PHASES must list at least one phase (coord_check, hyperball)." >&2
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
    MAX_STEPS GRAD_ACCUM_STEPS CLEAN_CHECKPOINTS DIAGNOSTICS_INTERVAL EOS_PROBE_INTERVAL \
    HESSIAN_PROBE_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE \
    ACTIVATION_PROBE_INTERVAL ACTIVATION_PROBE_BATCH_SIZE \
    NPROC_PER_NODE RUN_FILTER WIDTHS N_BLOCKS HEAD_DIM FFN_MULT NUM_KV_RATIO \
    STEPS BATCH_SIZE SEQ_LEN MUON_LR MWD ADAMW_LR MODES \
    EXCLUDE_CUDA_DEVICES ALLOW_DEGRADED_GPUS SKIP_GPU_PREFLIGHT
do
    if [[ -n "${!var:-}" ]]; then
        FORWARD_VARS+=("${var}=${!var}")
    fi
done
if [[ -n "${SLURM_GPUS:-}" && -z "${GRAD_ACCUM_STEPS:-}" && "$SLURM_GPUS" =~ ^[1-9][0-9]*$ ]] && (( 8 % SLURM_GPUS == 0 )); then
    FORWARD_VARS+=("GRAD_ACCUM_STEPS=$(( 8 / SLURM_GPUS ))")
fi

echo "=== Ordered Wave-2 (Coord Check + Muon Hyperball) Queue Plan ==="
echo "Repository:  $REPO_DIR"
echo "SLURM logs:  $LOG_DIR"
echo "Phases:      ${PHASE_LIST[*]}"
if (( ${#FORWARD_VARS[@]} > 0 )); then
    echo "Env forward: ${FORWARD_VARS[*]}"
fi
echo

prev_job=""
submitted=()
for phase in "${PHASE_LIST[@]}"; do
    case "$phase" in
        coord_check)
            script_path="$REPO_DIR/scripts/curiosity/coord_check.sbatch"
            walltime="${SLURM_TIME:-00:30:00}"
            job_name="pavullmo-w2-coord"
            log_file="${LOG_DIR}/w2-coord-check-%j.out"
            ;;
        hyperball)
            script_path="$REPO_DIR/scripts/curiosity/hyperball_sweep.sbatch"
            walltime="${SLURM_TIME:-01:15:00}"
            job_name="pavullmo-w2-hyperball"
            log_file="${LOG_DIR}/w2-hyperball-%j.out"
            ;;
        *)
            echo "ERROR: Unsupported Wave-2 phase '$phase' (expected coord_check or hyperball)." >&2
            exit 2
            ;;
    esac

    env_cmd=(env)
    for kv in "${FORWARD_VARS[@]}"; do
        env_cmd+=("$kv")
    done

    cmd=(
        "${env_cmd[@]}"
        sbatch
        --parsable
        "--job-name=${job_name}"
        "--time=${walltime}"
        "-o" "$log_file"
        "--export=ALL"
    )
    if [[ -n "${SLURM_GPUS:-}" && "$phase" != "coord_check" ]]; then
        cmd+=("--gres=gpu:b300:${SLURM_GPUS}" "--cpus-per-task=$(( SLURM_GPUS * 8 ))")
    fi
    if [[ -n "${SLURM_EXCLUDE:-}" ]]; then
        cmd+=("--exclude=${SLURM_EXCLUDE}")
    fi
    if [[ -n "$prev_job" ]]; then
        cmd+=("--dependency=afterany:${prev_job}")
    fi
    cmd+=("$script_path")

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run] '
        printf '%q ' "${cmd[@]}"
        printf '\n'
        prev_job="<JOBID_${phase}>"
    else
        job_id="$("${cmd[@]}")"
        job_id="${job_id%%;*}"
        echo "Submitted ${phase}: job_id=${job_id} (time=${walltime}${prev_job:+, afterany:${prev_job}})"
        prev_job="$job_id"
        submitted+=("${phase}:${job_id}")
    fi
done

if [[ "$DRY_RUN" -eq 0 && ${#submitted[@]} -gt 0 ]]; then
    echo
    echo "Queued Wave-2 chain: ${submitted[*]}"
    echo "Monitor with: squeue --me"
fi
