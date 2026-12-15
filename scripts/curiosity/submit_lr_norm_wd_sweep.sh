#!/usr/bin/env bash
# Order and submit (or preview via --dry-run) the Phase-3 Curiosity 8x B300
# norm_lr_multiplier + scaled muon.weight_decay sweep as a sequential SLURM chain:
#   norm_wd   (unblock coupled LR 0.012-0.024 + 2x2 at 0.016, 6 runs, ~75m)
#   -> ratio_nlm (relax norm_lr_multiplier & test muon.lr_multiplier, 6 runs, ~75m)
#   -> cliff     (high-LR EoS cliff probes 0.024-0.048, 4 runs, ~50m)
#
# Usage:
#   bash scripts/curiosity/submit_lr_norm_wd_sweep.sh --dry-run
#   bash scripts/curiosity/submit_lr_norm_wd_sweep.sh
#
# Optional environment overrides forwarded to lr_norm_wd_sweep.sbatch:
#   DATASET_DIR OUTPUT_DIR RUNS_CSV TRAIN_DATASET VAL_DATASET
#   MAX_STEPS CLEAN_CHECKPOINTS DIAGNOSTICS_INTERVAL EOS_PROBE_INTERVAL
#   HESSIAN_PROBE_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE
#   NPROC_PER_NODE RUN_FILTER LOG_DIR PHASES

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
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
SBATCH_SCRIPT="$REPO_DIR/scripts/curiosity/lr_norm_wd_sweep.sbatch"
resolve_log_dir
PHASES_STR="${PHASES:-norm_wd ratio_nlm cliff}"

read -r -a PHASE_LIST <<< "$PHASES_STR"
if (( ${#PHASE_LIST[@]} == 0 )); then
    echo "ERROR: PHASES must list at least one phase (norm_wd, ratio_nlm, cliff)." >&2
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
    MAX_STEPS CLEAN_CHECKPOINTS DIAGNOSTICS_INTERVAL EOS_PROBE_INTERVAL \
    HESSIAN_PROBE_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE \
    NPROC_PER_NODE RUN_FILTER
do
    if [[ -n "${!var:-}" ]]; then
        FORWARD_VARS+=("${var}=${!var}")
    fi
done

phase_walltime() {
    if [[ -n "${SLURM_TIME:-}" ]]; then
        printf '%s\n' "$SLURM_TIME"
        return 0
    fi
    case "$1" in
        norm_wd)   printf '02:00:00\n' ;;
        ratio_nlm) printf '02:00:00\n' ;;
        cliff)     printf '01:15:00\n' ;;
        all)       printf '04:00:00\n' ;;
        *)
            echo "ERROR: Unsupported phase '$1' (expected norm_wd, ratio_nlm, cliff, or all)." >&2
            exit 2
            ;;
    esac
}

echo "=== Ordered 300M Phase-3 Norm-LR + Scaled-MWD Sweep Queue Plan ==="
echo "Repository:    $REPO_DIR"
echo "Sbatch script: $SBATCH_SCRIPT"
echo "SLURM logs:    $LOG_DIR"
echo "Phases:        ${PHASE_LIST[*]}"
if (( ${#FORWARD_VARS[@]} > 0 )); then
    echo "Env forward:   ${FORWARD_VARS[*]}"
fi
echo

prev_job=""
submitted=()
for phase in "${PHASE_LIST[@]}"; do
    walltime="$(phase_walltime "$phase")"
    export_arg="ALL,SWEEP_PHASE=${phase}"
    for kv in "${FORWARD_VARS[@]}"; do
        export_arg="${export_arg},${kv}"
    done

    cmd=(
        sbatch
        --parsable
        "--job-name=pavullmo-eos3-${phase}"
        "--time=${walltime}"
        "-o" "${LOG_DIR}/lr-norm-wd-${phase}-%j.out"
        "--export=${export_arg}"
    )
    if [[ -n "$prev_job" ]]; then
        cmd+=("--dependency=afterany:${prev_job}")
    fi
    cmd+=("$SBATCH_SCRIPT")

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
    echo "Queued sweep chain: ${submitted[*]}"
    echo "Monitor with: squeue --me"
fi
