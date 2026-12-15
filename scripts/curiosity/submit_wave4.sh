#!/usr/bin/env bash
# Order and submit (or preview via --dry-run) Wave-4 Curiosity jobs:
#   vmap_mup_transfer (1x B300, ~45m): Vectorized muP transfer widths 256..768 (8x SwiGLU, 2:1 GQA)
#   vmap_scale_hp     (1x B300, ~45m): Vectorized olmicro_10m..100m LR x MWD grid
#   residual_arch     (8x B300, ~75m): Residual A/B/C sweep (standard vs block_attnres vs mhc)
#   isoflops_small    (8x B300, ~90m): Standardized Olmicro IsoFLOPs C1..C3 (11 runs)
#   isoflops_large    (8x B300, ~2h ): Standardized Olmicro IsoFLOPs C4..C5 ( 6 runs) + scaling fit
#
# Usage:
#   bash scripts/curiosity/submit_wave4.sh --dry-run
#   PHASES="vmap_mup_transfer vmap_scale_hp isoflops_small" bash scripts/curiosity/submit_wave4.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,12p' "$0"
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
PHASES_STR="${PHASES:-vmap_mup_transfer vmap_scale_hp residual_arch isoflops_small isoflops_large}"

read -r -a PHASE_LIST <<< "$PHASES_STR"
if (( ${#PHASE_LIST[@]} == 0 )); then
    echo "ERROR: PHASES must list at least one Wave-4 phase." >&2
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
    DATASET_DIR OUTPUT_DIR RUNS_CSV SCALING_CSV SCALING_TOKENIZER TRAIN_DATASET VAL_DATASET \
    MAX_STEPS GRAD_ACCUM_STEPS EVAL_INTERVAL_STEPS CLEAN_CHECKPOINTS DIAGNOSTICS_INTERVAL EOS_PROBE_INTERVAL \
    HESSIAN_PROBE_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE \
    ACTIVATION_PROBE_INTERVAL ACTIVATION_PROBE_BATCH_SIZE NPROC_PER_NODE RUN_FILTER \
    WIDTHS N_BLOCKS HEAD_DIM FFN_MULT NUM_KV_RATIO SEQ_LEN LRS ADAMW_LRS MWDS MODES \
    PRESETS SCALE_LRS SCALE_MWDS SCALE_MODES SCALE_STEPS SCALE_BATCH_SIZE SCALE_VMAP_CHUNK \
    STEPS BATCH_SIZE VAL_BATCHES VMAP_CHUNK RESIDUAL_KIND \
    LR_10M LR_25M LR_50M LR_100M LR_300M MWD_10M MWD_25M MWD_50M MWD_100M MWD_300M \
    NLM_ALL ADJUST_LR_FN HYPERBALL RUN_LR RUN_MWD RUN_NLM RUN_ADJUST_LR_FN RUN_HYPERBALL \
    EXTENDS_PRESET EXCLUDE_CUDA_DEVICES ALLOW_DEGRADED_GPUS SKIP_GPU_PREFLIGHT
do
    if [[ -n "${!var:-}" ]]; then
        FORWARD_VARS+=("${var}=${!var}")
    fi
done
if [[ -n "${SLURM_GPUS:-}" && -z "${GRAD_ACCUM_STEPS:-}" && "$SLURM_GPUS" =~ ^[1-9][0-9]*$ ]] && (( 8 % SLURM_GPUS == 0 )); then
    FORWARD_VARS+=("GRAD_ACCUM_STEPS=$(( 8 / SLURM_GPUS ))")
fi

echo "=== Ordered Wave-4 (vmap muP + Residual Arch + Standardized Olmicro Scaling) Queue Plan ==="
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
    sweep_phase_arg=""
    case "$phase" in
        vmap_mup_transfer)
            script_path="$REPO_DIR/scripts/curiosity/vmap_mup_sweep.sbatch"
            sweep_phase_arg="mup_transfer"
            walltime="${SLURM_TIME:-00:45:00}"
            job_name="pavullmo-w4-vmap-mup"
            log_file="${LOG_DIR}/w4-vmap-mup-%j.out"
            ;;
        vmap_scale_hp)
            script_path="$REPO_DIR/scripts/curiosity/vmap_mup_sweep.sbatch"
            sweep_phase_arg="scale_hp"
            walltime="${SLURM_TIME:-00:45:00}"
            job_name="pavullmo-w4-vmap-hp"
            log_file="${LOG_DIR}/w4-vmap-hp-%j.out"
            ;;
        residual_arch|residual_arch_300m|residual_arch_all)
            script_path="$REPO_DIR/scripts/curiosity/residual_arch_sweep.sbatch"
            if [[ "$phase" == "residual_arch_all" ]]; then
                sweep_phase_arg="all"
                walltime="${SLURM_TIME:-01:45:00}"
            else
                sweep_phase_arg="arch300m"
                walltime="${SLURM_TIME:-01:15:00}"
            fi
            job_name="pavullmo-w4-res"
            log_file="${LOG_DIR}/w4-residual-arch-%j.out"
            ;;
        residual_arch_50m)
            script_path="$REPO_DIR/scripts/curiosity/residual_arch_sweep.sbatch"
            sweep_phase_arg="arch50m"
            walltime="${SLURM_TIME:-00:45:00}"
            job_name="pavullmo-w4-res50"
            log_file="${LOG_DIR}/w4-residual-50m-%j.out"
            ;;
        isoflops_small)
            script_path="$REPO_DIR/scripts/curiosity/scaling_olmicro_sweep.sbatch"
            sweep_phase_arg="isoflops_small"
            walltime="${SLURM_TIME:-01:30:00}"
            job_name="pavullmo-w4-scl-sm"
            log_file="${LOG_DIR}/w4-scaling-small-%j.out"
            ;;
        isoflops_large)
            script_path="$REPO_DIR/scripts/curiosity/scaling_olmicro_sweep.sbatch"
            sweep_phase_arg="isoflops_large"
            walltime="${SLURM_TIME:-02:00:00}"
            job_name="pavullmo-w4-scl-lg"
            log_file="${LOG_DIR}/w4-scaling-large-%j.out"
            ;;
        *)
            echo "ERROR: Unsupported Wave-4 phase '$phase'." >&2
            exit 2
            ;;
    esac

    env_cmd=(env "SWEEP_PHASE=${sweep_phase_arg}")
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
    if [[ -n "${SLURM_GPUS:-}" && "$phase" != "vmap_mup_transfer" && "$phase" != "vmap_scale_hp" ]]; then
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
    echo "Queued Wave-4 chain: ${submitted[*]}"
    echo "Monitor with: squeue --me"
fi
