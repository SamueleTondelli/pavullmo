#!/usr/bin/env bash
# Submit (or preview via --dry-run) dated (YYMMDD) Tokenizer v2 300M architectural
# and optimizer ablations on Curiosity via pretrain_ddp.sbatch.
#
# Default budget: MAX_STEPS=2400 (~2.52B tokens on 8x B300, ~21 min/run) so WSD
# plateau + 20% cooldown + norm/activation dynamics are well resolved.
#
# Ablation matrix (all on fw2hq_full_v2_{train,val}, lr=0.006 unless noted):
#   ab01  periln_base                  Peri-LN baseline (ones init, ffn_bias=true, z_loss=0, nlm=1.0, mlr=2x, mwd=0.05)
#   ab02  periln_clean                 + peri_ln_init=gpt_scaled, ffn_bias=false, z_loss=1e-4 (nlm=1.0)
#   ab03  periln_clean_nlm0.5          + norm_lr_multiplier=0.5 (norm_lr=0.003)
#   ab04  periln_clean_mlr3x_mwd0.075  Tier-2 probe: muon.lr_multiplier=3.0 (muon_lr=0.018), mwd=0.075, nlm=0.5
#   ab05  block_attnres_clean          residual_kind=block_attnres (attnres_blocks=6), ffn_bias=false, z_loss=1e-4
#   ab06  attnres_periln_clean         ab02 + block_attnres (peri_ln=true, gpt_scaled, ffn_bias=false, z_loss=1e-4)
#
# Usage:
#   # Preview all 5 ablations (chained sequentially to avoid CSV races):
#   bash scripts/curiosity/submit_periln_ablations.sh --dry-run
#
#   # Submit only Tier 1 ablations (ab01, ab02, ab03):
#   bash scripts/curiosity/submit_periln_ablations.sh --only ab01,ab02,ab03
#
#   # Submit only the Block AttnRes test:
#   bash scripts/curiosity/submit_periln_ablations.sh --only ab05
#
#   # Submit full 10B run of the winning config (e.g. ab03):
#   MAX_STEPS=0 EVAL_INTERVAL_STEPS=500 DIAGNOSTICS_INTERVAL=100 EOS_PROBE_INTERVAL=100 \
#     HESSIAN_PROBE_INTERVAL=500 ACTIVATION_PROBE_INTERVAL=250 SLURM_TIME=02:00:00 \
#     RUN_SUFFIX=10b bash scripts/curiosity/submit_periln_ablations.sh --only ab03

set -euo pipefail

DRY_RUN=0
CHAIN=1
ONLY_CSV=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        --no-chain)
            CHAIN=0
            shift
            ;;
        --only)
            ONLY_CSV="${2:-}"
            shift 2
            ;;
        --only=*)
            ONLY_CSV="${1#--only=}"
            shift
            ;;
        -h|--help)
            sed -n '2,29p' "$0"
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

DATE_TAG="${DATE_TAG:-$(date +%y%m%d)}"
TRAIN_NAME="${TRAIN_NAME:-fw2hq_full_v2_train}"
VAL_NAME="${VAL_NAME:-fw2hq_full_v2_val}"

MAX_STEPS="${MAX_STEPS:-2400}"
RUN_SUFFIX="${RUN_SUFFIX:-2.5b}"
WARMUP_STEPS="${WARMUP_STEPS:-219}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-200}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-30}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-30}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-150}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-150}"
WALLTIME="${SLURM_TIME:-00:50:00}"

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

should_run() {
    local id="$1"
    if [[ -z "$ONLY_CSV" ]]; then
        return 0
    fi
    [[ ",${ONLY_CSV}," == *",${id},"* ]]
}

# Format: id|label|extra_overrides
ABLATIONS=(
    "ab01|periln_base_alr6e-3_mlr2x|model.residual_kind=standard;model.peri_ln=true;model.peri_ln_init=ones;model.ffn_bias=true;optimizer.lr=0.006;optimizer.norm_lr_multiplier=1.0;optimizer.muon.lr_multiplier=2.0;optimizer.muon.weight_decay=0.05;training.z_loss_coefficient=0.0"
    "ab02|periln_clean_alr6e-3_mlr2x|model.residual_kind=standard;model.peri_ln=true;model.peri_ln_init=gpt_scaled;model.ffn_bias=false;optimizer.lr=0.006;optimizer.norm_lr_multiplier=1.0;optimizer.muon.lr_multiplier=2.0;optimizer.muon.weight_decay=0.05;training.z_loss_coefficient=0.0001"
    "ab03|periln_clean_alr6e-3_mlr2x_nlm0.5|model.residual_kind=standard;model.peri_ln=true;model.peri_ln_init=gpt_scaled;model.ffn_bias=false;optimizer.lr=0.006;optimizer.norm_lr_multiplier=0.5;optimizer.muon.lr_multiplier=2.0;optimizer.muon.weight_decay=0.05;training.z_loss_coefficient=0.0001"
    "ab04|periln_clean_alr6e-3_mlr3x_mwd0.075|model.residual_kind=standard;model.peri_ln=true;model.peri_ln_init=gpt_scaled;model.ffn_bias=false;optimizer.lr=0.006;optimizer.norm_lr_multiplier=1.0;optimizer.muon.lr_multiplier=3.0;optimizer.muon.weight_decay=0.075;training.z_loss_coefficient=0.0001"
    "ab05|attnres_clean_alr6e-3_mlr2x|model.residual_kind=block_attnres;model.attnres_blocks=6;model.peri_ln=false;model.ffn_bias=false;optimizer.lr=0.006;optimizer.norm_lr_multiplier=1.0;optimizer.muon.lr_multiplier=2.0;optimizer.muon.weight_decay=0.05;training.z_loss_coefficient=0.0001"
    "ab06|attnres_periln_clean_alr6e-3_mlr2x|model.residual_kind=block_attnres;model.attnres_blocks=6;model.peri_ln=true;model.peri_ln_init=gpt_scaled;model.ffn_bias=false;optimizer.lr=0.006;optimizer.norm_lr_multiplier=1.0;optimizer.muon.lr_multiplier=2.0;optimizer.muon.weight_decay=0.05;training.z_loss_coefficient=0.0001"
)

echo "=== Dated (${DATE_TAG}) 300M Tokenizer-v2 Ablation Plan ==="
echo "Repository:  $REPO_DIR"
echo "SLURM logs:  $LOG_DIR"
echo "Dataset:     $TRAIN_NAME / $VAL_NAME"
echo "Budget:      max_steps=$MAX_STEPS ($RUN_SUFFIX), warmup=$WARMUP_STEPS, eval=$EVAL_INTERVAL_STEPS, time=$WALLTIME"
echo "Probes:      diag=$DIAGNOSTICS_INTERVAL, eos=$EOS_PROBE_INTERVAL, hessian=$HESSIAN_PROBE_INTERVAL, act=$ACTIVATION_PROBE_INTERVAL"
echo "Chaining:    $CHAIN"
echo

prev_job=""
submitted=0
for entry in "${ABLATIONS[@]}"; do
    IFS='|' read -r ab_id ab_label ab_extra <<< "$entry"
    if ! should_run "$ab_id"; then
        continue
    fi
    run_name="${DATE_TAG}_${ab_id}_${ab_label}_${RUN_SUFFIX}"
    override_str="name=${run_name};train_dataset.path=${TRAIN_NAME};validation_dataset.path=${VAL_NAME};${ab_extra};optimizer.schedule.warmup_steps=${WARMUP_STEPS};training.grad_accum_steps=${GRAD_ACCUM_STEPS};training.max_steps=${MAX_STEPS};evaluation.interval_steps=${EVAL_INTERVAL_STEPS};logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL};logging.eos_probe_interval=${EOS_PROBE_INTERVAL};logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL};logging.activation_probe_interval=${ACTIVATION_PROBE_INTERVAL}"

    cmd=(
        sbatch
        --parsable
        "--job-name=pav-${DATE_TAG}-${ab_id}"
        "--time=${WALLTIME}"
        "-o" "${LOG_DIR}/${run_name}-%j.out"
    )
    if [[ "$CHAIN" -eq 1 && -n "$prev_job" ]]; then
        cmd+=("--dependency=afterany:${prev_job}")
    fi
    if [[ -n "${SLURM_GPUS:-}" ]]; then
        cmd+=("--gres=gpu:b300:${SLURM_GPUS}" "--cpus-per-task=$(( SLURM_GPUS * 8 ))")
    fi
    if [[ -n "${SLURM_EXCLUDE:-}" ]]; then
        cmd+=("--exclude=${SLURM_EXCLUDE}")
    fi
    cmd+=(
        "$REPO_DIR/scripts/curiosity/pretrain_ddp.sbatch"
        --config curiosity_300m_eos_sweep_config
        --override "$override_str"
    )

    if [[ "$DRY_RUN" -eq 1 ]]; then
        printf '[dry-run %s] ' "$ab_id"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        prev_job="<JOBID_${ab_id}>"
    else
        job_id="$("${cmd[@]}")"
        job_id="${job_id%%;*}"
        echo "Submitted ${ab_id} (${run_name}): job_id=${job_id}"
        prev_job="$job_id"
    fi
    submitted=$((submitted + 1))
done

if [[ "$submitted" -eq 0 ]]; then
    echo "ERROR: No ablations matched --only=${ONLY_CSV}" >&2
    exit 2
fi
echo
echo "Total jobs: $submitted (monitor with: squeue --me)"
