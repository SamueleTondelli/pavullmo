#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-lr-norm-wd
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-lr-norm-wd-%j.out

# Phase-3 Curiosity 8x B300 sweep targeting the two primary findings from the
# v1 Edge-of-Stability (EoS) sweep:
#   1. RMSNorm preconditioned sharpness (> 2.0 on plateau, <= 88.4% of ||g||^2
#      at lr=0.016) -> test optimizer.norm_lr_multiplier in {0.1667, 0.25, 0.3333, 0.5}.
#   2. Unified muon_lr * mwd decay law (sweet spot 2e-4..6e-4; >= 8e-4 over-decays)
#      -> scale optimizer.muon.weight_decay down as coupled LR rises to 0.012-0.048.
#
# Phases (SWEEP_PHASE):
#   norm_wd   (6 runs, ~75m): Unblock coupled LR 0.012-0.024 + 2x2 factorial at 0.016
#   ratio_nlm (6 runs, ~75m): Relax norm_lr_multiplier & test muon.lr_multiplier
#   cliff     (4 runs, ~50m): Optional high-LR EoS cliff probes (0.024-0.048)
#   all       (16 runs):      All phases sequentially (only if walltime allows)
#
# Example submission (cic-zketb):
#   DATASET_DIR=/home/cic-zketb/smoke_work/datasets/tokens \
#   OUTPUT_DIR=/home/cic-zketb/smoke_work/runs \
#   RUNS_CSV=/home/cic-zketb/smoke_work/results/pretrain_runs.csv \
#   TRAIN_DATASET=fw2hq_full_train \
#   VAL_DATASET=fw2hq_full_val \
#   MAX_STEPS=1596 \
#     bash scripts/curiosity/submit_lr_norm_wd_sweep.sh --dry-run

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

# shellcheck disable=SC1091
source "$REPO_DIR/scripts/curiosity/common.sh"
if ! declare -F detect_allocated_gpus >/dev/null 2>&1; then
    detect_allocated_gpus() {
        local count=""
        if command -v nvidia-smi >/dev/null 2>&1; then
            count="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || true)"
            if [[ "$count" =~ ^[1-9][0-9]*$ ]]; then
                printf '%s\n' "$count"
                return 0
            fi
        fi
        if [[ "${SLURM_GPUS_ON_NODE:-}" =~ ([1-9][0-9]*)$ ]]; then
            printf '%s\n' "${BASH_REMATCH[1]}"
            return 0
        fi
        printf '1\n'
    }
fi
require_compute_node
resolve_team_dir_optional
setup_job_scratch
configure_b300_triton

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$PYTHON_BIN" || ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: python/torchrun not found under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
    exit 1
fi

CONFIG="${CONFIG:-curiosity_300m_eos_sweep_config}"
SWEEP_PHASE="${SWEEP_PHASE:-norm_wd}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"
MAX_STEPS="${MAX_STEPS:-0}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-30}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-30}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-150}"
HESSIAN_POWER_ITERS="${HESSIAN_POWER_ITERS:-10}"
HESSIAN_PROBE_BATCH_SIZE="${HESSIAN_PROBE_BATCH_SIZE:-4}"
CLEAN_CHECKPOINTS="${CLEAN_CHECKPOINTS:-1}"
RUN_FILTER="${RUN_FILTER:-}"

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

if [[ -z "${OUTPUT_DIR:-}" ]]; then
    if [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR" && -w "$CURIOSITY_TEAM_DIR" ]]; then
        OUTPUT_DIR="$CURIOSITY_TEAM_DIR/runs"
    else
        OUTPUT_DIR="$REPO_DIR/artifacts/runs"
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
    echo "Override DATASET_DIR / TRAIN_DATASET if your artifacts are stored elsewhere." >&2
    exit 1
fi
if [[ ! -f "$DATASET_DIR/$VAL_DATASET/metadata.json" ]]; then
    echo "ERROR: Validation dataset artifact missing: $DATASET_DIR/$VAL_DATASET/metadata.json" >&2
    echo "Override DATASET_DIR / VAL_DATASET if your artifacts are stored elsewhere." >&2
    exit 1
fi

ALLOCATED_GPUS="$(detect_allocated_gpus)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$ALLOCATED_GPUS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE OMP_NUM_THREADS DIAGNOSTICS_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
for nonneg_var in MAX_STEPS EOS_PROBE_INTERVAL HESSIAN_PROBE_INTERVAL; do
    if [[ ! "${!nonneg_var}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: ${nonneg_var} (${!nonneg_var}) must be a non-negative integer." >&2
        exit 2
    fi
done
if (( NPROC_PER_NODE < 1 || NPROC_PER_NODE > ALLOCATED_GPUS )); then
    echo "ERROR: NPROC_PER_NODE ($NPROC_PER_NODE) must be within 1..$ALLOCATED_GPUS allocated GPUs." >&2
    exit 2
fi
if [[ "$CLEAN_CHECKPOINTS" != "0" && "$CLEAN_CHECKPOINTS" != "1" ]]; then
    echo "ERROR: CLEAN_CHECKPOINTS ($CLEAN_CHECKPOINTS) must be 0 or 1." >&2
    exit 2
fi
if [[ "$NPROC_PER_NODE" -eq 1 ]]; then
    STRATEGY="${DISTRIBUTED_STRATEGY:-none}"
    LAUNCHER=("$PYTHON_BIN" "$REPO_DIR/src/pavullmo/pretrain.py")
else
    STRATEGY="${DISTRIBUTED_STRATEGY:-ddp}"
    LAUNCHER=("$TORCHRUN_BIN" --standalone "--nproc_per_node=$NPROC_PER_NODE" "$REPO_DIR/src/pavullmo/pretrain.py")
fi
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

mkdir -p "$OUTPUT_DIR" "$(dirname "$RUNS_CSV")"

toml_quote() {
    local val="$1"
    if [[ "$val" == *$'\n'* || "$val" == *$'\r'* ]]; then
        echo "ERROR: Override value cannot contain newlines." >&2
        exit 2
    fi
    val="${val//\\/\\\\}"
    val="${val//\"/\\\"}"
    printf '"%s"' "$val"
}

# Format: "phase|run_name|optimizer.lr|optimizer.muon.lr_multiplier|optimizer.norm_lr_multiplier|optimizer.muon.weight_decay"
# Ordered highest-leverage causal tests first within each phase.
NORM_WD_RUNS=(
    "norm_wd|eos_p3a_jlr1.2e-2_nlm0.33_mwd0.05|0.012|1.0|0.3333|0.05"
    "norm_wd|eos_p3a_jlr1.6e-2_nlm0.25_mwd0.025|0.016|1.0|0.25|0.025"
    "norm_wd|eos_p3a_jlr2.4e-2_nlm0.17_mwd0.02|0.024|1.0|0.1667|0.02"
    "norm_wd|eos_p3a_jlr1.6e-2_nlm0.25_mwd0.05|0.016|1.0|0.25|0.05"
    "norm_wd|eos_p3a_jlr1.6e-2_nlm1.0_mwd0.025|0.016|1.0|1.0|0.025"
    "norm_wd|eos_p3a_jlr1.2e-2_nlm0.33_mwd0.035|0.012|1.0|0.3333|0.035"
)

RATIO_NLM_RUNS=(
    "ratio_nlm|eos_p3b_jlr1.2e-2_nlm0.5_mwd0.035|0.012|1.0|0.5|0.035"
    "ratio_nlm|eos_p3b_jlr1.6e-2_nlm0.5_mwd0.025|0.016|1.0|0.5|0.025"
    "ratio_nlm|eos_p3b_jlr2.4e-2_nlm0.25_mwd0.02|0.024|1.0|0.25|0.02"
    "ratio_nlm|eos_p3b_jlr1.2e-2_mlr0.75x_nlm0.33_mwd0.045|0.012|0.75|0.3333|0.045"
    "ratio_nlm|eos_p3b_jlr1.2e-2_mlr1.5x_nlm0.33_mwd0.022|0.012|1.5|0.3333|0.022"
    "ratio_nlm|eos_p3b_jlr1.6e-2_mlr0.75x_nlm0.25_mwd0.035|0.016|0.75|0.25|0.035"
)

CLIFF_RUNS=(
    "cliff|eos_p3c_jlr2.4e-2_nlm1.0_mwd0.02|0.024|1.0|1.0|0.02"
    "cliff|eos_p3c_jlr3.2e-2_nlm0.125_mwd0.015|0.032|1.0|0.125|0.015"
    "cliff|eos_p3c_jlr4.8e-2_nlm0.083_mwd0.01|0.048|1.0|0.0833|0.01"
    "cliff|eos_p3c_jlr3.2e-2_nlm1.0_mwd0.015|0.032|1.0|1.0|0.015"
)

SELECTED_RUNS=()
case "$SWEEP_PHASE" in
    norm_wd)   SELECTED_RUNS=("${NORM_WD_RUNS[@]}") ;;
    ratio_nlm) SELECTED_RUNS=("${RATIO_NLM_RUNS[@]}") ;;
    cliff)     SELECTED_RUNS=("${CLIFF_RUNS[@]}") ;;
    all)       SELECTED_RUNS=("${NORM_WD_RUNS[@]}" "${RATIO_NLM_RUNS[@]}" "${CLIFF_RUNS[@]}") ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected norm_wd, ratio_nlm, cliff, or all)." >&2
        exit 2
        ;;
esac

FILTERED_RUNS=()
for entry in "${SELECTED_RUNS[@]}"; do
    IFS='|' read -r _phase run_name _lr _muon_mult _norm_mult _mwd <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    FILTERED_RUNS+=("$entry")
done
if (( ${#FILTERED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched SWEEP_PHASE='$SWEEP_PHASE' RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

STATUS_FILE="$JOB_SCRATCH/eos_norm_wd_manifest.tsv"
: > "$STATUS_FILE"

ACTIVE_PID=""
forward_signal() {
    local sig="$1"
    echo "[signal] Received SIG${sig}; forwarding to active launcher (pid=${ACTIVE_PID:-none})" >&2
    if [[ -n "$ACTIVE_PID" ]]; then
        kill "-${sig}" "$ACTIVE_PID" 2>/dev/null || true
    fi
}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

echo "=== CURIOSITY 300M PHASE-3 NORM_LR + SCALED MWD SWEEP ==="
echo "Host:                 $(hostname -s)"
echo "Phase:                $SWEEP_PHASE (${#FILTERED_RUNS[@]} runs)"
echo "Config preset:        $CONFIG"
echo "Datasets:             $DATASET_DIR ($TRAIN_DATASET / $VAL_DATASET)"
echo "Output dir:           $OUTPUT_DIR"
echo "Runs CSV:             $RUNS_CSV"
echo "GPUs (nproc):         $NPROC_PER_NODE (strategy=$STRATEGY)"
echo "Probes:               diag=$DIAGNOSTICS_INTERVAL eos=$EOS_PROBE_INTERVAL hess=$HESSIAN_PROBE_INTERVAL (iters=$HESSIAN_POWER_ITERS bs=$HESSIAN_PROBE_BATCH_SIZE)"
echo "Max steps override:   $MAX_STEPS (0 = full 1 epoch)"
echo "Clean checkpoints:    $CLEAN_CHECKPOINTS"
echo "TRITON_PTXAS_PATH:    ${TRITON_PTXAS_PATH:-<bundled>}"
nvidia-smi -L

for idx in "${!FILTERED_RUNS[@]}"; do
    IFS='|' read -r phase run_name lr muon_mult norm_mult muon_wd <<< "${FILTERED_RUNS[$idx]}"
    run_num=$((idx + 1))
    echo
    echo "=== [$run_num/${#FILTERED_RUNS[@]}] $run_name (phase=$phase lr=$lr muon_mult=$muon_mult norm_mult=$norm_mult mwd=$muon_wd) ==="

    if [[ -e "$OUTPUT_DIR/$run_name" ]]; then
        echo "[warn] Output directory already exists; pretrain.py will reuse/overwrite events in $OUTPUT_DIR/$run_name"
    fi

    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "runtime.dataset_dir=$(toml_quote "$DATASET_DIR")"
        --override "runtime.output_dir=$(toml_quote "$OUTPUT_DIR")"
        --override "runtime.runs_csv=$(toml_quote "$RUNS_CSV")"
        --override "optimizer.lr=${lr}"
        --override "optimizer.muon.lr_multiplier=${muon_mult}"
        --override "optimizer.norm_lr_multiplier=${norm_mult}"
        --override "optimizer.muon.weight_decay=${muon_wd}"
        --override "training.max_steps=${MAX_STEPS}"
        --override "logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL}"
        --override "logging.eos_probe_interval=${EOS_PROBE_INTERVAL}"
        --override "logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL}"
        --override "logging.hessian_power_iters=${HESSIAN_POWER_ITERS}"
        --override "logging.hessian_probe_batch_size=${HESSIAN_PROBE_BATCH_SIZE}"
        --override "distributed.strategy=$(toml_quote "$STRATEGY")"
    )

    set +e
    "${LAUNCHER[@]}" --config "$CONFIG" "${OVERRIDE_ARGS[@]}" &
    ACTIVE_PID=$!
    wait "$ACTIVE_PID"
    rc=$?
    while kill -0 "$ACTIVE_PID" 2>/dev/null; do
        wait "$ACTIVE_PID"
        rc=$?
    done
    ACTIVE_PID=""
    set -e

    if [[ "$CLEAN_CHECKPOINTS" == "1" && -d "$OUTPUT_DIR/$run_name/checkpoints" ]]; then
        rm -rf -- "$OUTPUT_DIR/$run_name/checkpoints"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$phase" "$run_name" "$lr" "$muon_mult" "$norm_mult" "$muon_wd" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

SUMMARY_CSV="$(dirname "$RUNS_CSV")/eos_norm_wd_summary_${SWEEP_PHASE}_${SLURM_JOB_ID:-local}.csv"

STATUS_FILE="$STATUS_FILE" \
OUTPUT_DIR="$OUTPUT_DIR" \
SUMMARY_CSV="$SUMMARY_CSV" \
    "$PYTHON_BIN" - <<'PY'
import csv
import math
import os
import sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

status_file = Path(os.environ["STATUS_FILE"])
output_dir = Path(os.environ["OUTPUT_DIR"])
summary_csv = Path(os.environ["SUMMARY_CSV"])


def load_scalars(tb_dir: Path) -> dict[str, list[tuple[int, float]]]:
    if not tb_dir.is_dir():
        return {}
    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    return {t: [(int(e.step), float(e.value)) for e in ea.Scalars(t)] for t in tags}


def finite_pts(series: list[tuple[int, float]] | None) -> list[tuple[int, float]]:
    return [(s, v) for s, v in (series or []) if math.isfinite(v)]


def detect_plateau_window(lr_series: list[tuple[int, float]] | None) -> tuple[int, int, int, int]:
    pts = finite_pts(lr_series)
    if pts:
        peak_lr = max(v for _, v in pts)
        if peak_lr > 0.0:
            plateau_steps = [s for s, v in pts if v >= 0.999 * peak_lr]
            if plateau_steps and (max(plateau_steps) - min(plateau_steps)) >= 150:
                plat_end_raw = max(plateau_steps)
                plat_lo = max(min(plateau_steps) + 80, 300)
                plat_hi = plat_end_raw - 50
                if plat_hi >= plat_lo:
                    late_lo = int(plat_lo + 0.6 * (plat_hi - plat_lo))
                    return plat_lo, plat_hi, plat_end_raw, late_lo
    return 300, 1260, 1320, 900


def last_val(series: list[tuple[int, float]] | None) -> float | None:
    pts = finite_pts(series)
    return pts[-1][1] if pts else None


def min_val(series: list[tuple[int, float]] | None) -> float | None:
    pts = finite_pts(series)
    return min((v for _, v in pts), default=None)


def win_vals(series: list[tuple[int, float]] | None, lo: int, hi: int) -> list[float]:
    return [v for s, v in finite_pts(series) if lo <= s <= hi]


def win_mean(series: list[tuple[int, float]] | None, lo: int, hi: int, scale: float = 1.0) -> float | None:
    vals = win_vals(series, lo, hi)
    return (sum(vals) / len(vals)) * scale if vals else None


def win_max(series: list[tuple[int, float]] | None, lo: int, hi: int) -> float | None:
    vals = win_vals(series, lo, hi)
    return max(vals) if vals else None


def compute_norm_g2_pct(
    gn_series: list[tuple[int, float]] | None,
    gt_series: list[tuple[int, float]] | None,
    lo: int,
    hi: int,
) -> float | None:
    gn_win = [(s, v) for s, v in finite_pts(gn_series) if lo <= s <= hi]
    gt_win = [(s, v) for s, v in finite_pts(gt_series) if lo <= s <= hi]
    if not gn_win or not gt_win:
        return None
    gt_map = {s: v for s, v in gt_win if v > 0.0}
    matched = [100.0 * (gn * gn) / (gt_map[s] * gt_map[s]) for s, gn in gn_win if s in gt_map]
    if matched:
        return sum(matched) / len(matched)
    gn_mean = sum(v for _, v in gn_win) / len(gn_win)
    gt_mean = sum(v for _, v in gt_win) / len(gt_win)
    if gt_mean > 0.0:
        return 100.0 * (gn_mean * gn_mean) / (gt_mean * gt_mean)
    return None


def fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, spec)


rows = []
any_ok = False
for line in status_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    phase, run_name, lr, muon_mult, norm_mult, mwd, rc_s = line.split("\t")
    rc = int(rc_s)
    if rc == 0:
        any_ok = True

    scalars = load_scalars(output_dir / run_name / "tensorboard")
    tloss = finite_pts(scalars.get("train/loss"))
    last_step = tloss[-1][0] if tloss else 0
    plat_lo, plat_hi, plat_end_raw, late_lo = detect_plateau_window(scalars.get("train/learning_rate"))

    vloss = finite_pts(scalars.get("validation/loss"))
    pre_cd_pts = [v for s, v in vloss if s <= plat_end_raw]
    val_pre_cd = pre_cd_pts[-1] if pre_cd_pts else None
    val_end = vloss[-1][1] if vloss else None
    val_min = min((v for _, v in vloss), default=None)
    cd_drop = (
        val_pre_cd - val_end
        if val_pre_cd is not None and val_end is not None and last_step > plat_end_raw
        else None
    )

    muon_lr_f = float(lr) * float(muon_mult)
    norm_lr_f = float(lr) * float(norm_mult)
    mwd_f = float(mwd)

    row = {
        "phase": phase,
        "run_name": run_name,
        "adamw_lr": lr,
        "muon_lr_mult": muon_mult,
        "muon_lr": f"{muon_lr_f:.6g}",
        "norm_lr_mult": norm_mult,
        "norm_lr": f"{norm_lr_f:.6g}",
        "muon_wd": mwd,
        "muon_lr_x_mwd": f"{muon_lr_f * mwd_f:.6g}",
        "status": "OK" if rc == 0 else f"FAILED(exit={rc})",
        "last_step": last_step,
        "val_pre_cd": fmt(val_pre_cd, ".5f"),
        "val_end": fmt(val_end, ".5f"),
        "val_min": fmt(val_min, ".5f"),
        "cd_drop": fmt(cd_drop, ".5f"),
        "clip_frac": fmt(last_val(scalars.get("train/clip_fraction")), ".4f"),
        "plat_kap_mean": fmt(win_mean(scalars.get("eos/taylor_overshoot_ratio"), plat_lo, plat_hi), ".3f"),
        "plat_sPr_mean": fmt(win_mean(scalars.get("eos/preconditioned_directional_sharpness"), plat_lo, plat_hi), ".3f"),
        "plat_sNm_mean": fmt(win_mean(scalars.get("eos/groups/norms/preconditioned_directional_sharpness"), plat_lo, plat_hi), ".3f"),
        "plat_sNm_max": fmt(win_max(scalars.get("eos/groups/norms/preconditioned_directional_sharpness"), plat_lo, plat_hi), ".3f"),
        "plat_nm_g2_pct": fmt(compute_norm_g2_pct(scalars.get("gradient_groups/norms"), scalars.get("train/gradient_norm"), late_lo, plat_hi), ".1f"),
        "plat_nm_m_over_g": fmt(win_mean(scalars.get("momentum/adamw_groups/norms/exp_avg_to_grad_norm"), plat_lo, plat_hi), ".3f"),
        "plat_cg_nrm": fmt(win_mean(scalars.get("parameter_groups/norms/consecutive_grad_cosine"), plat_lo, plat_hi), ".3f"),
        "plat_mu_ang_mrad": fmt(win_mean(scalars.get("optimizer/muon/angular_step"), plat_lo, plat_hi, scale=1000.0), ".2f"),
        "plat_nm_ang_mrad": fmt(win_mean(scalars.get("parameter_groups/norms/angular_step"), plat_lo, plat_hi, scale=1000.0), ".3f"),
        "plat_hess_all": fmt(win_mean(scalars.get("eos/hessian_lambda_max"), plat_lo, plat_hi), ".2f"),
        "plat_hess_muon": fmt(win_mean(scalars.get("eos/hessian_muon_lambda_max"), plat_lo, plat_hi), ".2f"),
        "plat_adamw_ratio": fmt(win_mean(scalars.get("eos/adamw_precond_sharpness_ratio"), plat_lo, plat_hi), ".3f"),
        "end_pnorm": fmt(last_val(scalars.get("diagnostics/parameter_norm")), ".1f"),
        "end_enorm": fmt(last_val(scalars.get("diagnostics/embedding_norm")), ".1f"),
    }
    rows.append(row)

fieldnames = list(rows[0].keys()) if rows else []
if fieldnames:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

print("\n=== PHASE-3 NORM_LR + SCALED MWD SWEEP SUMMARY ===")
header = (
    f"{'Run':44} {'Status':14} {'Step':>5} {'ValPre':>8} {'ValEnd':>8} {'CdDrop':>8} "
    f"{'Kap_m':>6} {'sNm_m':>6} {'sNm_x':>6} {'Nm%g2':>6} {'NmM/G':>6} {'cgNrm':>7} "
    f"{'MuAng':>6} {'NmAng':>6} {'PNorm':>7} {'ENorm':>6}"
)
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['run_name']:44} {r['status']:14} {r['last_step']:>5} {r['val_pre_cd']:>8} {r['val_end']:>8} {r['cd_drop']:>8} "
        f"{r['plat_kap_mean']:>6} {r['plat_sNm_mean']:>6} {r['plat_sNm_max']:>6} {r['plat_nm_g2_pct']:>6} {r['plat_nm_m_over_g']:>6} {r['plat_cg_nrm']:>7} "
        f"{r['plat_mu_ang_mrad']:>6} {r['plat_nm_ang_mrad']:>6} {r['end_pnorm']:>7} {r['end_enorm']:>6}"
    )
print(f"\nSaved Phase-3 EoS sweep summary CSV to {summary_csv}")
sys.exit(0 if any_ok else 1)
PY

echo "=== POST-SWEEP STORAGE ==="
du -sh "$HOME" || true
