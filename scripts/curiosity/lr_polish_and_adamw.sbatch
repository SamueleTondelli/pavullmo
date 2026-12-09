#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-eos-p4
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-eos-p4-%j.out

# Wave 1 Curiosity 8x B300 sweep:
#   polish         (6 runs, ~75m): Winning neighborhood around lr in {0.012, 0.016},
#                                  nlm in {1.0, 1.5}, lr*mwd in {4e-4, 6e-4}, mlr in {0.75, 1.0}
#   adamw_muon_var (6 runs, ~75m): 300M tuned AdamW LR curve (1e-3..4e-3, wd=0.1)
#                                  plus Muon adjust_lr_fn (original vs spectral_mup)
#   all            (12 runs):      Both phases sequentially
#
# Example submission:
#   DATASET_DIR=/home/cic-zketb/smoke_work/datasets/tokens \
#   OUTPUT_DIR=/home/cic-zketb/smoke_work/runs \
#   RUNS_CSV=/home/cic-zketb/smoke_work/results/pretrain_runs.csv \
#   TRAIN_DATASET=fw2hq_full_train VAL_DATASET=fw2hq_full_val MAX_STEPS=1596 \
#     bash scripts/curiosity/submit_lr_polish_and_adamw.sh --dry-run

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
SWEEP_PHASE="${SWEEP_PHASE:-polish}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"
MAX_STEPS="${MAX_STEPS:-0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-30}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-30}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-150}"
HESSIAN_POWER_ITERS="${HESSIAN_POWER_ITERS:-10}"
HESSIAN_PROBE_BATCH_SIZE="${HESSIAN_PROBE_BATCH_SIZE:-4}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-150}"
ACTIVATION_PROBE_BATCH_SIZE="${ACTIVATION_PROBE_BATCH_SIZE:-4}"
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
    exit 1
fi
if [[ ! -f "$DATASET_DIR/$VAL_DATASET/metadata.json" ]]; then
    echo "ERROR: Validation dataset artifact missing: $DATASET_DIR/$VAL_DATASET/metadata.json" >&2
    exit 1
fi

filter_healthy_gpus "$PYTHON_BIN" "${NPROC_PER_NODE:-}"
ALLOCATED_GPUS="$(detect_allocated_gpus)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$ALLOCATED_GPUS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE OMP_NUM_THREADS DIAGNOSTICS_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE ACTIVATION_PROBE_BATCH_SIZE; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
for nonneg_var in MAX_STEPS EOS_PROBE_INTERVAL HESSIAN_PROBE_INTERVAL ACTIVATION_PROBE_INTERVAL; do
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

# Format: "phase|run_name|optimizer.kind|optimizer.muon.adjust_lr_fn|optimizer.lr|optimizer.muon.lr_multiplier|optimizer.norm_lr_multiplier|optimizer.muon.weight_decay|optimizer.adamw.weight_decay"
POLISH_RUNS=(
    "polish|eos_p4a_jlr1.6e-2_nlm1.0_mwd0.0375|muon_adamw|match_rms_adamw|0.016|1.0|1.0|0.0375|0.0"
    "polish|eos_p4a_jlr1.2e-2_nlm1.5_mwd0.05|muon_adamw|match_rms_adamw|0.012|1.0|1.5|0.05|0.0"
    "polish|eos_p4a_jlr1.2e-2_nlm1.0_mwd0.035|muon_adamw|match_rms_adamw|0.012|1.0|1.0|0.035|0.0"
    "polish|eos_p4a_jlr1.6e-2_mlr0.75x_nlm1.0_mwd0.05|muon_adamw|match_rms_adamw|0.016|0.75|1.0|0.05|0.0"
    "polish|eos_p4a_jlr1.6e-2_nlm1.5_mwd0.0375|muon_adamw|match_rms_adamw|0.016|1.0|1.5|0.0375|0.0"
    "polish|eos_p4a_jlr1.2e-2_mlr0.75x_nlm1.0_mwd0.05|muon_adamw|match_rms_adamw|0.012|0.75|1.0|0.05|0.0"
)

ADAMW_MUON_VAR_RUNS=(
    "adamw_muon_var|eos_p4b_adamw_lr1e-3_wd0.1|adamw|match_rms_adamw|0.001|1.0|1.0|0.0|0.1"
    "adamw_muon_var|eos_p4b_adamw_lr2e-3_wd0.1|adamw|match_rms_adamw|0.002|1.0|1.0|0.0|0.1"
    "adamw_muon_var|eos_p4b_adamw_lr3e-3_wd0.1|adamw|match_rms_adamw|0.003|1.0|1.0|0.0|0.1"
    "adamw_muon_var|eos_p4b_adamw_lr4e-3_wd0.1|adamw|match_rms_adamw|0.004|1.0|1.0|0.0|0.1"
    "adamw_muon_var|eos_p4b_muon_orig_jlr1.2e-2_mwd0.05|muon_adamw|original|0.012|1.0|1.0|0.05|0.0"
    "adamw_muon_var|eos_p4b_muon_specmup_jlr1.2e-2_mwd0.05|muon_adamw|spectral_mup|0.012|1.0|1.0|0.05|0.0"
)

SELECTED_RUNS=()
case "$SWEEP_PHASE" in
    polish)         SELECTED_RUNS=("${POLISH_RUNS[@]}") ;;
    adamw_muon_var) SELECTED_RUNS=("${ADAMW_MUON_VAR_RUNS[@]}") ;;
    all)            SELECTED_RUNS=("${POLISH_RUNS[@]}" "${ADAMW_MUON_VAR_RUNS[@]}") ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected polish, adamw_muon_var, or all)." >&2
        exit 2
        ;;
esac

FILTERED_RUNS=()
for entry in "${SELECTED_RUNS[@]}"; do
    IFS='|' read -r _phase run_name _kind _adj _lr _mlr _nlm _mwd _awd <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    FILTERED_RUNS+=("$entry")
done
if (( ${#FILTERED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched SWEEP_PHASE='$SWEEP_PHASE' RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

STATUS_FILE="$JOB_SCRATCH/eos_polish_manifest.tsv"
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

echo "=== CURIOSITY 300M WAVE-1 POLISH + ADAMW/MUON-VARIANT SWEEP ==="
echo "Host:                 $(hostname -s)"
echo "Phase:                $SWEEP_PHASE (${#FILTERED_RUNS[@]} runs)"
echo "Config preset:        $CONFIG"
echo "Datasets:             $DATASET_DIR ($TRAIN_DATASET / $VAL_DATASET)"
echo "Output dir:           $OUTPUT_DIR"
echo "Runs CSV:             $RUNS_CSV"
echo "GPUs (nproc):         $NPROC_PER_NODE (strategy=$STRATEGY)"
echo "Probes:               diag=$DIAGNOSTICS_INTERVAL eos=$EOS_PROBE_INTERVAL hess=$HESSIAN_PROBE_INTERVAL act=$ACTIVATION_PROBE_INTERVAL"
echo "Max steps override:   $MAX_STEPS (0 = full 1 epoch)"
nvidia-smi -L

for idx in "${!FILTERED_RUNS[@]}"; do
    IFS='|' read -r phase run_name opt_kind adjust_lr_fn lr muon_mult norm_mult muon_wd adamw_wd <<< "${FILTERED_RUNS[$idx]}"
    run_num=$((idx + 1))
    echo
    echo "=== [$run_num/${#FILTERED_RUNS[@]}] $run_name (phase=$phase kind=$opt_kind adj=$adjust_lr_fn lr=$lr mlr=$muon_mult nlm=$norm_mult mwd=$muon_wd awd=$adamw_wd) ==="

    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "runtime.dataset_dir=$(toml_quote "$DATASET_DIR")"
        --override "runtime.output_dir=$(toml_quote "$OUTPUT_DIR")"
        --override "runtime.runs_csv=$(toml_quote "$RUNS_CSV")"
        --override "optimizer.kind=$(toml_quote "$opt_kind")"
        --override "optimizer.lr=${lr}"
        --override "optimizer.muon.adjust_lr_fn=$(toml_quote "$adjust_lr_fn")"
        --override "optimizer.muon.lr_multiplier=${muon_mult}"
        --override "optimizer.norm_lr_multiplier=${norm_mult}"
        --override "optimizer.muon.weight_decay=${muon_wd}"
        --override "optimizer.adamw.weight_decay=${adamw_wd}"
        --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
        --override "training.max_steps=${MAX_STEPS}"
        --override "logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL}"
        --override "logging.eos_probe_interval=${EOS_PROBE_INTERVAL}"
        --override "logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL}"
        --override "logging.hessian_power_iters=${HESSIAN_POWER_ITERS}"
        --override "logging.hessian_probe_batch_size=${HESSIAN_PROBE_BATCH_SIZE}"
        --override "logging.activation_probe_interval=${ACTIVATION_PROBE_INTERVAL}"
        --override "logging.activation_probe_batch_size=${ACTIVATION_PROBE_BATCH_SIZE}"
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

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$phase" "$run_name" "$opt_kind" "$adjust_lr_fn" "$lr" "$muon_mult" "$norm_mult" "$muon_wd" "$adamw_wd" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

SUMMARY_CSV="$(dirname "$RUNS_CSV")/eos_polish_summary_${SWEEP_PHASE}_${SLURM_JOB_ID:-local}.csv"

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


def max_val(series: list[tuple[int, float]] | None) -> float | None:
    pts = finite_pts(series)
    return max((v for _, v in pts), default=None)


def win_mean(series: list[tuple[int, float]] | None, lo: int, hi: int) -> float | None:
    vals = [v for s, v in finite_pts(series) if lo <= s <= hi]
    return (sum(vals) / len(vals)) if vals else None


def compute_g2_pct(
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
    return (100.0 * (gn_mean * gn_mean) / (gt_mean * gt_mean)) if gt_mean > 0.0 else None


def fmt(val: float | None, spec: str = ".4f") -> str:
    return "-" if (val is None or not math.isfinite(val)) else format(val, spec)


rows = []
any_ok = False
for line in status_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    phase, run_name, opt_kind, adjust_lr_fn, lr, mlr, nlm, mwd, awd, rc_s = line.split("\t")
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
    cd_drop = (val_pre_cd - val_end) if (val_pre_cd is not None and val_end is not None and last_step > plat_end_raw) else None
    gt = scalars.get("train/gradient_norm")

    row = {
        "phase": phase,
        "run_name": run_name,
        "optimizer_kind": opt_kind,
        "adjust_lr_fn": adjust_lr_fn,
        "lr": lr,
        "muon_lr_mult": mlr,
        "norm_lr_mult": nlm,
        "muon_wd": mwd,
        "adamw_wd": awd,
        "status": "OK" if rc == 0 else f"FAILED(exit={rc})",
        "last_step": last_step,
        "val_pre_cd": fmt(val_pre_cd, ".5f"),
        "val_end": fmt(val_end, ".5f"),
        "cd_drop": fmt(cd_drop, ".5f"),
        "plat_kap_mean": fmt(win_mean(scalars.get("eos/taylor_overshoot_ratio"), plat_lo, plat_hi), ".3f"),
        "plat_sNm_mean": fmt(win_mean(scalars.get("eos/groups/norms/preconditioned_directional_sharpness"), plat_lo, plat_hi), ".3f"),
        "plat_nm_g2_pct": fmt(compute_g2_pct(scalars.get("gradient_groups/norms"), gt, late_lo, plat_hi), ".1f"),
        "plat_qk_nm_g2_pct": fmt(compute_g2_pct(scalars.get("gradient_groups/qk_norm"), gt, late_lo, plat_hi), ".1f"),
        "plat_blk_nm_g2_pct": fmt(compute_g2_pct(scalars.get("gradient_groups/block_norm"), gt, late_lo, plat_hi), ".1f"),
        "plat_fin_nm_g2_pct": fmt(compute_g2_pct(scalars.get("gradient_groups/final_norm"), gt, late_lo, plat_hi), ".1f"),
        "max_attn_logit": fmt(max_val(scalars.get("attention/max_logit_global")), ".2f"),
        "sink_pos0_end": fmt(last_val(scalars.get("attention/sink_pos0_mean")), ".4f"),
        "coord_cum_dh": fmt(last_val(scalars.get("coord_check/cum_delta_h_ratio_mean")), ".3f"),
        "end_pnorm": fmt(last_val(scalars.get("diagnostics/parameter_norm")), ".1f"),
        "end_enorm": fmt(last_val(scalars.get("diagnostics/embedding_norm")), ".1f"),
    }
    rows.append(row)

if rows:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

print("\n=== WAVE-1 POLISH + ADAMW/MUON-VARIANT SUMMARY ===")
header = (
    f"{'Run':44} {'Status':14} {'Step':>5} {'ValPre':>8} {'ValEnd':>8} {'CdDrop':>8} "
    f"{'Kap':>5} {'sNm':>5} {'Nm%':>5} {'QK%':>5} {'Blk%':>5} {'Fin%':>5} "
    f"{'MaxLog':>6} {'Pos0':>6} {'dH':>5} {'PNorm':>7} {'ENorm':>6}"
)
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['run_name']:44} {r['status']:14} {r['last_step']:>5} {r['val_pre_cd']:>8} {r['val_end']:>8} {r['cd_drop']:>8} "
        f"{r['plat_kap_mean']:>5} {r['plat_sNm_mean']:>5} {r['plat_nm_g2_pct']:>5} {r['plat_qk_nm_g2_pct']:>5} {r['plat_blk_nm_g2_pct']:>5} {r['plat_fin_nm_g2_pct']:>5} "
        f"{r['max_attn_logit']:>6} {r['sink_pos0_end']:>6} {r['coord_cum_dh']:>5} {r['end_pnorm']:>7} {r['end_enorm']:>6}"
    )
print(f"\nSaved Wave-1 summary CSV to {summary_csv}")
sys.exit(0 if any_ok else 1)
PY
