#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-val10b
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-val10b-%j.out

# Wave 3: Full 10B-token (~9,892-step) single-run long-horizon validation on 8x B300.
# Runs one config selected by VAL10B_RUN:
#   baseline_4e-3   : lr=0.004, mlr=1.0, nlm=1.0, mwd=0.05
#   tscaled_1.2e-2  : lr=0.012, mlr=1.0, nlm=1.0, mwd=0.008 (T-scaled T*eta*lambda ~= 0.95)
#   fixed_1.2e-2    : lr=0.012, mlr=1.0, nlm=1.0, mwd=0.05  (fixed eta*lambda = 6e-4)
#   muonh_1.2e-2    : lr=0.012, mlr=1.0, nlm=1.0, mwd=0.0, hyperball=true
#   custom          : RUN_NAME / RUN_LR / RUN_MLR / RUN_NLM / RUN_MWD / RUN_HYPERBALL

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
VAL10B_RUN="${VAL10B_RUN:-baseline_4e-3}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"
MAX_STEPS="${MAX_STEPS:-0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-500}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-100}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-100}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-500}"
HESSIAN_POWER_ITERS="${HESSIAN_POWER_ITERS:-10}"
HESSIAN_PROBE_BATCH_SIZE="${HESSIAN_PROBE_BATCH_SIZE:-4}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-250}"
ACTIVATION_PROBE_BATCH_SIZE="${ACTIVATION_PROBE_BATCH_SIZE:-4}"
CLEAN_CHECKPOINTS="${CLEAN_CHECKPOINTS:-0}"

case "$VAL10B_RUN" in
    baseline_4e-3)
        run_name="eos_w3_10b_alr4e-3_mwd0.05"
        lr="0.004"; muon_mult="1.0"; norm_mult="1.0"; muon_wd="0.05"; hyperball="false"
        ;;
    tscaled_1.2e-2)
        run_name="eos_w3_10b_jlr1.2e-2_tscaled_mwd0.008"
        lr="0.012"; muon_mult="1.0"; norm_mult="1.0"; muon_wd="0.008"; hyperball="false"
        ;;
    fixed_1.2e-2)
        run_name="eos_w3_10b_jlr1.2e-2_mwd0.05"
        lr="0.012"; muon_mult="1.0"; norm_mult="1.0"; muon_wd="0.05"; hyperball="false"
        ;;
    muonh_1.2e-2)
        run_name="eos_w3_10b_muonh_lr1.2e-2"
        lr="0.012"; muon_mult="1.0"; norm_mult="1.0"; muon_wd="0.0"; hyperball="true"
        ;;
    custom)
        if [[ -z "${RUN_NAME:-}" || -z "${RUN_LR:-}" ]]; then
            echo "ERROR: VAL10B_RUN=custom requires RUN_NAME and RUN_LR." >&2
            exit 2
        fi
        run_name="$RUN_NAME"
        lr="$RUN_LR"
        muon_mult="${RUN_MLR:-1.0}"
        norm_mult="${RUN_NLM:-1.0}"
        muon_wd="${RUN_MWD:-0.05}"
        hyperball="${RUN_HYPERBALL:-false}"
        ;;
    *)
        echo "ERROR: Invalid VAL10B_RUN='$VAL10B_RUN'." >&2
        exit 2
        ;;
esac

if [[ -z "${DATASET_DIR:-}" ]]; then
    if [[ -d "$REPO_DIR/artifacts/datasets/$TRAIN_DATASET" ]]; then
        DATASET_DIR="$REPO_DIR/artifacts/datasets"
    elif [[ -n "${CURIOSITY_TEAM_DIR:-}" && -d "$CURIOSITY_TEAM_DIR/datasets/tokens/$TRAIN_DATASET" ]]; then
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
for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE OMP_NUM_THREADS EVAL_INTERVAL_STEPS DIAGNOSTICS_INTERVAL HESSIAN_POWER_ITERS HESSIAN_PROBE_BATCH_SIZE ACTIVATION_PROBE_BATCH_SIZE; do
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

echo "=== WAVE 3: 10B-TOKEN VALIDATION RUN ==="
echo "Selector:             $VAL10B_RUN -> $run_name"
echo "Host:                 $(hostname -s)"
echo "Datasets:             $DATASET_DIR ($TRAIN_DATASET / $VAL_DATASET)"
echo "Hyperparameters:      lr=$lr mlr=$muon_mult nlm=$norm_mult mwd=$muon_wd hyperball=$hyperball"
echo "Probes:               eval=$EVAL_INTERVAL_STEPS diag=$DIAGNOSTICS_INTERVAL eos=$EOS_PROBE_INTERVAL hess=$HESSIAN_PROBE_INTERVAL act=$ACTIVATION_PROBE_INTERVAL"
echo "Max steps override:   $MAX_STEPS (0 = full epoch ~10.37B tokens)"
echo "Clean checkpoints:    $CLEAN_CHECKPOINTS"
nvidia-smi -L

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
    --override "optimizer.muon.hyperball=${hyperball}"
    --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
    --override "training.max_steps=${MAX_STEPS}"
    --override "evaluation.interval_steps=${EVAL_INTERVAL_STEPS}"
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

if [[ "$rc" -ne 0 ]]; then
    echo "ERROR: Training run '$run_name' failed with exit code $rc" >&2
    exit "$rc"
fi

echo
echo "=== POST-RUN ATTENTION SINK INSPECTION ==="
"$PYTHON_BIN" "$REPO_DIR/src/evaluation/inspect_attention_sinks.py" \
    --model "$OUTPUT_DIR/$run_name" \
    --dataset "$DATASET_DIR/$VAL_DATASET" \
    --device cuda \
    --json-out "$OUTPUT_DIR/$run_name/attention_sinks.json"

VAL10B_CSV="$(dirname "$RUNS_CSV")/val10b_summary.csv"
RUN_NAME="$run_name" \
RUN_SELECTOR="$VAL10B_RUN" \
RUN_LR="$lr" \
RUN_MLR="$muon_mult" \
RUN_NLM="$norm_mult" \
RUN_MWD="$muon_wd" \
RUN_HYPERBALL="$hyperball" \
OUTPUT_DIR="$OUTPUT_DIR" \
VAL10B_CSV="$VAL10B_CSV" \
    "$PYTHON_BIN" - <<'PY'
import csv
import math
import os
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_name = os.environ["RUN_NAME"]
output_dir = Path(os.environ["OUTPUT_DIR"])
csv_path = Path(os.environ["VAL10B_CSV"])

ea = EventAccumulator(str(output_dir / run_name / "tensorboard"), size_guidance={"scalars": 0})
ea.Reload()
tags = set(ea.Tags().get("scalars", []))

def finite_pts(tag: str) -> list[tuple[int, float]]:
    if tag not in tags:
        return []
    return [(int(e.step), float(e.value)) for e in ea.Scalars(tag) if math.isfinite(e.value)]

lr_pts = finite_pts("train/learning_rate")
peak_lr = max((v for _, v in lr_pts), default=0.0)
plateau_steps = [s for s, v in lr_pts if peak_lr > 0.0 and v >= 0.999 * peak_lr]
plat_end_raw = max(plateau_steps) if plateau_steps else 7900
plat_lo = max((min(plateau_steps) + 80) if plateau_steps else 300, 300)
plat_hi = max(plat_end_raw - 50, plat_lo)
late_lo = int(plat_lo + 0.6 * (plat_hi - plat_lo))

tloss = finite_pts("train/loss")
last_step = tloss[-1][0] if tloss else 0
cd_tail_lo = int(plat_end_raw + 0.75 * max(last_step - plat_end_raw, 1))

def mean_in(tag: str, lo: int, hi: int) -> float | None:
    vals = [v for s, v in finite_pts(tag) if lo <= s <= hi]
    return (sum(vals) / len(vals)) if vals else None

def max_in(tag: str) -> float | None:
    pts = finite_pts(tag)
    return max((v for _, v in pts), default=None)

def last_val(tag: str) -> float | None:
    pts = finite_pts(tag)
    return pts[-1][1] if pts else None

vloss = finite_pts("validation/loss")
pre_cd = [v for s, v in vloss if s <= plat_end_raw]
val_pre_cd = pre_cd[-1] if pre_cd else None
val_end = vloss[-1][1] if vloss else None
cd_drop = (val_pre_cd - val_end) if (val_pre_cd is not None and val_end is not None and last_step > plat_end_raw) else None

gn_win = [(s, v) for s, v in finite_pts("gradient_groups/norms") if late_lo <= s <= plat_hi]
gt_map = {s: v for s, v in finite_pts("train/gradient_norm") if late_lo <= s <= plat_hi and v > 0.0}
matched = [100.0 * (gn * gn) / (gt_map[s] * gt_map[s]) for s, gn in gn_win if s in gt_map]
plat_nm_g2_pct = (sum(matched) / len(matched)) if matched else None

clip_cd = mean_in("train/gradient_clipped", plat_end_raw, last_step)

def fmt(v: float | None, spec: str = ".4f") -> str:
    return "-" if (v is None or not math.isfinite(v)) else format(v, spec)

row = {
    "selector": os.environ["RUN_SELECTOR"],
    "run_name": run_name,
    "lr": os.environ["RUN_LR"],
    "muon_lr_mult": os.environ["RUN_MLR"],
    "norm_lr_mult": os.environ["RUN_NLM"],
    "muon_wd": os.environ["RUN_MWD"],
    "hyperball": os.environ["RUN_HYPERBALL"],
    "last_step": last_step,
    "val_pre_cd": fmt(val_pre_cd, ".5f"),
    "val_end": fmt(val_end, ".5f"),
    "cd_drop": fmt(cd_drop, ".5f"),
    "gt_plat": fmt(mean_in("train/gradient_norm", late_lo, plat_hi), ".4f"),
    "gt_end_cd": fmt(mean_in("train/gradient_norm", cd_tail_lo, last_step), ".4f"),
    "clip_cd_pct": fmt(clip_cd * 100.0 if clip_cd is not None else None, ".2f"),
    "plat_nm_g2_pct": fmt(plat_nm_g2_pct, ".1f"),
    "max_attn_logit": fmt(max_in("attention/max_logit_global"), ".2f"),
    "sink_pos0_end": fmt(last_val("attention/sink_pos0_mean"), ".4f"),
    "coord_cum_dh": fmt(last_val("coord_check/cum_delta_h_ratio_mean"), ".3f"),
    "residual_growth": fmt(last_val("activation/residual_growth_ratio"), ".2f"),
    "end_pnorm": fmt(last_val("diagnostics/parameter_norm"), ".1f"),
    "end_enorm": fmt(last_val("diagnostics/embedding_norm"), ".1f"),
}

csv_path.parent.mkdir(parents=True, exist_ok=True)
write_header = not csv_path.exists() or csv_path.stat().st_size == 0
with csv_path.open("a", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
    if write_header:
        writer.writeheader()
    writer.writerow(row)

print("\n=== 10B VALIDATION SUMMARY ROW ===")
for k, v in row.items():
    print(f"  {k}: {v}")
print(f"Appended 10B summary to {csv_path}")
PY

if [[ "$CLEAN_CHECKPOINTS" == "1" && -d "$OUTPUT_DIR/$run_name/checkpoints" ]]; then
    rm -rf -- "$OUTPUT_DIR/$run_name/checkpoints"
fi
