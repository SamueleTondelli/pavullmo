#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-lr-eos
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-lr-eos-%j.out

# Ordered Edge-of-Stability (EoS) upward LR sweep for the ~300M model on 8x B300.
#
# Phases (SWEEP_PHASE):
#   phase1a (7 runs, ~85m): Decoupled Muon LR ceiling (adamw lr=0.004, mwd=0.05, muon_mult in 1,2,4,8,1.5,3,6)
#   phase2  (4 runs, ~48m): Coupled joint LR ceiling (muon_mult=1.0, mwd=0.05, lr in 8e-3,1.6e-2,6e-3,1.2e-2)
#   phase1b (6 runs, ~72m): Muon WD slice at adamw lr=0.004 (const muon_lr*mwd=2e-4 AND high mwd=0.2)
#   all     (17 runs):      All phases sequentially (only if walltime allows)
#
# Use scripts/curiosity/submit_lr_eos_sweep.sh to queue the full 3-phase dependency chain.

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
SWEEP_PHASE="${SWEEP_PHASE:-phase1a}"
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

# Format: "phase|run_name|optimizer.lr|optimizer.muon.lr_multiplier|optimizer.muon.weight_decay"
# Ordered coarse-bracket first within each phase so EoS boundaries surface immediately.
PHASE1A_RUNS=(
    "phase1a|eos_p1a_alr4e-3_mlr1.0x_mwd0.05|0.004|1.0|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr2.0x_mwd0.05|0.004|2.0|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr4.0x_mwd0.05|0.004|4.0|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr8.0x_mwd0.05|0.004|8.0|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr1.5x_mwd0.05|0.004|1.5|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr3.0x_mwd0.05|0.004|3.0|0.05"
    "phase1a|eos_p1a_alr4e-3_mlr6.0x_mwd0.05|0.004|6.0|0.05"
)

PHASE2_RUNS=(
    "phase2|eos_p2_jlr8e-3_mwd0.05|0.008|1.0|0.05"
    "phase2|eos_p2_jlr1.6e-2_mwd0.05|0.016|1.0|0.05"
    "phase2|eos_p2_jlr6e-3_mwd0.05|0.006|1.0|0.05"
    "phase2|eos_p2_jlr1.2e-2_mwd0.05|0.012|1.0|0.05"
)

PHASE1B_RUNS=(
    "phase1b|eos_p1b_alr4e-3_mlr2.0x_mwd0.025|0.004|2.0|0.025"
    "phase1b|eos_p1b_alr4e-3_mlr4.0x_mwd0.0125|0.004|4.0|0.0125"
    "phase1b|eos_p1b_alr4e-3_mlr8.0x_mwd0.00625|0.004|8.0|0.00625"
    "phase1b|eos_p1c_alr4e-3_mlr2.0x_mwd0.2|0.004|2.0|0.2"
    "phase1b|eos_p1c_alr4e-3_mlr4.0x_mwd0.2|0.004|4.0|0.2"
    "phase1b|eos_p1c_alr4e-3_mlr8.0x_mwd0.2|0.004|8.0|0.2"
)

SELECTED_RUNS=()
case "$SWEEP_PHASE" in
    phase1a) SELECTED_RUNS=("${PHASE1A_RUNS[@]}") ;;
    phase2)  SELECTED_RUNS=("${PHASE2_RUNS[@]}") ;;
    phase1b) SELECTED_RUNS=("${PHASE1B_RUNS[@]}") ;;
    all)     SELECTED_RUNS=("${PHASE1A_RUNS[@]}" "${PHASE2_RUNS[@]}" "${PHASE1B_RUNS[@]}") ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected phase1a, phase2, phase1b, or all)." >&2
        exit 2
        ;;
esac

FILTERED_RUNS=()
for entry in "${SELECTED_RUNS[@]}"; do
    IFS='|' read -r _phase run_name _lr _mult _mwd <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    FILTERED_RUNS+=("$entry")
done
if (( ${#FILTERED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched SWEEP_PHASE='$SWEEP_PHASE' RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

STATUS_FILE="$JOB_SCRATCH/eos_sweep_manifest.tsv"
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

echo "=== CURIOSITY 300M EDGE-OF-STABILITY LR SWEEP ==="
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
    IFS='|' read -r phase run_name lr muon_mult muon_wd <<< "${FILTERED_RUNS[$idx]}"
    run_num=$((idx + 1))
    echo
    echo "=== [$run_num/${#FILTERED_RUNS[@]}] $run_name (phase=$phase lr=$lr muon_mult=$muon_mult mwd=$muon_wd) ==="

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

    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$run_name" "$lr" "$muon_mult" "$muon_wd" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

SUMMARY_CSV="$(dirname "$RUNS_CSV")/eos_sweep_summary_${SWEEP_PHASE}_${SLURM_JOB_ID:-local}.csv"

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


def last_val(series: list[tuple[int, float]] | None) -> float | None:
    if not series:
        return None
    return series[-1][1]


def max_val(series: list[tuple[int, float]] | None) -> float | None:
    vals = [v for _, v in (series or []) if math.isfinite(v)]
    return max(vals) if vals else None


def min_val(series: list[tuple[int, float]] | None) -> float | None:
    vals = [v for _, v in (series or []) if math.isfinite(v)]
    return min(vals) if vals else None


def fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, spec)


rows = []
any_ok = False
for line in status_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    phase, run_name, lr, muon_mult, mwd, rc_s = line.split("\t")
    rc = int(rc_s)
    if rc == 0:
        any_ok = True
    scalars = load_scalars(output_dir / run_name / "tensorboard")
    tloss = scalars.get("train/loss", [])
    last_step = tloss[-1][0] if tloss else 0
    vloss = scalars.get("validation/loss")
    row = {
        "phase": phase,
        "run_name": run_name,
        "adamw_lr": lr,
        "muon_lr_mult": muon_mult,
        "muon_lr": f"{float(lr) * float(muon_mult):.6g}",
        "muon_wd": mwd,
        "status": "OK" if rc == 0 else f"FAILED(exit={rc})",
        "last_step": last_step,
        "val_end": fmt(last_val(vloss), ".5f"),
        "val_min": fmt(min_val(vloss), ".5f"),
        "clip_frac": fmt(last_val(scalars.get("train/clip_fraction")), ".4f"),
        "peak_kappa": fmt(max_val(scalars.get("eos/taylor_overshoot_ratio")), ".3f"),
        "peak_precond_sdir": fmt(max_val(scalars.get("eos/preconditioned_directional_sharpness")), ".3f"),
        "peak_hess_all": fmt(max_val(scalars.get("eos/hessian_lambda_max")), ".2f"),
        "peak_hess_muon": fmt(max_val(scalars.get("eos/hessian_muon_lambda_max")), ".2f"),
        "peak_adamw_ratio": fmt(max_val(scalars.get("eos/adamw_precond_sharpness_ratio")), ".3f"),
        "min_muon_g_m_cos": fmt(min_val(scalars.get("momentum/muon/grad_momentum_cosine")), ".3f"),
        "min_adamw_g_m_cos": fmt(min_val(scalars.get("momentum/adamw/grad_exp_avg_cosine")), ".3f"),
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

print("\n=== EDGE-OF-STABILITY LR SWEEP SUMMARY ===")
header = (
    f"{'Run':34} {'Status':14} {'Step':>5} {'ValEnd':>8} {'Clip':>7} "
    f"{'MaxKappa':>8} {'MaxSPre':>8} {'HessAll':>8} {'HessMuon':>8} {'AdmRatio':>8} "
    f"{'MinMCos':>8} {'MinACos':>8} {'PNorm':>7} {'ENorm':>7}"
)
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['run_name']:34} {r['status']:14} {r['last_step']:>5} {r['val_end']:>8} {r['clip_frac']:>7} "
        f"{r['peak_kappa']:>8} {r['peak_precond_sdir']:>8} {r['peak_hess_all']:>8} {r['peak_hess_muon']:>8} {r['peak_adamw_ratio']:>8} "
        f"{r['min_muon_g_m_cos']:>8} {r['min_adamw_g_m_cos']:>8} {r['end_pnorm']:>7} {r['end_enorm']:>7}"
    )
print(f"\nSaved EoS sweep summary CSV to {summary_csv}")
sys.exit(0 if any_ok else 1)
PY

echo "=== POST-SWEEP STORAGE ==="
du -sh "$HOME" || true
