#!/usr/bin/env bash
#SBATCH --job-name=midtrain-sweep
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b300:4
#SBATCH --mem=429000
#SBATCH --time=06:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-midtrain-sweep-%j.out
#SBATCH --error=slurm-midtrain-sweep-%j.err

# 6-run full-dataset 4K YaRN midtraining sweep from 261215_pretrain_nodecay
# (300M Peri-LN Clean, tokv2 16k, WSD no-decay plateau at lr=6e-3, muon=1.2e-2).
#
# Hardware / batch parity with pretraining:
#   - 4x B300 DDP, seq_len=4096, batch_size=32/GPU, grad_accum_steps=2
#   - Global batch = 4 * 32 * 2 * 4096 = 1,048,576 tokens/step (exact 1 MiTok match)
#   - Dataset: tokens/midtrain_4k_tokv2_train (492,181 blocks -> 1,922 steps, ~2.015B tok)
#   - Est. walltime: ~39 min/run x 6 runs ~= 4h00m (budgeted 6h00m)
#
# Sweep matrix (3 peak LRs x 2 WSD decay_fractions = 6 runs):
#   Base checkpoint finishes on the WSD plateau (decay_fraction=0.0) at:
#     AdamW/norm lr = 6e-3, Muon lr = 1.2e-2 (lr_multiplier=2.0), muon wd = 0.05, z_loss = 1e-4.
#   We keep muon.lr_multiplier=2.0, norm_lr_multiplier=1.0, muon.weight_decay=0.05, z_loss=1e-4,
#   and sweep:
#     - optimizer.lr in {6e-3 (1.0x), 4e-3 (0.67x), 2e-3 (0.33x)}  -> Muon {1.2e-2, 8e-3, 4e-3}
#     - optimizer.schedule.decay_fraction in {1.0 (pure cooldown), 0.5 (1B plateau + 1B cooldown)}
#   Ordered so the first 3 runs already span LR step-down and schedule shape at matched LR integral
#   (lr=6e-3 df=1.0 and lr=4e-3 df=0.5 both have integrated avg AdamW LR = 3e-3).
#
# Usage:
#   # Preview exact commands on login node:
#   DRY_RUN=1 bash scripts/curiosity/midtrain_sweep.sbatch
#
#   # Submit full 6-run sweep on Curiosity (once 261215_pretrain_nodecay finishes):
#   sbatch scripts/curiosity/midtrain_sweep.sbatch
#
#   # Optional overrides:
#   #   BASE_CHECKPOINT=/path/to/step_00009737.pt sbatch scripts/curiosity/midtrain_sweep.sbatch
#   #   RUN_FILTER='df1\.0' sbatch scripts/curiosity/midtrain_sweep.sbatch

set -euo pipefail

DRY_RUN="${DRY_RUN:-0}"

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

PATHS_CONFIG="${PATHS_CONFIG:-/home/cic-wvgyc/cic-team05/configs/curiosity_midtrain.toml}"
BASE_RUN="${BASE_RUN:-$HOME/cic-team05/runs/261215_pretrain_nodecay}"
BASE_CHECKPOINT="${BASE_CHECKPOINT:-}"
TRAIN_DATASET="${TRAIN_DATASET:-tokens/midtrain_4k_tokv2_train}"
VAL_DATASET="${VAL_DATASET:-tokens/midtrain_4k_tokv2_val}"

NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
BATCH_SIZE="${BATCH_SIZE:-32}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
MAX_STEPS="${MAX_STEPS:-0}"
WARMUP_STEPS="${WARMUP_STEPS:-50}"
Z_LOSS="${Z_LOSS:-1e-4}"
EVAL_INTERVAL="${EVAL_INTERVAL:-250}"
EVAL_STEPS="${EVAL_STEPS:-14}"
RUN_FILTER="${RUN_FILTER:-}"

for numeric_var in NPROC_PER_NODE BATCH_SIZE GRAD_ACCUM_STEPS EVAL_INTERVAL EVAL_STEPS; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
for nonneg_var in MAX_STEPS WARMUP_STEPS; do
    if [[ ! "${!nonneg_var}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: ${nonneg_var} (${!nonneg_var}) must be a non-negative integer." >&2
        exit 2
    fi
done

if [[ "$DRY_RUN" != "1" ]]; then
    require_compute_node
    setup_job_scratch
    configure_b300_triton
fi

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"

if [[ "$DRY_RUN" != "1" ]]; then
    if [[ ! -x "$PYTHON_BIN" || ! -x "$TORCHRUN_BIN" ]]; then
        echo "ERROR: python/torchrun not found under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
        exit 1
    fi
fi

# Resolve latest finished checkpoint inside BASE_RUN/checkpoints when BASE_CHECKPOINT is unset.
resolve_latest_base_checkpoint() {
    local run_dir="$1"
    local ckpt_dir="$run_dir/checkpoints"
    if [[ ! -d "$ckpt_dir" ]]; then
        return 1
    fi
    local latest=""
    local candidate
    while IFS= read -r candidate; do
        [[ -n "$candidate" ]] && latest="$candidate"
    done < <(find "$ckpt_dir" -maxdepth 1 -type f -name 'step_*.pt' 2>/dev/null | LC_ALL=C sort)
    if [[ -z "$latest" ]]; then
        return 1
    fi
    printf '%s\n' "$latest"
}

if [[ -z "$BASE_CHECKPOINT" ]]; then
    if resolved_ckpt="$(resolve_latest_base_checkpoint "$BASE_RUN")"; then
        BASE_CHECKPOINT="$resolved_ckpt"
    elif [[ "$DRY_RUN" == "1" ]]; then
        BASE_CHECKPOINT="${BASE_RUN}"
    else
        echo "ERROR: No step_*.pt checkpoints found under ${BASE_RUN}/checkpoints." >&2
        echo "Wait for 261215_pretrain_nodecay to finish or set BASE_CHECKPOINT explicitly." >&2
        exit 1
    fi
fi

if [[ "$DRY_RUN" != "1" ]]; then
    if [[ ! -f "$PATHS_CONFIG" ]]; then
        echo "ERROR: Paths config not found: $PATHS_CONFIG" >&2
        exit 1
    fi
    if [[ ! -f "${BASE_RUN}/config.toml" ]]; then
        echo "ERROR: Base run config not found: ${BASE_RUN}/config.toml" >&2
        exit 1
    fi
    if [[ ! -e "$BASE_CHECKPOINT" ]]; then
        echo "ERROR: Base checkpoint not found: $BASE_CHECKPOINT" >&2
        exit 1
    fi
    if [[ ! -r "$BASE_CHECKPOINT" ]]; then
        echo "ERROR: Base checkpoint is not readable by $(id -un): $BASE_CHECKPOINT" >&2
        echo "Ask the checkpoint owner to grant group read permissions (e.g. chmod g+r ${BASE_RUN}/checkpoints/*.pt)." >&2
        exit 1
    fi

    # Validate paths config, datasets, and architectural compatibility (e.g. peri_ln / ffn_bias).
    PATHS_CONFIG="$PATHS_CONFIG" \
    BASE_CONFIG="${BASE_RUN}/config.toml" \
    TRAIN_DATASET="$TRAIN_DATASET" \
    VAL_DATASET="$VAL_DATASET" \
        "$PYTHON_BIN" - <<'PY'
import os
import sys
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "src"))
from config import ModelConfig  # noqa: E402

paths_cfg = tomllib.loads(Path(os.environ["PATHS_CONFIG"]).read_text(encoding="utf-8"))
runtime = paths_cfg.get("runtime", {})
dataset_dir = Path(runtime["dataset_dir"])
for label, rel in (
    ("train", os.environ["TRAIN_DATASET"]),
    ("validation", os.environ["VAL_DATASET"]),
):
    meta = dataset_dir / rel / "metadata.json"
    if not meta.is_file():
        raise SystemExit(f"ERROR: Missing {label} dataset metadata: {meta}")

base_cfg = tomllib.loads(Path(os.environ["BASE_CONFIG"]).read_text(encoding="utf-8"))
base_model = base_cfg.get("model", {})
missing_arch = []
if base_model.get("peri_ln", False) and "peri_ln" not in ModelConfig.model_fields:
    missing_arch.append("model.peri_ln / model.peri_ln_init")
if base_model.get("ffn_bias", True) is False and "ffn_bias" not in ModelConfig.model_fields:
    missing_arch.append("model.ffn_bias")
if missing_arch:
    raise SystemExit(
        "ERROR: Base checkpoint architecture requires fields missing from current branch "
        f"({', '.join(missing_arch)}). Merge/port Peri-LN & ffn_bias from pretrain-scaling-dgx "
        "into this branch before launching midtraining."
    )
PY

    filter_healthy_gpus "$PYTHON_BIN" "$NPROC_PER_NODE"
    ALLOCATED_GPUS="$(detect_allocated_gpus)"
    if (( NPROC_PER_NODE > ALLOCATED_GPUS )); then
        echo "ERROR: NPROC_PER_NODE ($NPROC_PER_NODE) exceeds healthy allocated GPUs ($ALLOCATED_GPUS)." >&2
        exit 2
    fi
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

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

# 6-run budget: 3 peak LRs x 2 WSD decay_fractions (preserving base muon.lr_multiplier=2.0).
# Format: "run_name|optimizer.lr|optimizer.schedule.decay_fraction|notes"
SWEEP_RUNS=(
    "mt_nd_lr6e-3_df1.0|6e-3|1.0|1.00x plateau (muon 1.2e-2), pure WSD cooldown (avg AdamW 3.0e-3)"
    "mt_nd_lr4e-3_df1.0|4e-3|1.0|0.67x plateau (muon 8.0e-3), pure WSD cooldown (avg AdamW 2.0e-3)"
    "mt_nd_lr4e-3_df0.5|4e-3|0.5|0.67x plateau (muon 8.0e-3), 1B plateau + 1B cooldown (avg AdamW 3.0e-3)"
    "mt_nd_lr6e-3_df0.5|6e-3|0.5|1.00x plateau (muon 1.2e-2), 1B plateau + 1B cooldown (avg AdamW 4.5e-3)"
    "mt_nd_lr2e-3_df1.0|2e-3|1.0|0.33x plateau (muon 4.0e-3), pure WSD cooldown (avg AdamW 1.0e-3)"
    "mt_nd_lr2e-3_df0.5|2e-3|0.5|0.33x plateau (muon 4.0e-3), 1B plateau + 1B cooldown (avg AdamW 1.5e-3)"
)

SELECTED_RUNS=()
for entry in "${SWEEP_RUNS[@]}"; do
    IFS='|' read -r run_name _lr _df _notes <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    SELECTED_RUNS+=("$entry")
done
if (( ${#SELECTED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

EXTENDS_ARG="${BASE_RUN}/config.toml;${REPO_DIR}/src/pavullmo/configs/midtrain_4k_config.toml;${REPO_DIR}/src/pavullmo/configs/ddp_config.toml"
GLOBAL_TOKENS=$(( NPROC_PER_NODE * BATCH_SIZE * GRAD_ACCUM_STEPS * 4096 ))

echo "=== CURIOSITY 4K MIDTRAINING SWEEP (FROM NO-DECAY BASE) ==="
echo "Host:             $(hostname -s)"
echo "Repo:             $REPO_DIR"
echo "Paths config:     $PATHS_CONFIG"
echo "Base run:         $BASE_RUN"
echo "Base checkpoint:  $BASE_CHECKPOINT"
echo "Train dataset:    $TRAIN_DATASET"
echo "Val dataset:      $VAL_DATASET"
echo "GPUs / batch:     ${NPROC_PER_NODE}x GPU, bs=${BATCH_SIZE}, ga=${GRAD_ACCUM_STEPS} (${GLOBAL_TOKENS} tok/step)"
echo "Schedule base:    WSD, warmup=${WARMUP_STEPS}, min_lr=0.0, z_loss=${Z_LOSS}, base muon_mult=2.0"
echo "Eval cadence:     every ${EVAL_INTERVAL} steps (${EVAL_STEPS} steps/eval)"
echo "Runs selected:    ${#SELECTED_RUNS[@]} / ${#SWEEP_RUNS[@]}"
if [[ "$DRY_RUN" != "1" ]]; then
    nvidia-smi -L
fi

ACTIVE_PID=""
forward_signal() {
    local sig="$1"
    echo "[signal] Received SIG${sig}; forwarding to active torchrun (pid=${ACTIVE_PID:-none})" >&2
    if [[ -n "$ACTIVE_PID" ]]; then
        kill "-${sig}" "$ACTIVE_PID" 2>/dev/null || true
    fi
}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

STATUS_FILE="${JOB_SCRATCH:-/tmp}/midtrain_sweep_status_${SLURM_JOB_ID:-$$}.tsv"
if [[ "$DRY_RUN" != "1" ]]; then
    : > "$STATUS_FILE"
fi

for idx in "${!SELECTED_RUNS[@]}"; do
    IFS='|' read -r run_name lr decay_fraction notes <<< "${SELECTED_RUNS[$idx]}"
    run_num=$((idx + 1))

    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "init.base_checkpoint=$(toml_quote "$BASE_CHECKPOINT")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "training.batch_size=${BATCH_SIZE}"
        --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
        --override "training.epochs=1"
        --override "training.max_steps=${MAX_STEPS}"
        --override "training.z_loss_coefficient=${Z_LOSS}"
        --override "optimizer.lr=${lr}"
        --override "optimizer.schedule.kind=\"wsd\""
        --override "optimizer.schedule.min_lr=0.0"
        --override "optimizer.schedule.warmup_steps=${WARMUP_STEPS}"
        --override "optimizer.schedule.decay_fraction=${decay_fraction}"
        --override "evaluation.interval_steps=${EVAL_INTERVAL}"
        --override "evaluation.steps=${EVAL_STEPS}"
        --override "checkpoint.interval_steps=0"
        --override "checkpoint.keep_last=1"
        --override "checkpoint.save_training_state=false"
        --override "logging.eos_probe_interval=0"
        --override "logging.hessian_probe_interval=0"
        --override "logging.activation_probe_interval=0"
    )

    CMD=(
        "$TORCHRUN_BIN"
        --standalone
        "--nproc_per_node=${NPROC_PER_NODE}"
        "$REPO_DIR/src/pavullmo/pretrain.py"
        --config "$PATHS_CONFIG"
        --extends "$EXTENDS_ARG"
        "${OVERRIDE_ARGS[@]}"
    )

    echo
    echo "=== [$run_num/${#SELECTED_RUNS[@]}] $run_name :: $notes ==="
    if [[ "$DRY_RUN" == "1" ]]; then
        printf '[dry-run]'
        printf ' %q' "${CMD[@]}"
        printf '\n'
        continue
    fi

    set +e
    "${CMD[@]}" &
    ACTIVE_PID=$!
    wait "$ACTIVE_PID"
    rc=$?
    while kill -0 "$ACTIVE_PID" 2>/dev/null; do
        wait "$ACTIVE_PID"
        rc=$?
    done
    ACTIVE_PID=""
    set -e

    printf '%s\t%s\t%s\t%s\n' "$run_name" "$lr" "$decay_fraction" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

if [[ "$DRY_RUN" == "1" ]]; then
    echo
    echo "[dry-run] Previewed ${#SELECTED_RUNS[@]} runs."
    exit 0
fi

# Print end-of-sweep summary ranked by final validation loss.
STATUS_FILE="$STATUS_FILE" \
PATHS_CONFIG="$PATHS_CONFIG" \
    "$PYTHON_BIN" - <<'PY'
import math
import os
import sys
import tomllib
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

status_file = Path(os.environ["STATUS_FILE"])
paths_cfg = tomllib.loads(Path(os.environ["PATHS_CONFIG"]).read_text(encoding="utf-8"))
output_dir = Path(paths_cfg["runtime"]["output_dir"])


def last_scalar(tb_dir: Path, tag: str) -> tuple[int, float] | None:
    if not tb_dir.is_dir():
        return None
    ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0})
    ea.Reload()
    if tag not in ea.Tags().get("scalars", []):
        return None
    pts = [(int(e.step), float(e.value)) for e in ea.Scalars(tag) if math.isfinite(e.value)]
    return pts[-1] if pts else None


def fmt(v: float | None) -> str:
    return "-" if (v is None or not math.isfinite(v)) else f"{v:.5f}"


rows = []
any_ok = False
for line in status_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    run_name, lr, df, rc_s = line.split("\t")
    rc = int(rc_s)
    if rc == 0:
        any_ok = True
    tb_dir = output_dir / run_name / "tensorboard"
    t_last = last_scalar(tb_dir, "train/loss")
    v_last = last_scalar(tb_dir, "validation/loss")
    step = t_last[0] if t_last else 0
    rows.append({
        "run_name": run_name,
        "lr": lr,
        "df": df,
        "status": "OK" if rc == 0 else f"FAILED({rc})",
        "step": step,
        "train_loss": t_last[1] if t_last else None,
        "val_loss": v_last[1] if v_last else None,
    })

rows.sort(key=lambda r: (r["val_loss"] is None, r["val_loss"] if r["val_loss"] is not None else float("inf")))

print("\n=== MIDTRAINING SWEEP SUMMARY (ranked by midtrain val loss) ===")
header = f"{'Run':24} {'LR':>6} {'DF':>4} {'Status':11} {'Step':>6} {'TrainLoss':>10} {'ValLoss':>10}"
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['run_name']:24} {r['lr']:>6} {r['df']:>4} {r['status']:11} "
        f"{r['step']:>6} {fmt(r['train_loss']):>10} {fmt(r['val_loss']):>10}"
    )
sys.exit(0 if any_ok else 1)
PY
