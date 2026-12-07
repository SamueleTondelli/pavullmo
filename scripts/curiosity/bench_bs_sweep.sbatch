#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-bs-sweep
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b300:4
#SBATCH --time=00:30:00
#SBATCH --output=slurm-bs-sweep-%j.out

# Submit 4-GPU DDP sweep (default, leaves 4 GPUs free on a shared 8-GPU node):
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/bs-sweep-4gpu-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
#
# Submit 1-GPU baseline sweep:
#   sbatch --gres=gpu:b300:1 --cpus-per-task=8 -o "$HOME/logs/slurm/bs-sweep-1gpu-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
#
# Submit 8-GPU full-node DDP sweep (when the whole node is free):
#   sbatch --gres=gpu:b300:8 --cpus-per-task=64 -o "$HOME/logs/slurm/bs-sweep-8gpu-%j.out" scripts/curiosity/bench_bs_sweep.sbatch
#
# Optional overrides via --export=ALL,...:
#   CONFIG=curiosity_300m_smoke_config TRAIN_DATASET=fw2hq_smoke_train VAL_DATASET=fw2hq_smoke_val
#   BATCH_SIZES="16 32 64 128" GRAD_ACCUM_STEPS=1 BENCH_STEPS=25 WARMUP_STEPS=5
#   THROUGHPUT_INTERVAL=5 NPROC_PER_NODE=4 COMPILE_MODEL=true SEQ_LEN_OVERRIDE=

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
require_compute_node
resolve_team_dir
setup_job_scratch
configure_b300_triton

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$PYTHON_BIN" || ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: Python/torchrun environment missing under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
    exit 1
fi

CONFIG="${CONFIG:-curiosity_300m_smoke_config}"
TRAIN_DATASET="${TRAIN_DATASET:-fw2hq_smoke_train}"
VAL_DATASET="${VAL_DATASET:-fw2hq_smoke_val}"
BATCH_SIZES="${BATCH_SIZES:-16 32 64 128}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
BENCH_STEPS="${BENCH_STEPS:-25}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
THROUGHPUT_INTERVAL="${THROUGHPUT_INTERVAL:-5}"
ALLOCATED_GPUS="$(detect_allocated_gpus)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$ALLOCATED_GPUS}"
COMPILE_MODEL="${COMPILE_MODEL:-true}"
SEQ_LEN_OVERRIDE="${SEQ_LEN_OVERRIDE:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE GRAD_ACCUM_STEPS BENCH_STEPS THROUGHPUT_INTERVAL OMP_NUM_THREADS; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
if (( NPROC_PER_NODE < 1 || NPROC_PER_NODE > ALLOCATED_GPUS )); then
    echo "ERROR: NPROC_PER_NODE ($NPROC_PER_NODE) must be within 1..$ALLOCATED_GPUS allocated GPUs." >&2
    exit 2
fi
if [[ ! "$WARMUP_STEPS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: WARMUP_STEPS ($WARMUP_STEPS) must be a non-negative integer." >&2
    exit 2
fi
if [[ -n "$SEQ_LEN_OVERRIDE" && ! "$SEQ_LEN_OVERRIDE" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: SEQ_LEN_OVERRIDE ($SEQ_LEN_OVERRIDE) must be a positive integer." >&2
    exit 2
fi
if [[ "$COMPILE_MODEL" != "true" && "$COMPILE_MODEL" != "false" ]]; then
    echo "ERROR: COMPILE_MODEL ($COMPILE_MODEL) must be 'true' or 'false'." >&2
    exit 2
fi

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

if [[ "$NPROC_PER_NODE" -eq 1 ]]; then
    STRATEGY="${DISTRIBUTED_STRATEGY:-none}"
    LAUNCHER=("$PYTHON_BIN" "$REPO_DIR/src/pavullmo/pretrain.py")
else
    STRATEGY="${DISTRIBUTED_STRATEGY:-ddp}"
    LAUNCHER=("$TORCHRUN_BIN" --standalone "--nproc_per_node=$NPROC_PER_NODE" "$REPO_DIR/src/pavullmo/pretrain.py")
fi
if [[ "$STRATEGY" != "none" && "$STRATEGY" != "ddp" ]]; then
    echo "ERROR: DISTRIBUTED_STRATEGY ($STRATEGY) must be 'none' or 'ddp'." >&2
    exit 2
fi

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

BENCH_ROOT="$JOB_SCRATCH/bench_runs"
BENCH_RUNS_CSV="$BENCH_ROOT/bench_internal_runs.csv"
mkdir -p "$BENCH_ROOT" "$CURIOSITY_TEAM_DIR/results"

IFS=$', \t\n' read -r -a RAW_BATCH_SIZES <<< "$BATCH_SIZES"
VALID_BATCH_SIZES=()
for bs_item in "${RAW_BATCH_SIZES[@]}"; do
    [[ -z "$bs_item" ]] && continue
    if [[ ! "$bs_item" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: Invalid batch size entry '$bs_item' in BATCH_SIZES='$BATCH_SIZES'; expected positive integers." >&2
        exit 2
    fi
    VALID_BATCH_SIZES+=("$bs_item")
done
if (( ${#VALID_BATCH_SIZES[@]} == 0 )); then
    echo "ERROR: BATCH_SIZES must contain at least one positive integer." >&2
    exit 2
fi
NORMALIZED_BATCH_SIZES="${VALID_BATCH_SIZES[*]}"

echo "=== CURIOSITY BATCH-SIZE THROUGHPUT SWEEP ==="
echo "Host:              $(hostname -s)"
echo "Config:            $CONFIG"
echo "Datasets:          train=$TRAIN_DATASET val=$VAL_DATASET"
echo "GPUs (nproc):      $NPROC_PER_NODE (strategy=$STRATEGY)"
echo "Batch sizes:       $NORMALIZED_BATCH_SIZES (grad_accum=$GRAD_ACCUM_STEPS)"
echo "Steps:             $BENCH_STEPS (warmup=$WARMUP_STEPS, window=$THROUGHPUT_INTERVAL)"
echo "compile_model:     $COMPILE_MODEL"
echo "TRITON_PTXAS_PATH: ${TRITON_PTXAS_PATH:-<bundled>}"
nvidia-smi -L

for bs in "${VALID_BATCH_SIZES[@]}"; do
    run_name="bs_${bs}"
    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "runtime.dataset_dir=$(toml_quote "${CURIOSITY_TEAM_DIR}/datasets/tokens")"
        --override "runtime.output_dir=$(toml_quote "${BENCH_ROOT}")"
        --override "runtime.runs_csv=$(toml_quote "${BENCH_RUNS_CSV}")"
        --override "training.batch_size=${bs}"
        --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
        --override "training.max_steps=${BENCH_STEPS}"
        --override "optimizer.schedule.warmup_steps=${WARMUP_STEPS}"
        --override "checkpoint.interval_steps=0"
        --override "checkpoint.save_training_state=false"
        --override "evaluation.interval_steps=${BENCH_STEPS}"
        --override "evaluation.steps=8"
        --override "logging.diagnostics_interval=${BENCH_STEPS}"
        --override "logging.throughput_interval_steps=${THROUGHPUT_INTERVAL}"
        --override "runtime.compile_model=${COMPILE_MODEL}"
        --override "distributed.strategy=$(toml_quote "$STRATEGY")"
    )
    if [[ -n "$SEQ_LEN_OVERRIDE" ]]; then
        OVERRIDE_ARGS+=(--override "model.seq_len=${SEQ_LEN_OVERRIDE}")
    fi

    echo
    echo "--- Running sweep batch_size=${bs} (${NPROC_PER_NODE} GPUs, grad_accum=${GRAD_ACCUM_STEPS}) ---"
    set +e
    "${LAUNCHER[@]}" --config "$CONFIG" "${OVERRIDE_ARGS[@]}"
    rc=$?
    set -e
    printf '%s\n' "$rc" > "$BENCH_ROOT/status_${bs}.txt"
    rm -rf "$BENCH_ROOT/$run_name/checkpoints"
    echo "--- Finished batch_size=${bs} with exit code ${rc} ---"
done

SUMMARY_CSV="$CURIOSITY_TEAM_DIR/results/bench_bs_sweep_ngpu${NPROC_PER_NODE}_${SLURM_JOB_ID:-local}.csv"

BENCH_ROOT="$BENCH_ROOT" \
BATCH_LIST="$NORMALIZED_BATCH_SIZES" \
NPROC_PER_NODE="$NPROC_PER_NODE" \
THROUGHPUT_INTERVAL="$THROUGHPUT_INTERVAL" \
SUMMARY_CSV="$SUMMARY_CSV" \
    "$PYTHON_BIN" - <<'PY'
import csv
import os
import statistics
import sys
import tomllib
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

bench_root = Path(os.environ["BENCH_ROOT"])
batch_sizes = [int(x) for x in os.environ["BATCH_LIST"].split() if x.strip()]
nproc = int(os.environ["NPROC_PER_NODE"])
throughput_interval = int(os.environ["THROUGHPUT_INTERVAL"])
summary_csv = Path(os.environ["SUMMARY_CSV"])

rows = []
any_ok = False
for bs in batch_sizes:
    status_file = bench_root / f"status_{bs}.txt"
    rc = int(status_file.read_text().strip()) if status_file.is_file() else -1
    run_dir = bench_root / f"bs_{bs}"
    cfg_path = run_dir / "config.toml"
    tb_dir = run_dir / "tensorboard"

    seq_len = None
    grad_accum = None
    if cfg_path.is_file():
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        seq_len = int(cfg["model"]["seq_len"])
        grad_accum = int(cfg["training"]["grad_accum_steps"])

    median_tps = None
    max_tps = None
    per_gpu_tps = None
    ms_per_step = None
    peak_gib = None

    if tb_dir.is_dir():
        ea = EventAccumulator(str(tb_dir)).Reload()
        tags = set(ea.Tags().get("scalars", []))
        if "train/tokens_per_second" in tags:
            points = [(e.step, float(e.value)) for e in ea.Scalars("train/tokens_per_second")]
            steady = [val for step, val in points if step > throughput_interval]
            vals = steady if steady else [val for _, val in points]
            if vals:
                median_tps = statistics.median(vals)
                max_tps = max(vals)
                per_gpu_tps = median_tps / nproc
                if seq_len is not None and grad_accum is not None and median_tps > 0:
                    global_tokens_step = bs * grad_accum * nproc * seq_len
                    ms_per_step = (global_tokens_step / median_tps) * 1000.0
        if "runtime/cuda_peak_allocated_bytes" in tags:
            peaks = [float(e.value) for e in ea.Scalars("runtime/cuda_peak_allocated_bytes")]
            if peaks:
                peak_gib = max(peaks) / (2**30)

    status_str = "OK" if rc == 0 else f"FAILED(exit={rc})"
    if rc == 0:
        any_ok = True
    rows.append(
        {
            "batch_size_per_gpu": bs,
            "nproc": nproc,
            "grad_accum_steps": grad_accum if grad_accum is not None else "",
            "seq_len": seq_len if seq_len is not None else "",
            "global_tokens_per_step": (
                bs * grad_accum * nproc * seq_len
                if seq_len is not None and grad_accum is not None
                else ""
            ),
            "median_tok_per_s": f"{median_tps:.1f}" if median_tps is not None else "",
            "max_tok_per_s": f"{max_tps:.1f}" if max_tps is not None else "",
            "per_gpu_tok_per_s": f"{per_gpu_tps:.1f}" if per_gpu_tps is not None else "",
            "ms_per_step": f"{ms_per_step:.2f}" if ms_per_step is not None else "",
            "peak_vram_gib": f"{peak_gib:.2f}" if peak_gib is not None else "",
            "status": status_str,
        }
    )

FIELDNAMES = [
    "batch_size_per_gpu",
    "nproc",
    "grad_accum_steps",
    "seq_len",
    "global_tokens_per_step",
    "median_tok_per_s",
    "max_tok_per_s",
    "per_gpu_tok_per_s",
    "ms_per_step",
    "peak_vram_gib",
    "status",
]
summary_csv.parent.mkdir(parents=True, exist_ok=True)
with summary_csv.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
    writer.writeheader()
    writer.writerows(rows)

print("\n=== BATCH-SIZE SWEEP SUMMARY ===")
header = (
    f"{'BS/GPU':>6} {'GlobalTok/Step':>14} {'Median tok/s':>13} "
    f"{'Max tok/s':>12} {'Per-GPU tok/s':>14} {'ms/step':>9} {'Peak GiB':>9} {'Status'}"
)
print(header)
print("-" * len(header))
for r in rows:
    print(
        f"{r['batch_size_per_gpu']:>6} {str(r['global_tokens_per_step'] or '-'):>14} "
        f"{(r['median_tok_per_s'] or '-'):>13} {(r['max_tok_per_s'] or '-'):>12} "
        f"{(r['per_gpu_tok_per_s'] or '-'):>14} {(r['ms_per_step'] or '-'):>9} "
        f"{(r['peak_vram_gib'] or '-'):>9} {r['status']}"
    )
print(f"\nSaved sweep summary CSV to {summary_csv}")
sys.exit(0 if any_ok else 1)
PY

echo "=== POST-SWEEP STORAGE ==="
du -sh "$HOME"
