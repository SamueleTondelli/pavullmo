#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-olmicro-scl
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=02:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-olmicro-scaling-%j.out

# Wave 4B (8x B300): Standardized Olmicro (8x SwiGLU + 2:1 GQA + head_dim=128) IsoFLOPs ladder.
#   isoflops_small (11 runs): C1=3e16, C2=1e17, C3=3e17 across olmicro_10m..100m
#   isoflops_large ( 6 runs): C4=1e18, C5=3e18 across olmicro_25m..100m + 300m
#   all            (17 runs): both phases sequentially
#
# Per-run evaluation: after each run completes, evaluates validation loss with --include-flops
# into SCALING_CSV (default: <results_dir>/scaling_olmicro.csv) before cleanup, and when >=6 rows
# exist for SCALING_TOKENIZER, fits Chinchilla + IsoFLOPs + bootstrap + leave-largest-out.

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
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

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

EXTENDS_PRESET="${EXTENDS_PRESET:-curiosity_olmicro_scaling_config}"
SWEEP_PHASE="${SWEEP_PHASE:-isoflops_small}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"
SCALING_TOKENIZER="${SCALING_TOKENIZER:-16k_olmicro}"
MAX_STEPS="${MAX_STEPS:-0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-100}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-100}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-0}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-0}"
EVAL_INTERVAL_STEPS="${EVAL_INTERVAL_STEPS:-500}"
CLEAN_CHECKPOINTS="${CLEAN_CHECKPOINTS:-1}"
RUN_FILTER="${RUN_FILTER:-}"

LR_10M="${LR_10M:-0.012}"
LR_25M="${LR_25M:-0.012}"
LR_50M="${LR_50M:-0.012}"
LR_100M="${LR_100M:-0.012}"
LR_300M="${LR_300M:-0.012}"
MWD_10M="${MWD_10M:-0.05}"
MWD_25M="${MWD_25M:-0.05}"
MWD_50M="${MWD_50M:-0.05}"
MWD_100M="${MWD_100M:-0.05}"
MWD_300M="${MWD_300M:-0.05}"
NLM_ALL="${NLM_ALL:-1.0}"
ADJUST_LR_FN="${ADJUST_LR_FN:-match_rms_adamw}"
HYPERBALL="${HYPERBALL:-false}"
RESIDUAL_KIND="${RESIDUAL_KIND:-standard}"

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
RESULTS_DIR="$(dirname "$RUNS_CSV")"
SCALING_CSV="${SCALING_CSV:-$RESULTS_DIR/scaling_olmicro.csv}"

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
for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE OMP_NUM_THREADS DIAGNOSTICS_INTERVAL EVAL_INTERVAL_STEPS; do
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

mkdir -p "$OUTPUT_DIR" "$RESULTS_DIR"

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

lr_for_size() {
    case "$1" in
        10m)  printf '%s\n' "$LR_10M" ;;
        25m)  printf '%s\n' "$LR_25M" ;;
        50m)  printf '%s\n' "$LR_50M" ;;
        100m) printf '%s\n' "$LR_100M" ;;
        300m) printf '%s\n' "$LR_300M" ;;
        *)    echo "ERROR: Unsupported size '$1'" >&2; exit 2 ;;
    esac
}

mwd_for_size() {
    case "$1" in
        10m)  printf '%s\n' "$MWD_10M" ;;
        25m)  printf '%s\n' "$MWD_25M" ;;
        50m)  printf '%s\n' "$MWD_50M" ;;
        100m) printf '%s\n' "$MWD_100M" ;;
        300m) printf '%s\n' "$MWD_300M" ;;
        *)    echo "ERROR: Unsupported size '$1'" >&2; exit 2 ;;
    esac
}

# Format: "budget|size_tag|preset_name|run_name|per_gpu_batch_size|steps"
SMALL_RUNS=(
    "C1_3e16|10m|olmicro_10m_config|scl_olmicro_c3e16_10m|32|1549"
    "C1_3e16|25m|olmicro_25m_config|scl_olmicro_c3e16_25m|32|668"
    "C1_3e16|50m|olmicro_50m_config|scl_olmicro_c3e16_50m|32|353"
    "C2_1e17|10m|olmicro_10m_config|scl_olmicro_c1e17_10m|64|2579"
    "C2_1e17|25m|olmicro_25m_config|scl_olmicro_c1e17_25m|32|2224"
    "C2_1e17|50m|olmicro_50m_config|scl_olmicro_c1e17_50m|64|589"
    "C2_1e17|100m|olmicro_100m_config|scl_olmicro_c1e17_100m|32|593"
    "C3_3e17|10m|olmicro_10m_config|scl_olmicro_c3e17_10m|128|3868"
    "C3_3e17|25m|olmicro_25m_config|scl_olmicro_c3e17_25m|64|3338"
    "C3_3e17|50m|olmicro_50m_config|scl_olmicro_c3e17_50m|64|1766"
    "C3_3e17|100m|olmicro_100m_config|scl_olmicro_c3e17_100m|64|889"
)

LARGE_RUNS=(
    "C4_1e18|25m|olmicro_25m_config|scl_olmicro_c1e18_25m|128|5560"
    "C4_1e18|50m|olmicro_50m_config|scl_olmicro_c1e18_50m|128|2947"
    "C4_1e18|100m|olmicro_100m_config|scl_olmicro_c1e18_100m|64|2965"
    "C4_1e18|300m|300m_config|scl_olmicro_c1e18_300m|128|507"
    "C5_3e18|50m|olmicro_50m_config|scl_olmicro_c3e18_50m|128|8840"
    "C5_3e18|100m|olmicro_100m_config|scl_olmicro_c3e18_100m|128|4448"
)

SELECTED_RUNS=()
case "$SWEEP_PHASE" in
    isoflops_small) SELECTED_RUNS=("${SMALL_RUNS[@]}") ;;
    isoflops_large) SELECTED_RUNS=("${LARGE_RUNS[@]}") ;;
    all)            SELECTED_RUNS=("${SMALL_RUNS[@]}" "${LARGE_RUNS[@]}") ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected isoflops_small, isoflops_large, or all)." >&2
        exit 2
        ;;
esac

FILTERED_RUNS=()
for entry in "${SELECTED_RUNS[@]}"; do
    IFS='|' read -r _budget _size _preset run_name _bs _steps <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    FILTERED_RUNS+=("$entry")
done
if (( ${#FILTERED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched SWEEP_PHASE='$SWEEP_PHASE' RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

STATUS_FILE="$JOB_SCRATCH/scaling_olmicro_manifest.tsv"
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

echo "=== WAVE 4B: STANDARDIZED OLMICRO ISOFLOPS SCALING GRID ==="
echo "Host:             $(hostname -s)"
echo "Phase:            $SWEEP_PHASE (${#FILTERED_RUNS[@]} runs)"
echo "Extends preset:   $EXTENDS_PRESET"
echo "Scaling CSV:      $SCALING_CSV (tokenizer=$SCALING_TOKENIZER)"
echo "Datasets:         $DATASET_DIR ($TRAIN_DATASET / $VAL_DATASET)"
echo "Output dir:       $OUTPUT_DIR"
echo "GPUs (nproc):     $NPROC_PER_NODE (strategy=$STRATEGY)"
echo "Opt config:       adj=$ADJUST_LR_FN hyperball=$HYPERBALL nlm=$NLM_ALL residual=$RESIDUAL_KIND"
nvidia-smi -L

for idx in "${!FILTERED_RUNS[@]}"; do
    IFS='|' read -r budget size_tag preset run_name per_gpu_bs nominal_steps <<< "${FILTERED_RUNS[$idx]}"
    run_num=$((idx + 1))
    steps_eff="$nominal_steps"
    if [[ "$MAX_STEPS" -gt 0 ]]; then
        steps_eff="$MAX_STEPS"
    fi
    warmup_steps=$(( steps_eff / 10 ))
    if (( warmup_steps < 20 )); then warmup_steps=20; fi
    if (( warmup_steps > 219 )); then warmup_steps=219; fi
    if (( warmup_steps >= steps_eff )); then
        warmup_steps=$(( steps_eff > 1 ? steps_eff - 1 : 0 ))
    fi

    lr="$(lr_for_size "$size_tag")"
    mwd="$(mwd_for_size "$size_tag")"
    if [[ "$HYPERBALL" == "true" ]]; then
        mwd="0.0"
    fi
    exact_train_tokens=$(( per_gpu_bs * NPROC_PER_NODE * GRAD_ACCUM_STEPS * 1024 * steps_eff ))

    echo
    echo "=== [$run_num/${#FILTERED_RUNS[@]}] $run_name ($budget $preset per_gpu_bs=$per_gpu_bs accum=$GRAD_ACCUM_STEPS world=$NPROC_PER_NODE steps=$steps_eff warmup=$warmup_steps tok=$exact_train_tokens lr=$lr mwd=$mwd) ==="

    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "runtime.dataset_dir=$(toml_quote "$DATASET_DIR")"
        --override "runtime.output_dir=$(toml_quote "$OUTPUT_DIR")"
        --override "runtime.runs_csv=$(toml_quote "$RUNS_CSV")"
        --override "model.residual_kind=$(toml_quote "$RESIDUAL_KIND")"
        --override "optimizer.lr=${lr}"
        --override "optimizer.norm_lr_multiplier=${NLM_ALL}"
        --override "optimizer.muon.adjust_lr_fn=$(toml_quote "$ADJUST_LR_FN")"
        --override "optimizer.muon.weight_decay=${mwd}"
        --override "optimizer.muon.hyperball=${HYPERBALL}"
        --override "optimizer.schedule.warmup_steps=${warmup_steps}"
        --override "training.batch_size=${per_gpu_bs}"
        --override "training.grad_accum_steps=${GRAD_ACCUM_STEPS}"
        --override "training.max_steps=${steps_eff}"
        --override "evaluation.interval_steps=${EVAL_INTERVAL_STEPS}"
        --override "logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL}"
        --override "logging.eos_probe_interval=${EOS_PROBE_INTERVAL}"
        --override "logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL}"
        --override "logging.activation_probe_interval=${ACTIVATION_PROBE_INTERVAL}"
        --override "distributed.strategy=$(toml_quote "$STRATEGY")"
    )

    set +e
    "${LAUNCHER[@]}" --config "$preset" --extends "$EXTENDS_PRESET" "${OVERRIDE_ARGS[@]}" &
    ACTIVE_PID=$!
    wait "$ACTIVE_PID"
    rc=$?
    while kill -0 "$ACTIVE_PID" 2>/dev/null; do
        wait "$ACTIVE_PID"
        rc=$?
    done
    ACTIVE_PID=""
    set -e

    if [[ "$rc" -eq 0 ]]; then
        echo "--- Evaluating $run_name into $SCALING_CSV ---"
        "$PYTHON_BIN" "$REPO_DIR/src/scaling/evaluate_base.py" \
            --model "$OUTPUT_DIR/$run_name" \
            --dataset "$DATASET_DIR/$VAL_DATASET" \
            --tokenizer "$SCALING_TOKENIZER" \
            --train-tokens "$exact_train_tokens" \
            --csv "$SCALING_CSV" \
            --include-flops
    fi

    if [[ "$CLEAN_CHECKPOINTS" == "1" && -d "$OUTPUT_DIR/$run_name/checkpoints" ]]; then
        rm -rf -- "$OUTPUT_DIR/$run_name/checkpoints"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$budget" "$size_tag" "$run_name" "$per_gpu_bs" "$steps_eff" "$exact_train_tokens" "$lr" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

JOB_TAG="${SLURM_JOB_ID:-local}"
FIT_PNG="$RESULTS_DIR/scaling_olmicro_fit_${SWEEP_PHASE}_${JOB_TAG}.png"
FIT_JSON="$RESULTS_DIR/scaling_olmicro_fit_${SWEEP_PHASE}_${JOB_TAG}.json"

ROW_COUNT="$("$PYTHON_BIN" - "$SCALING_CSV" "$SCALING_TOKENIZER" <<'PY'
import csv, sys
path, tok = sys.argv[1], sys.argv[2]
try:
    with open(path, encoding="utf-8", newline="") as f:
        print(sum(1 for row in csv.DictReader(f) if row.get("tokenizer") == tok))
except FileNotFoundError:
    print(0)
PY
)"

echo
echo "=== SCALING FIT AUDIT (rows=${ROW_COUNT} for tokenizer=${SCALING_TOKENIZER}) ==="
if [[ "$ROW_COUNT" -ge 6 ]]; then
    MPLBACKEND=Agg "$PYTHON_BIN" "$REPO_DIR/src/scaling/fit_scaling.py" \
        --csv "$SCALING_CSV" \
        --tokenizer "$SCALING_TOKENIZER" \
        --isoflops \
        --bootstrap 200 \
        --leave-largest-out \
        --results-json "$FIT_JSON" \
        --output "$FIT_PNG"
else
    echo "Skipping fit_scaling.py (need >=6 rows, have $ROW_COUNT)."
fi

"$PYTHON_BIN" - "$STATUS_FILE" <<'PY'
import sys
from pathlib import Path

any_ok = False
print("\n=== WAVE-4B EXECUTION MANIFEST ===")
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    budget, size_tag, run_name, bs, steps, tok, lr, rc = line.split("\t")
    if int(rc) == 0:
        any_ok = True
    print(f"  {budget:8s} {size_tag:4s} {run_name:28s} bs={bs:>4s} steps={steps:>4s} tok={int(tok):>11,d} lr={lr} rc={rc}")
sys.exit(0 if any_ok else 1)
PY
