#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-res-arch
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=01:15:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-residual-arch-%j.out

# Wave 4C (8x B300): Residual architecture A/B/C sweep (standard vs block_attnres vs mhc).
#   arch300m (3 runs, 300M @ 1596 steps): standard, block_attnres (6 blocks), mhc (4 streams)
#   arch50m  (3 runs,  50M @ 1766 steps): standard, block_attnres (3 blocks), mhc (4 streams)
#   all      (6 runs): both scales sequentially
#
# Runs inspect_attention_sinks.py on each completed checkpoint before optional checkpoint cleanup
# and writes residual_arch_summary_<phase>_<jobid>.csv.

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

SWEEP_PHASE="${SWEEP_PHASE:-arch300m}"
TRAIN_DATASET="${TRAIN_DATASET:-fineweb2-hq-filter/train_full}"
VAL_DATASET="${VAL_DATASET:-fineweb2-hq-filter/validation}"
MAX_STEPS="${MAX_STEPS:-0}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-1}"
DIAGNOSTICS_INTERVAL="${DIAGNOSTICS_INTERVAL:-50}"
EOS_PROBE_INTERVAL="${EOS_PROBE_INTERVAL:-50}"
HESSIAN_PROBE_INTERVAL="${HESSIAN_PROBE_INTERVAL:-150}"
HESSIAN_POWER_ITERS="${HESSIAN_POWER_ITERS:-10}"
HESSIAN_PROBE_BATCH_SIZE="${HESSIAN_PROBE_BATCH_SIZE:-4}"
ACTIVATION_PROBE_INTERVAL="${ACTIVATION_PROBE_INTERVAL:-150}"
ACTIVATION_PROBE_BATCH_SIZE="${ACTIVATION_PROBE_BATCH_SIZE:-4}"
RUN_LR="${RUN_LR:-0.012}"
RUN_MWD="${RUN_MWD:-0.05}"
RUN_NLM="${RUN_NLM:-1.0}"
RUN_ADJUST_LR_FN="${RUN_ADJUST_LR_FN:-match_rms_adamw}"
RUN_HYPERBALL="${RUN_HYPERBALL:-false}"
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

# Format: "phase|preset|extends|run_name|residual_kind|attnres_blocks|mhc_streams|mhc_iters|per_gpu_bs|nominal_steps"
RUNS_300M=(
    "arch300m|curiosity_300m_eos_sweep_config||res_w4_300m_standard|standard|6|4|20|128|1596"
    "arch300m|curiosity_300m_eos_sweep_config||res_w4_300m_block_attnres|block_attnres|6|4|20|128|1596"
    "arch300m|curiosity_300m_eos_sweep_config||res_w4_300m_mhc4|mhc|6|4|20|128|1596"
)

RUNS_50M=(
    "arch50m|olmicro_50m_config|curiosity_olmicro_scaling_config|res_w4_50m_standard|standard|3|4|20|64|1766"
    "arch50m|olmicro_50m_config|curiosity_olmicro_scaling_config|res_w4_50m_block_attnres|block_attnres|3|4|20|64|1766"
    "arch50m|olmicro_50m_config|curiosity_olmicro_scaling_config|res_w4_50m_mhc4|mhc|3|4|20|64|1766"
)

SELECTED_RUNS=()
case "$SWEEP_PHASE" in
    arch300m) SELECTED_RUNS=("${RUNS_300M[@]}") ;;
    arch50m)  SELECTED_RUNS=("${RUNS_50M[@]}") ;;
    all)      SELECTED_RUNS=("${RUNS_300M[@]}" "${RUNS_50M[@]}") ;;
    *)
        echo "ERROR: Invalid SWEEP_PHASE='$SWEEP_PHASE' (expected arch300m, arch50m, or all)." >&2
        exit 2
        ;;
esac

FILTERED_RUNS=()
for entry in "${SELECTED_RUNS[@]}"; do
    IFS='|' read -r _p _cfg _ext run_name _rk _ab _ms _mi _bs _st <<< "$entry"
    if [[ -n "$RUN_FILTER" && ! "$run_name" =~ $RUN_FILTER ]]; then
        continue
    fi
    FILTERED_RUNS+=("$entry")
done
if (( ${#FILTERED_RUNS[@]} == 0 )); then
    echo "ERROR: No runs matched SWEEP_PHASE='$SWEEP_PHASE' RUN_FILTER='$RUN_FILTER'." >&2
    exit 2
fi

STATUS_FILE="$JOB_SCRATCH/residual_arch_manifest.tsv"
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

echo "=== WAVE 4C: RESIDUAL ARCHITECTURE A/B/C SWEEP ==="
echo "Host:          $(hostname -s)"
echo "Phase:         $SWEEP_PHASE (${#FILTERED_RUNS[@]} runs)"
echo "Datasets:      $DATASET_DIR ($TRAIN_DATASET / $VAL_DATASET)"
echo "Output dir:    $OUTPUT_DIR"
echo "Opt settings:  lr=$RUN_LR adj=$RUN_ADJUST_LR_FN mwd=$RUN_MWD nlm=$RUN_NLM hyperball=$RUN_HYPERBALL"
echo "GPUs (nproc):  $NPROC_PER_NODE (strategy=$STRATEGY)"
nvidia-smi -L

for idx in "${!FILTERED_RUNS[@]}"; do
    IFS='|' read -r phase preset ext_preset run_name residual_kind attnres_blocks mhc_streams mhc_iters per_gpu_bs nominal_steps <<< "${FILTERED_RUNS[$idx]}"
    run_num=$((idx + 1))
    steps_eff="$nominal_steps"
    if [[ "$MAX_STEPS" -gt 0 ]]; then
        steps_eff="$MAX_STEPS"
    fi
    eval_interval=149
    if [[ "$steps_eff" -le "$eval_interval" ]]; then
        eval_interval="$steps_eff"
    fi

    per_gpu_bs_eff="$per_gpu_bs"
    grad_accum_eff="$GRAD_ACCUM_STEPS"
    if [[ "$residual_kind" != "standard" && "$per_gpu_bs_eff" -ge 64 && $(( per_gpu_bs_eff % 2 )) -eq 0 ]]; then
        per_gpu_bs_eff=$(( per_gpu_bs_eff / 2 ))
        grad_accum_eff=$(( grad_accum_eff * 2 ))
    fi

    echo
    echo "=== [$run_num/${#FILTERED_RUNS[@]}] $run_name (phase=$phase residual=$residual_kind per_gpu_bs=$per_gpu_bs_eff grad_accum=$grad_accum_eff steps=$steps_eff) ==="

    LAUNCH_ARGS=(--config "$preset")
    if [[ -n "$ext_preset" ]]; then
        LAUNCH_ARGS+=(--extends "$ext_preset")
    fi
    OVERRIDE_ARGS=(
        --override "name=$(toml_quote "$run_name")"
        --override "train_dataset.path=$(toml_quote "$TRAIN_DATASET")"
        --override "validation_dataset.path=$(toml_quote "$VAL_DATASET")"
        --override "runtime.dataset_dir=$(toml_quote "$DATASET_DIR")"
        --override "runtime.output_dir=$(toml_quote "$OUTPUT_DIR")"
        --override "runtime.runs_csv=$(toml_quote "$RUNS_CSV")"
        --override "model.residual_kind=$(toml_quote "$residual_kind")"
        --override "model.attnres_blocks=${attnres_blocks}"
        --override "model.mhc_streams=${mhc_streams}"
        --override "model.mhc_sinkhorn_iters=${mhc_iters}"
        --override "optimizer.lr=${RUN_LR}"
        --override "optimizer.norm_lr_multiplier=${RUN_NLM}"
        --override "optimizer.muon.adjust_lr_fn=$(toml_quote "$RUN_ADJUST_LR_FN")"
        --override "optimizer.muon.weight_decay=${RUN_MWD}"
        --override "optimizer.muon.hyperball=${RUN_HYPERBALL}"
        --override "training.batch_size=${per_gpu_bs_eff}"
        --override "training.grad_accum_steps=${grad_accum_eff}"
        --override "training.max_steps=${steps_eff}"
        --override "evaluation.interval_steps=${eval_interval}"
        --override "logging.diagnostics_interval=${DIAGNOSTICS_INTERVAL}"
        --override "logging.eos_probe_interval=${EOS_PROBE_INTERVAL}"
        --override "logging.hessian_probe_interval=${HESSIAN_PROBE_INTERVAL}"
        --override "logging.hessian_power_iters=${HESSIAN_POWER_ITERS}"
        --override "logging.hessian_probe_batch_size=${HESSIAN_PROBE_BATCH_SIZE}"
        --override "logging.activation_probe_interval=${ACTIVATION_PROBE_INTERVAL}"
        --override "logging.activation_probe_batch_size=${ACTIVATION_PROBE_BATCH_SIZE}"
        --override "distributed.strategy=$(toml_quote "$STRATEGY")"
    )
    if [[ "$steps_eff" -le 219 ]]; then
        warmup_eff=$(( steps_eff > 1 ? steps_eff - 1 : 0 ))
        OVERRIDE_ARGS+=(--override "optimizer.schedule.warmup_steps=${warmup_eff}")
    fi

    set +e
    "${LAUNCHER[@]}" "${LAUNCH_ARGS[@]}" "${OVERRIDE_ARGS[@]}" &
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
        echo "--- Inspecting attention sinks & residual RMS for $run_name ---"
        "$PYTHON_BIN" "$REPO_DIR/src/evaluation/inspect_attention_sinks.py" \
            --model "$OUTPUT_DIR/$run_name" \
            --dataset "$DATASET_DIR/$VAL_DATASET" \
            --device cuda \
            --json-out "$OUTPUT_DIR/$run_name/attention_sinks.json" || true
    fi

    if [[ "$CLEAN_CHECKPOINTS" == "1" && -d "$OUTPUT_DIR/$run_name/checkpoints" ]]; then
        rm -rf -- "$OUTPUT_DIR/$run_name/checkpoints"
    fi

    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$phase" "$run_name" "$residual_kind" "$per_gpu_bs" "$steps_eff" "$rc" >> "$STATUS_FILE"
    echo "--- Finished $run_name with exit code $rc ---"
done

SUMMARY_CSV="$(dirname "$RUNS_CSV")/residual_arch_summary_${SWEEP_PHASE}_${SLURM_JOB_ID:-local}.csv"

STATUS_FILE="$STATUS_FILE" \
OUTPUT_DIR="$OUTPUT_DIR" \
SUMMARY_CSV="$SUMMARY_CSV" \
    "$PYTHON_BIN" - <<'PY'
import csv
import json
import math
import os
import sys
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

status_file = Path(os.environ["STATUS_FILE"])
output_dir = Path(os.environ["OUTPUT_DIR"])
summary_csv = Path(os.environ["SUMMARY_CSV"])

def finite_pts(ea, tags, tag):
    if tag not in tags:
        return []
    return [(int(e.step), float(e.value)) for e in ea.Scalars(tag) if math.isfinite(e.value)]

def last_val(pts):
    return pts[-1][1] if pts else None

def max_val(pts):
    return max((v for _, v in pts), default=None)

def fmt(v, spec=".4f"):
    return "-" if (v is None or not math.isfinite(v)) else format(v, spec)

rows = []
any_ok = False
for line in status_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    phase, run_name, residual_kind, bs, steps, rc_s = line.split("\t")
    rc = int(rc_s)
    if rc == 0:
        any_ok = True
    run_dir = output_dir / run_name
    tb_dir = run_dir / "tensorboard"
    scalars = {}
    tags = set()
    if tb_dir.is_dir():
        ea = EventAccumulator(str(tb_dir), size_guidance={"scalars": 0}).Reload()
        tags = set(ea.Tags().get("scalars", []))
        vloss = finite_pts(ea, tags, "validation/loss")
        tloss = finite_pts(ea, tags, "train/loss")
        tps = finite_pts(ea, tags, "train/tokens_per_second")
        res_g = finite_pts(ea, tags, "activation/residual_growth_ratio")
        coord_dh = finite_pts(ea, tags, "coord_check/cum_delta_h_ratio_mean")
        max_alg = finite_pts(ea, tags, "attention/max_logit_global")
        pos0 = finite_pts(ea, tags, "attention/sink_pos0_mean")
        pnorm = finite_pts(ea, tags, "diagnostics/parameter_norm")
        last_step = tloss[-1][0] if tloss else 0
        val_end = last_val(vloss)
        val_min = min((v for _, v in vloss), default=None)
        med_tps = sorted(v for _, v in tps)[len(tps) // 2] if tps else None
    else:
        last_step = 0
        val_end = val_min = med_tps = res_g = coord_dh = max_alg = pos0 = pnorm = None

    sink_path = run_dir / "attention_sinks.json"
    sink_bos = grad_sink = None
    if sink_path.is_file():
        sdata = json.loads(sink_path.read_text(encoding="utf-8")).get("global", {})
        sink_bos = sdata.get("sink_bos_start_mean")
        grad_sink = sdata.get("max_grad_sink_ratio")

    rows.append({
        "phase": phase,
        "run_name": run_name,
        "residual_kind": residual_kind,
        "per_gpu_bs": bs,
        "status": "OK" if rc == 0 else f"FAILED(exit={rc})",
        "last_step": last_step,
        "val_end": fmt(val_end, ".5f"),
        "val_min": fmt(val_min, ".5f"),
        "med_tps": fmt(med_tps, ".0f"),
        "res_growth": fmt(last_val(res_g) if isinstance(res_g, list) else None, ".2f"),
        "coord_dh": fmt(last_val(coord_dh) if isinstance(coord_dh, list) else None, ".3f"),
        "max_logit": fmt(max_val(max_alg) if isinstance(max_alg, list) else None, ".2f"),
        "sink_pos0": fmt(last_val(pos0) if isinstance(pos0, list) else None, ".4f"),
        "sink_bos": fmt(sink_bos, ".4f"),
        "grad_sink_ratio": fmt(grad_sink, ".2f"),
        "end_pnorm": fmt(last_val(pnorm) if isinstance(pnorm, list) else None, ".1f"),
    })

if rows:
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

print("\n=== WAVE-4C RESIDUAL ARCHITECTURE SUMMARY ===")
hdr = f"{'Run':26} {'Residual':14} {'Status':12} {'ValEnd':>8} {'TPS':>8} {'ResGr':>6} {'dH':>6} {'MaxLog':>6} {'Pos0':>6} {'BOS':>6} {'R_GS':>6}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(
        f"{r['run_name']:26} {r['residual_kind']:14} {r['status']:12} {r['val_end']:>8} "
        f"{r['med_tps']:>8} {r['res_growth']:>6} {r['coord_dh']:>6} {r['max_logit']:>6} "
        f"{r['sink_pos0']:>6} {r['sink_bos']:>6} {r['grad_sink_ratio']:>6}"
    )
print(f"\nSaved Wave-4C summary CSV to {summary_csv}")
sys.exit(0 if any_ok else 1)
PY
