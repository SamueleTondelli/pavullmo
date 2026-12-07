#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-ddp
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:b300:8
#SBATCH --time=00:45:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-pretrain-ddp-%j.out

# Submit from ~/pavullmo with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm"
#   sbatch -o "$HOME/logs/slurm/smoke-300m-ddp-%j.out" scripts/curiosity/pretrain_ddp.sbatch \
#     --config curiosity_300m_smoke_config \
#     --override 'name=smoke_300m_ddp;train_dataset.path=fw2hq_smoke_train;validation_dataset.path=fw2hq_smoke_val'
#
# Resume example (relative paths resolve under $CURIOSITY_TEAM_DIR/runs when not in cwd):
#   sbatch -o "$HOME/logs/slurm/smoke-300m-resume-%j.out" scripts/curiosity/pretrain_ddp.sbatch \
#     --resume smoke_300m_ddp/checkpoints/step_00000030.pt \
#     --override 'name=smoke_300m_ddp_resume'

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

if [[ $# -eq 0 ]]; then
    echo "ERROR: Pass pretrain.py arguments (e.g. --config ... or --resume ...)." >&2
    echo "Usage:" >&2
    echo "  sbatch scripts/curiosity/pretrain_ddp.sbatch --config curiosity_300m_smoke_config --override 'name=smoke_300m_ddp;...'" >&2
    echo "  sbatch scripts/curiosity/pretrain_ddp.sbatch --resume smoke_300m_ddp/checkpoints/step_00000030.pt --override 'name=smoke_300m_ddp_resume'" >&2
    exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$PYTHON_BIN" || ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: python/torchrun not found under $REPO_DIR/.venv. Run setup_env.sbatch first." >&2
    exit 1
fi

ALLOCATED_GPUS="$(detect_allocated_gpus)"
NPROC_PER_NODE="${NPROC_PER_NODE:-$ALLOCATED_GPUS}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for numeric_var in ALLOCATED_GPUS NPROC_PER_NODE OMP_NUM_THREADS; do
    if [[ ! "${!numeric_var}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${numeric_var} (${!numeric_var}) must be a positive integer." >&2
        exit 2
    fi
done
if (( NPROC_PER_NODE < 1 || NPROC_PER_NODE > ALLOCATED_GPUS )); then
    echo "ERROR: NPROC_PER_NODE ($NPROC_PER_NODE) must be within 1..$ALLOCATED_GPUS allocated GPUs." >&2
    exit 2
fi
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

mkdir -p "$CURIOSITY_TEAM_DIR/runs" "$CURIOSITY_TEAM_DIR/results"

resolve_resume_arg() {
    local raw="$1"
    if [[ "$raw" == /* || -e "$raw" ]]; then
        printf '%s\n' "$raw"
        return 0
    fi
    local candidate="$CURIOSITY_TEAM_DIR/runs/$raw"
    if [[ -e "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    printf '%s\n' "$raw"
}

FORWARDED_ARGS=()
HAS_CONFIG=0
HAS_RESUME=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --config)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --config requires a preset or path argument." >&2
                exit 2
            fi
            HAS_CONFIG=1
            FORWARDED_ARGS+=("--config" "$2")
            shift 2
            ;;
        --config=*)
            HAS_CONFIG=1
            FORWARDED_ARGS+=("$1")
            shift
            ;;
        --resume)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --resume requires a checkpoint path argument." >&2
                exit 2
            fi
            HAS_RESUME=1
            FORWARDED_ARGS+=("--resume" "$(resolve_resume_arg "$2")")
            shift 2
            ;;
        --resume=*)
            val="${1#--resume=}"
            HAS_RESUME=1
            FORWARDED_ARGS+=("--resume=$(resolve_resume_arg "$val")")
            shift
            ;;
        *)
            FORWARDED_ARGS+=("$1")
            shift
            ;;
    esac
done

CMD=("$TORCHRUN_BIN" --standalone "--nproc_per_node=$NPROC_PER_NODE" "$REPO_DIR/src/pavullmo/pretrain.py")
if [[ "$HAS_CONFIG" -eq 1 && "$HAS_RESUME" -eq 0 ]]; then
    CURIOSITY_RUNTIME_PRESET="$JOB_SCRATCH/curiosity_runtime.toml"
    CURIOSITY_TEAM_DIR="$CURIOSITY_TEAM_DIR" \
    CURIOSITY_RUNTIME_PRESET="$CURIOSITY_RUNTIME_PRESET" \
        "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

team_dir = os.environ["CURIOSITY_TEAM_DIR"]
preset = Path(os.environ["CURIOSITY_RUNTIME_PRESET"])
preset.parent.mkdir(parents=True, exist_ok=True)
preset.write_text(
    "[runtime]\n"
    f"dataset_dir = {json.dumps(f'{team_dir}/datasets/tokens')}\n"
    f"output_dir = {json.dumps(f'{team_dir}/runs')}\n"
    f"runs_csv = {json.dumps(f'{team_dir}/results/pretrain_runs.csv')}\n",
    encoding="utf-8",
)
PY
    CMD+=(--extends "$CURIOSITY_RUNTIME_PRESET")
fi
CMD+=("${FORWARDED_ARGS[@]}")

echo "=== CURIOSITY DDP PRETRAINING ==="
echo "Host:              $(hostname -s)"
echo "GPUs per node:     $NPROC_PER_NODE"
echo "OMP_NUM_THREADS:   $OMP_NUM_THREADS"
echo "TRITON_PTXAS_PATH: ${TRITON_PTXAS_PATH:-<bundled>}"
echo "Team dir:          $CURIOSITY_TEAM_DIR"
nvidia-smi -L
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

TORCHRUN_PID=""
forward_signal() {
    local sig="$1"
    echo "[signal] Received SIG${sig}; forwarding to torchrun (pid=${TORCHRUN_PID:-none})" >&2
    if [[ -n "$TORCHRUN_PID" ]]; then
        kill "-${sig}" "$TORCHRUN_PID" 2>/dev/null || true
    fi
}
trap 'forward_signal TERM' TERM
trap 'forward_signal INT' INT

"${CMD[@]}" &
TORCHRUN_PID=$!

set +e
wait "$TORCHRUN_PID"
status=$?
while kill -0 "$TORCHRUN_PID" 2>/dev/null; do
    wait "$TORCHRUN_PID"
    status=$?
done
set -e

echo "=== POST-RUN STORAGE ==="
du -sh "$HOME"
exit "$status"
