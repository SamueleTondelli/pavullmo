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

TORCHRUN_BIN="${TORCHRUN_BIN:-$REPO_DIR/.venv/bin/torchrun}"
if [[ ! -x "$TORCHRUN_BIN" ]]; then
    echo "ERROR: torchrun not found at $TORCHRUN_BIN. Run setup_env.sbatch first." >&2
    exit 1
fi

NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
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
while [[ $# -gt 0 ]]; do
    case "$1" in
        --resume)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --resume requires a checkpoint path argument." >&2
                exit 2
            fi
            FORWARDED_ARGS+=("--resume" "$(resolve_resume_arg "$2")")
            shift 2
            ;;
        --resume=*)
            val="${1#--resume=}"
            FORWARDED_ARGS+=("--resume=$(resolve_resume_arg "$val")")
            shift
            ;;
        *)
            FORWARDED_ARGS+=("$1")
            shift
            ;;
    esac
done

DEFAULT_RUNTIME_OVERRIDES="runtime.dataset_dir=$CURIOSITY_TEAM_DIR/datasets/tokens;runtime.output_dir=$CURIOSITY_TEAM_DIR/runs;runtime.runs_csv=$CURIOSITY_TEAM_DIR/results/pretrain_runs.csv"

echo "=== CURIOSITY DDP PRETRAINING ==="
echo "Host:              $(hostname -s)"
echo "GPUs per node:     $NPROC_PER_NODE"
echo "OMP_NUM_THREADS:   $OMP_NUM_THREADS"
echo "TRITON_PTXAS_PATH: ${TRITON_PTXAS_PATH:-<bundled>}"
echo "Team dir:          $CURIOSITY_TEAM_DIR"
nvidia-smi -L
printf 'Command: %q' "$TORCHRUN_BIN" --standalone "--nproc_per_node=$NPROC_PER_NODE" \
    "$REPO_DIR/src/pavullmo/pretrain.py" --override "$DEFAULT_RUNTIME_OVERRIDES" "${FORWARDED_ARGS[@]}"
echo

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

"$TORCHRUN_BIN" --standalone --nproc_per_node="$NPROC_PER_NODE" \
    "$REPO_DIR/src/pavullmo/pretrain.py" \
    --override "$DEFAULT_RUNTIME_OVERRIDES" \
    "${FORWARDED_ARGS[@]}" &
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
