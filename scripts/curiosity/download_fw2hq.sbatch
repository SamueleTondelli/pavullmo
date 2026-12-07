#!/usr/bin/env bash
#SBATCH --job-name=fw2hq-download
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=slurm-download-%j.out

# Submit from ~/pavullmo (CPU-only job; no GPU reserved) with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/download-%j.out" scripts/curiosity/download_fw2hq.sbatch
#
# Optional overrides via --export=ALL,...:
#   CHUNKS=1,2 LIMIT_FILES=1 REQUIRE_FINALIZED=1 MAX_TOTAL_GB=140 WORKERS=2 DRY_RUN=1 VERIFY_ONLY=1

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

DRY_RUN="${DRY_RUN:-0}"
VERIFY_ONLY="${VERIFY_ONLY:-0}"

if [[ "$DRY_RUN" == "1" || -n "${OUTPUT_DIR:-}" ]]; then
    resolve_team_dir_optional
else
    resolve_team_dir
fi
setup_job_scratch

# Keep downloaded files on team Lustre group-readable/writable by cic-team05,
# without affecting private files already created in ~/.secrets.
umask 002

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python environment missing at $PYTHON_BIN. Run setup_env.sbatch first." >&2
    exit 1
fi

HF_REPO_ID="${HF_REPO_ID:-TorteLLM/fw2-hq-filtered}"
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    if [[ -n "${CURIOSITY_TEAM_DIR:-}" ]]; then
        OUTPUT_DIR="$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered"
    elif [[ "$DRY_RUN" == "1" ]]; then
        OUTPUT_DIR="$JOB_SCRATCH/dry-run-preview"
    fi
fi
HF_REVISION="${HF_REVISION:-main}"
HF_TOKEN_FILE_EXPLICIT=0
if [[ -n "${HF_TOKEN_FILE:-}" ]]; then
    HF_TOKEN_FILE_EXPLICIT=1
fi
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.secrets/hf_token}"
WORKERS="${WORKERS:-2}"
MAX_TOTAL_GB="${MAX_TOTAL_GB:-140}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
REQUIRE_FINALIZED="${REQUIRE_FINALIZED:-0}"

if [[ "$VERIFY_ONLY" != "1" ]]; then
    ensure_hf_token_file
fi

cmd=(
    "$PYTHON_BIN" -u "$REPO_DIR/src/dataset/download_hf_dataset.py"
    --repo-id "$HF_REPO_ID"
    --output-dir "$OUTPUT_DIR"
    --revision "$HF_REVISION"
    --cache-dir "$HF_HOME"
    --workers "$WORKERS"
    --min-free-gb "$MIN_FREE_GB"
)

if [[ "$HF_TOKEN_FILE_EXPLICIT" == "1" ]]; then
    if [[ ! -f "$HF_TOKEN_FILE" ]]; then
        echo "ERROR: Explicit HF_TOKEN_FILE does not exist: $HF_TOKEN_FILE" >&2
        exit 1
    fi
    cmd+=(--token-file "$HF_TOKEN_FILE")
elif [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" && -f "$HF_TOKEN_FILE" ]]; then
    cmd+=(--token-file "$HF_TOKEN_FILE")
fi
if [[ -n "$MAX_TOTAL_GB" ]]; then
    cmd+=(--max-total-gb "$MAX_TOTAL_GB")
fi
if [[ -n "${CHUNKS:-}" ]]; then
    cmd+=(--chunks "$CHUNKS")
fi
if [[ -n "${LIMIT_FILES:-}" ]]; then
    cmd+=(--limit-files "$LIMIT_FILES")
fi
if [[ "$REQUIRE_FINALIZED" == "1" ]]; then
    cmd+=(--require-finalized)
fi
if [[ "$DRY_RUN" == "1" ]]; then
    cmd+=(--dry-run)
fi
if [[ "$VERIFY_ONLY" == "1" ]]; then
    cmd+=(--verify-only)
fi

echo "Running downloader on $(hostname -s) -> $OUTPUT_DIR (cache: $HF_HOME)"
set +e
"${cmd[@]}"
status=$?
set -e

if [[ $status -eq 2 ]]; then
    echo "Downloader stopped cleanly because --max-total-gb or --min-free-gb guardrail was reached." >&2
    exit 2
elif [[ $status -ne 0 ]]; then
    echo "Downloader exited with error code $status." >&2
    exit "$status"
fi

echo "=== FINAL STORAGE SUMMARY ==="
if [[ "$DRY_RUN" != "1" && -d "$OUTPUT_DIR" ]]; then
    du -sh "$OUTPUT_DIR"
fi
du -sh "$HOME"
