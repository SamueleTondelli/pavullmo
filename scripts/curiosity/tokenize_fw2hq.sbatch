#!/usr/bin/env bash
#SBATCH --job-name=fw2hq-tokenize
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=slurm-tokenize-%j.out

# Submit from ~/pavullmo (CPU-only job; no GPU reserved) with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/tokenize-smoke-%j.out" scripts/curiosity/tokenize_fw2hq.sbatch
#
# Optional overrides via --export=ALL,...:
#   INPUT_DIR=... TOKENIZER_PATH=... OUTPUT_DIR=...
#   TRAIN_NAME=fw2hq_smoke_train VAL_NAME=fw2hq_smoke_val
#   TRAIN_TOKENS=100000000 VAL_TOKENS=5000000 VAL_HOLDOUT_PERMILLE=20
#   SHARD_TOKENS=50000000 TEXT_COLUMN=text WORKERS=16 OVERWRITE=0 MAX_INPUT_FILES=...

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

umask 002

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "ERROR: Python environment missing at $PYTHON_BIN. Run setup_env.sbatch first." >&2
    exit 1
fi

INPUT_DIR="${INPUT_DIR:-$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered/data}"
if [[ -z "${TOKENIZER_PATH:-}" ]]; then
    if [[ -n "${TOK_NAME:-}" ]]; then
        TOKENIZER_PATH="$CURIOSITY_TEAM_DIR/tokenizers/$TOK_NAME/tokenizer.model"
    elif [[ -f "$CURIOSITY_TEAM_DIR/tokenizers/.pavullmo_tokenizer_path" ]]; then
        TOKENIZER_PATH="$(<"$CURIOSITY_TEAM_DIR/tokenizers/.pavullmo_tokenizer_path")"
    else
        TOKENIZER_PATH="$CURIOSITY_TEAM_DIR/tokenizers/fw2hq_16k/tokenizer.model"
    fi
fi
OUTPUT_DIR="${OUTPUT_DIR:-$CURIOSITY_TEAM_DIR/datasets/tokens}"
TRAIN_NAME="${TRAIN_NAME:-fw2hq_smoke_train}"
VAL_NAME="${VAL_NAME:-fw2hq_smoke_val}"
TRAIN_TOKENS="${TRAIN_TOKENS:-100000000}"
VAL_TOKENS="${VAL_TOKENS:-5000000}"
VAL_HOLDOUT_PERMILLE="${VAL_HOLDOUT_PERMILLE:-20}"
SHARD_TOKENS="${SHARD_TOKENS:-50000000}"
TEXT_COLUMN="${TEXT_COLUMN:-text}"
WORKERS="${WORKERS:-16}"
OVERWRITE="${OVERWRITE:-0}"

if [[ ! -d "$INPUT_DIR" ]]; then
    echo "ERROR: Parquet input directory does not exist: $INPUT_DIR" >&2
    exit 1
fi
if [[ ! -f "$TOKENIZER_PATH" ]]; then
    echo "ERROR: Tokenizer model not found: $TOKENIZER_PATH" >&2
    echo "Run train_tokenizer_fw2hq.sbatch first or pass TOKENIZER_PATH=..." >&2
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

cmd=(
    "$PYTHON_BIN" -u "$REPO_DIR/src/dataset/tokenize_parquet.py"
    --input-dir "$INPUT_DIR"
    --tokenizer "$TOKENIZER_PATH"
    --output-dir "$OUTPUT_DIR"
    --text-column "$TEXT_COLUMN"
    --train-name "$TRAIN_NAME"
    --val-name "$VAL_NAME"
    --train-tokens "$TRAIN_TOKENS"
    --val-tokens "$VAL_TOKENS"
    --val-holdout-permille "$VAL_HOLDOUT_PERMILLE"
    --shard-tokens "$SHARD_TOKENS"
    --workers "$WORKERS"
)
if [[ -n "${MAX_INPUT_FILES:-}" ]]; then
    cmd+=(--max-input-files "$MAX_INPUT_FILES")
fi
if [[ "$OVERWRITE" == "1" ]]; then
    cmd+=(--overwrite)
fi

echo "Tokenizing Parquet shards on $(hostname -s): $INPUT_DIR -> $OUTPUT_DIR ($TRAIN_NAME / $VAL_NAME)"
"${cmd[@]}"

echo "=== TOKEN ARTIFACT VERIFICATION ==="
TRAIN_DIR="$OUTPUT_DIR/$TRAIN_NAME" \
VAL_DIR="$OUTPUT_DIR/$VAL_NAME" \
VAL_TOKENS_NUM="$VAL_TOKENS" \
    "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from components.data import TokenBlockDataset

train_ds = TokenBlockDataset(Path(os.environ["TRAIN_DIR"]), 1024)
train_tok = train_ds.metadata["tokenizer"]
print(
    f"Train artifact verified: tokens={train_ds.total_tokens:,}, "
    f"blocks(seq_len=1024)={len(train_ds):,}, vocab_size={train_tok['vocab_size']}, "
    f"sha256={train_tok['sha256']}"
)
if int(os.environ["VAL_TOKENS_NUM"]) > 0:
    val_ds = TokenBlockDataset(Path(os.environ["VAL_DIR"]), 1024)
    val_tok = val_ds.metadata["tokenizer"]
    if val_tok["sha256"] != train_tok["sha256"] or val_tok["vocab_size"] != train_tok["vocab_size"]:
        raise RuntimeError("Train and validation tokenizer metadata mismatch!")
    print(
        f"Validation artifact verified: tokens={val_ds.total_tokens:,}, "
        f"blocks(seq_len=1024)={len(val_ds):,}, vocab_size={val_tok['vocab_size']}, "
        f"sha256={val_tok['sha256']}"
    )
PY

echo "=== STORAGE SUMMARY ==="
du -sh "$OUTPUT_DIR/$TRAIN_NAME"
if [[ "$VAL_TOKENS" -gt 0 ]]; then
    du -sh "$OUTPUT_DIR/$VAL_NAME"
fi
du -sh "$HOME"
