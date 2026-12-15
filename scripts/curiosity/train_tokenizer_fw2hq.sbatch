#!/usr/bin/env bash
#SBATCH --job-name=fw2hq-train-tok
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=slurm-train-tok-%j.out

# Submit from ~/pavullmo (CPU-only job; no GPU reserved) with logs in $HOME/logs/slurm:
#   mkdir -p "$HOME/logs/slurm" && sbatch -o "$HOME/logs/slurm/train-tok-%j.out" scripts/curiosity/train_tokenizer_fw2hq.sbatch
#
# Optional overrides via --export=ALL,...:
#   INPUT_DIR=... MODEL_PREFIX=... VOCAB_SIZE=16384 BYTE_BUDGET=1073741824
#   VAL_HOLDOUT_PERMILLE=20 TEXT_COLUMN=text NUM_THREADS=16 MAX_SENTENCE_LENGTH=65536 MAX_INPUT_FILES=...
#   CHARACTER_COVERAGE=0.9995 SPLIT_DIGITS=1 PRESERVE_WHITESPACE=1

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
TOK_NAME="${TOK_NAME:-fw2hq_16k}"
MODEL_PREFIX="${MODEL_PREFIX:-$CURIOSITY_TEAM_DIR/tokenizers/$TOK_NAME}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
BYTE_BUDGET="${BYTE_BUDGET:-1073741824}"
VAL_HOLDOUT_PERMILLE="${VAL_HOLDOUT_PERMILLE:-20}"
TEXT_COLUMN="${TEXT_COLUMN:-text}"
NUM_THREADS="${NUM_THREADS:-16}"
MAX_SENTENCE_LENGTH="${MAX_SENTENCE_LENGTH:-65536}"
CHARACTER_COVERAGE="${CHARACTER_COVERAGE:-1.0}"
SPLIT_DIGITS="${SPLIT_DIGITS:-0}"
PRESERVE_WHITESPACE="${PRESERVE_WHITESPACE:-0}"

if [[ ! -d "$INPUT_DIR" ]]; then
    echo "ERROR: Parquet input directory does not exist: $INPUT_DIR" >&2
    exit 1
fi

mkdir -p "$MODEL_PREFIX"

cmd=(
    "$PYTHON_BIN" -u "$REPO_DIR/src/dataset/tokenizer/train_tokenizer.py"
    --parquet-dir "$INPUT_DIR"
    --model-prefix "$MODEL_PREFIX"
    --vocab-size "$VOCAB_SIZE"
    --byte-budget "$BYTE_BUDGET"
    --val-holdout-permille "$VAL_HOLDOUT_PERMILLE"
    --text-column "$TEXT_COLUMN"
    --num-threads "$NUM_THREADS"
    --max-sentence-length "$MAX_SENTENCE_LENGTH"
    --character-coverage "$CHARACTER_COVERAGE"
)
if [[ "$SPLIT_DIGITS" == "1" ]]; then
    cmd+=(--split-digits)
fi
if [[ "$PRESERVE_WHITESPACE" == "1" ]]; then
    cmd+=(--preserve-whitespace)
fi
if [[ -n "${MAX_INPUT_FILES:-}" ]]; then
    cmd+=(--max-input-files "$MAX_INPUT_FILES")
fi

echo "Training SentencePiece tokenizer on $(hostname -s): $INPUT_DIR -> $MODEL_PREFIX"
"${cmd[@]}"

echo "=== TOKENIZER VALIDATION ==="
MODEL_PATH="$MODEL_PREFIX/tokenizer.model" \
PYTHONPATH="$REPO_DIR/src/dataset${PYTHONPATH:+:$PYTHONPATH}" \
    "$PYTHON_BIN" - <<'PY'
import hashlib
import os
from pathlib import Path
import sentencepiece as spm
from build_dataset import validate_tokenizer

model_path = Path(os.environ["MODEL_PATH"])
sp = spm.SentencePieceProcessor(model_file=str(model_path))
validate_tokenizer(sp)
sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
print(
    f"Validated {model_path}: vocab_size={sp.vocab_size()}, "
    f"unk={sp.unk_id()}, bos={sp.bos_id()}, eos={sp.eos_id()}, pad={sp.pad_id()}, "
    f"<system>={sp.piece_to_id('<system>')}, <user>={sp.piece_to_id('<user>')}, "
    f"<assistant>={sp.piece_to_id('<assistant>')}, sha256={sha}"
)
PY

echo "=== TOKENIZER METADATA & STORAGE ==="
ls -lh "$MODEL_PREFIX"
cat "$MODEL_PREFIX/training_metadata.json"
du -sh "$HOME"
