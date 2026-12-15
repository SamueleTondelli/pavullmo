#!/usr/bin/env bash
#SBATCH --job-name=team-migrate
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=slurm-team-migrate-%j.out

# CPU-only migration job: copies our runs (including checkpoints, configs, and
# TensorBoard events), results, SLURM logs, tokenizer, and already-downloaded
# raw Parquet shards from $SRC_ROOT (default: $HOME/smoke_work) into
# $CURIOSITY_TEAM_DIR without overwriting existing teammate files.
#
# Submit via scripts/curiosity/submit_team_migration.sh or directly:
#   sbatch -o "$CURIOSITY_TEAM_DIR/logs/slurm/team-migrate-%j.out" \
#     scripts/curiosity/migrate_to_team_dir.sbatch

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

umask 002

SRC_ROOT="${SRC_ROOT:-$HOME/smoke_work}"
SRC_SLURM_LOGS="${SRC_SLURM_LOGS:-$HOME/logs/slurm}"
SRC_TOK_DIR="${SRC_TOK_DIR:-$SRC_ROOT/tokenizers/fw2hq_16k}"
TEAM_TOK_DIR="$CURIOSITY_TEAM_DIR/tokenizers/fw2hq_16k"
ALT_TOK_DIR="${ALT_TOK_DIR:-$CURIOSITY_TEAM_DIR/tokenizers/fw2hq_16k_pavullmo}"

echo "=== MIGRATING TO TEAM DIRECTORY ==="
echo "Host:           $(hostname -s)"
echo "Source root:    $SRC_ROOT"
echo "Source logs:    $SRC_SLURM_LOGS"
echo "Team directory: $CURIOSITY_TEAM_DIR"

mkdir -p \
    "$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered" \
    "$CURIOSITY_TEAM_DIR/datasets/tokens" \
    "$CURIOSITY_TEAM_DIR/tokenizers" \
    "$CURIOSITY_TEAM_DIR/runs" \
    "$CURIOSITY_TEAM_DIR/results" \
    "$CURIOSITY_TEAM_DIR/logs/slurm"

# 1. Verify / install our tokenizer without clobbering a differing team tokenizer.
RESOLVED_TOK_PATH="$TEAM_TOK_DIR/tokenizer.model"
if [[ -f "$SRC_TOK_DIR/tokenizer.model" ]]; then
    src_sha="$(sha256sum "$SRC_TOK_DIR/tokenizer.model" | awk '{print $1}')"
    if [[ ! -f "$TEAM_TOK_DIR/tokenizer.model" ]]; then
        echo "[tokenizer] Installing our tokenizer -> $TEAM_TOK_DIR (sha256=$src_sha)"
        mkdir -p "$TEAM_TOK_DIR"
        rsync -a "$SRC_TOK_DIR/" "$TEAM_TOK_DIR/"
        RESOLVED_TOK_PATH="$TEAM_TOK_DIR/tokenizer.model"
    else
        team_sha="$(sha256sum "$TEAM_TOK_DIR/tokenizer.model" | awk '{print $1}')"
        if [[ "$src_sha" == "$team_sha" ]]; then
            echo "[tokenizer] Team tokenizer already matches ours (sha256=$src_sha)"
            RESOLVED_TOK_PATH="$TEAM_TOK_DIR/tokenizer.model"
        else
            echo "[tokenizer] WARNING: Existing $TEAM_TOK_DIR/tokenizer.model differs from ours!"
            echo "            team=$team_sha"
            echo "            ours=$src_sha"
            echo "[tokenizer] Preserving existing team tokenizer and installing ours -> $ALT_TOK_DIR"
            mkdir -p "$ALT_TOK_DIR"
            rsync -a "$SRC_TOK_DIR/" "$ALT_TOK_DIR/"
            RESOLVED_TOK_PATH="$ALT_TOK_DIR/tokenizer.model"
        fi
    fi
else
    echo "[tokenizer] Source tokenizer not found at $SRC_TOK_DIR/tokenizer.model; using $RESOLVED_TOK_PATH"
fi

if [[ ! -f "$RESOLVED_TOK_PATH" ]]; then
    echo "ERROR: No tokenizer.model available at $RESOLVED_TOK_PATH" >&2
    exit 1
fi
printf '%s\n' "$RESOLVED_TOK_PATH" > "$CURIOSITY_TEAM_DIR/tokenizers/.pavullmo_tokenizer_path"
echo "[tokenizer] Selected tokenizer for tokenization: $RESOLVED_TOK_PATH"

# 2. Seed already-downloaded raw Parquet shards & chunk manifests so download_fw2hq.sbatch
#    only needs to verify them and fetch any missing/new chunks from Hugging Face.
if [[ -d "$SRC_ROOT/datasets/raw/fw2-hq-filtered" ]]; then
    echo "[dataset] Seeding raw Parquet shards from $SRC_ROOT/datasets/raw/fw2-hq-filtered"
    rsync -a --info=stats2 --ignore-existing \
        --exclude='.download*' \
        --exclude='.cache' \
        "$SRC_ROOT/datasets/raw/fw2-hq-filtered/" \
        "$CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered/"
else
    echo "[dataset] No local raw dataset found at $SRC_ROOT/datasets/raw/fw2-hq-filtered; skipping seed."
fi

# 3. Migrate runs (configs, TensorBoard events, checkpoints).
if [[ -d "$SRC_ROOT/runs" ]]; then
    echo "[runs] Migrating $SRC_ROOT/runs -> $CURIOSITY_TEAM_DIR/runs"
    rsync -a --info=stats2 --ignore-existing \
        "$SRC_ROOT/runs/" \
        "$CURIOSITY_TEAM_DIR/runs/"
else
    echo "[runs] No local runs directory found at $SRC_ROOT/runs; skipping."
fi

# 4. Migrate results (CSVs, profiles).
if [[ -d "$SRC_ROOT/results" ]]; then
    echo "[results] Migrating $SRC_ROOT/results -> $CURIOSITY_TEAM_DIR/results"
    rsync -a --info=stats2 --ignore-existing \
        "$SRC_ROOT/results/" \
        "$CURIOSITY_TEAM_DIR/results/"
else
    echo "[results] No local results directory found at $SRC_ROOT/results; skipping."
fi

# 5. Migrate SLURM logs.
if [[ -d "$SRC_SLURM_LOGS" ]]; then
    echo "[logs] Migrating $SRC_SLURM_LOGS -> $CURIOSITY_TEAM_DIR/logs/slurm"
    rsync -a --info=stats2 --ignore-existing \
        "$SRC_SLURM_LOGS/" \
        "$CURIOSITY_TEAM_DIR/logs/slurm/"
else
    echo "[logs] No local SLURM logs directory found at $SRC_SLURM_LOGS; skipping."
fi

echo "=== STORAGE SUMMARY ==="
df -h "$HOME" "$CURIOSITY_TEAM_DIR"
du -sh \
    "$CURIOSITY_TEAM_DIR/datasets" \
    "$CURIOSITY_TEAM_DIR/tokenizers" \
    "$CURIOSITY_TEAM_DIR/runs" \
    "$CURIOSITY_TEAM_DIR/results" \
    "$CURIOSITY_TEAM_DIR/logs"
echo "Done. Original files under $SRC_ROOT and $SRC_SLURM_LOGS were preserved (not deleted)."
