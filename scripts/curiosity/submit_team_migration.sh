#!/usr/bin/env bash
# Submit (or preview via --dry-run) the chained CPU-only team migration &
# full dataset preparation pipeline on Curiosity v2:
#   1. migrate  : copy runs/checkpoints/results/SLURM logs, verify/install our
#                 tokenizer, and seed already-downloaded raw Parquet shards into
#                 $CURIOSITY_TEAM_DIR
#   2. download : verify seeded shards and download all remaining chunks of
#                 TorteLLM/fw2-hq-filtered into $CURIOSITY_TEAM_DIR/datasets/raw/fw2-hq-filtered
#   3. tokenize : tokenize the complete dataset (TRAIN_TOKENS=0, VAL_TOKENS=20M)
#                 with our tokenizer into $CURIOSITY_TEAM_DIR/datasets/tokens/fw2hq_full_{train,val}
#
# Usage:
#   bash scripts/curiosity/submit_team_migration.sh --dry-run
#   bash scripts/curiosity/submit_team_migration.sh
#   PHASES="download tokenize" bash scripts/curiosity/submit_team_migration.sh

set -euo pipefail

DRY_RUN=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run|-n)
            DRY_RUN=1
            shift
            ;;
        -h|--help)
            sed -n '2,16p' "$0"
            exit 0
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/common.sh"
resolve_log_dir

PHASES_STR="${PHASES:-migrate download tokenize}"
read -r -a PHASE_LIST <<< "$PHASES_STR"
if (( ${#PHASE_LIST[@]} == 0 )); then
    echo "ERROR: PHASES must list at least one phase (migrate, download, tokenize)." >&2
    exit 2
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "ERROR: 'sbatch' not found in PATH. Run on Curiosity slogin01 or pass --dry-run." >&2
        exit 1
    fi
    mkdir -p "$LOG_DIR"
fi

DOWNLOAD_WORKERS="${DOWNLOAD_WORKERS:-4}"
MAX_TOTAL_GB="${MAX_TOTAL_GB:-140}"
MIN_FREE_GB="${MIN_FREE_GB:-20}"
TOKENIZE_CPUS="${TOKENIZE_CPUS:-32}"
TOKENIZE_TIME="${TOKENIZE_TIME:-04:00:00}"
TRAIN_NAME="${TRAIN_NAME:-fw2hq_full_train}"
VAL_NAME="${VAL_NAME:-fw2hq_full_val}"
TRAIN_TOKENS="${TRAIN_TOKENS:-0}"
VAL_TOKENS="${VAL_TOKENS:-20000000}"
VAL_HOLDOUT_PERMILLE="${VAL_HOLDOUT_PERMILLE:-20}"
SHARD_TOKENS="${SHARD_TOKENS:-50000000}"

echo "=== Curiosity Team Folder Migration & Full Dataset Pipeline ==="
echo "Repository:  $REPO_DIR"
echo "Team dir:    ${CURIOSITY_TEAM_DIR:-<auto from ~/cic-team05 on compute node>}"
echo "SLURM logs:  $LOG_DIR"
echo "Phases:      ${PHASE_LIST[*]}"
echo

prev_job=""
submitted=()
for phase in "${PHASE_LIST[@]}"; do
    cmd=(sbatch --parsable)
    if [[ -n "$prev_job" ]]; then
        cmd+=(--dependency="afterok:${prev_job}")
    fi

    case "$phase" in
        migrate)
            export_spec="ALL"
            for var in SRC_ROOT SRC_SLURM_LOGS SRC_TOK_DIR ALT_TOK_DIR; do
                if [[ -n "${!var:-}" ]]; then
                    export_spec+=",${var}=${!var}"
                fi
            done
            cmd+=(
                -J "team-migrate"
                -o "${LOG_DIR}/team-migrate-%j.out"
                --export="$export_spec"
                "$REPO_DIR/scripts/curiosity/migrate_to_team_dir.sbatch"
            )
            ;;
        download)
            export_spec="ALL,WORKERS=${DOWNLOAD_WORKERS},MAX_TOTAL_GB=${MAX_TOTAL_GB},MIN_FREE_GB=${MIN_FREE_GB}"
            for var in CHUNKS LIMIT_FILES REQUIRE_FINALIZED HF_REPO_ID HF_REVISION; do
                if [[ -n "${!var:-}" ]]; then
                    export_spec+=",${var}=${!var}"
                fi
            done
            cmd+=(
                -J "fw2hq-download-team"
                -o "${LOG_DIR}/download-team-%j.out"
                --export="$export_spec"
                "$REPO_DIR/scripts/curiosity/download_fw2hq.sbatch"
            )
            ;;
        tokenize)
            export_spec="ALL,TRAIN_NAME=${TRAIN_NAME},VAL_NAME=${VAL_NAME},TRAIN_TOKENS=${TRAIN_TOKENS},VAL_TOKENS=${VAL_TOKENS},VAL_HOLDOUT_PERMILLE=${VAL_HOLDOUT_PERMILLE},SHARD_TOKENS=${SHARD_TOKENS},WORKERS=${TOKENIZE_CPUS},OVERWRITE=1"
            if [[ -n "${TOKENIZER_PATH:-}" ]]; then
                export_spec+=",TOKENIZER_PATH=${TOKENIZER_PATH}"
            fi
            cmd+=(
                -J "fw2hq-tokenize-full"
                --cpus-per-task="$TOKENIZE_CPUS"
                --time="$TOKENIZE_TIME"
                -o "${LOG_DIR}/tokenize-full-team-%j.out"
                --export="$export_spec"
                "$REPO_DIR/scripts/curiosity/tokenize_fw2hq.sbatch"
            )
            ;;
        *)
            echo "ERROR: Unknown phase '$phase' (expected: migrate, download, tokenize)." >&2
            exit 2
            ;;
    esac

    printf '[%s]' "$phase"
    printf ' %q' "${cmd[@]}"
    printf '\n'

    if [[ "$DRY_RUN" -eq 0 ]]; then
        job_id="$("${cmd[@]}")"
        job_id="${job_id%%;*}"
        echo "  -> submitted job ${job_id}"
        submitted+=("${phase}:${job_id}")
        prev_job="$job_id"
    else
        prev_job="<${phase}_job_id>"
    fi
done

if [[ "$DRY_RUN" -eq 0 ]]; then
    echo
    echo "Submitted chain: ${submitted[*]}"
    echo "Monitor with:    squeue --me"
fi
