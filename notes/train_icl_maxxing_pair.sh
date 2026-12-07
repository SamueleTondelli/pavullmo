#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
run_root="$project_root/artifacts/training/icl_maxxing_850m_20261001"
snapshot="$run_root/source"

# Refuse a second launch under the same names: TensorBoard events and final
# checkpoints must belong to exactly one run.
mkdir -p "$(dirname "$run_root")"
mkdir "$run_root"
mkdir -p "$snapshot/src/model" "$snapshot/src/pavullmo"
cp "$project_root/src/model/model.py" "$snapshot/src/model/model.py"
cp "$project_root/src/pavullmo/pretrain_base_muon.py" "$snapshot/src/pavullmo/pretrain_base_muon.py"
cp "$project_root/src/pavullmo/training_checkpoint.py" "$snapshot/src/pavullmo/training_checkpoint.py"
(
    cd "$snapshot"
    sha256sum src/model/model.py src/pavullmo/pretrain_base_muon.py \
        src/pavullmo/training_checkpoint.py > "$run_root/source.sha256"
)

export VOCAB_SIZE=16384 N_BLOCKS=13 EMBED_DIM=512 ATTN_HEADS=8 KV_HEADS=2
export FFN_DIM=1536 SEQ_LEN=1024 ROPE_BASE=10000.0
export INITIALIZATION=gpt_scaled INITIALIZATION_STD=0.02
export QK_NORM=true SPLIT_QKV_PROJECTIONS=true CANON_LAYERS=false
export LR=0.00242 MIN_LR=0 LR_SCHEDULER=wsd WSD_DECAY_FRACTION=0.4
export ADAM_BETA1=0.9 ADAM_BETA2=0.99 ADAM_EPS=1e-8
export WEIGHT_DECAY=0.05 MUON_WEIGHT_DECAY=0.0375
export BATCH_SIZE=8 GRAD_ACCUM_STEPS=2 EPOCHS=1 MAX_STEPS=51879
export WARMUP_STEPS=219 SEED=42 DROPOUT=0 MAX_GRAD_NORM=1
export VALIDATION_INTERVAL=149 VALIDATION_STEPS=7 DIAGNOSTICS_INTERVAL=30
export NUM_WORKERS=4 PIN_MEMORY=true COMPILE_MODEL=true COMPILE_MODE=default
export SAVE_TRAINING_STATE=false RESUME_CHECKPOINT=
export LOG_DIR="$project_root/artifacts/runs"
export MODEL_OUTPUT_DIR="$project_root/artifacts/models"
export RUNS_CSV="$project_root/artifacts/results/pretrain_runs.csv"

run_one() {
    local name="$1" dataset_dir="$2" prefix="$3" variant="$4"
    if [[ -e "$MODEL_OUTPUT_DIR/$name.pt" || -e "$LOG_DIR/$name" ]]; then
        echo "Run artifacts already exist for $name" >&2
        return 1
    fi
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') starting $name" | tee -a "$run_root/runner.log"
    EXPERIMENT_NAME="$name" DATASET_DIR="$dataset_dir" \
        DATASET_PREFIX="$prefix" DATASET_VARIANT="$variant" \
        "$project_root/.venv/bin/python" -u \
        "$snapshot/src/pavullmo/pretrain_base_muon.py" \
        > "$run_root/$name.log" 2>&1
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') completed $name" | tee -a "$run_root/runner.log"
}

run_one iclmax_13x512_gqa2_synthit_850m_20261001 \
    "$project_root/artifacts/datasets" 16k synth_it
run_one iclmax_13x512_gqa2_balanced_sanitized_v2_850m_20261001 \
    "$project_root/artifacts/datasets/balanced_sanitized_v2_16k" "" balanced
