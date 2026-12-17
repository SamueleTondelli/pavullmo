#!/usr/bin/env bash
#SBATCH --job-name=pavullmo-eval
#SBATCH --account=cic-hackathon
#SBATCH --partition=cineca
#SBATCH --qos=cic-team05
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:b300:4
#SBATCH --time=01:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=slurm-eval-%j.out

# Multi-GPU ITA-Bench evaluation worker pool on Curiosity (default 4x B300).
# Shards (model, suite) pairs across allocated GPUs, then runs a single
# coordinator `--report-only` pass for CSV sync and report/plot generation.
#
# Chat SFT evaluation mode (recommended via submit_eval_chat.sh):
#   sbatch -o "$HOME/cic-team05/logs/slurm/sft_chat-%j.out" scripts/curiosity/eval_4gpu.sbatch
#
# Custom config mode (automatically attaches Curiosity runtime paths):
#   sbatch scripts/curiosity/eval_4gpu.sbatch --config itabench_base --extends baselines_all --override 'name=baselines_itabench'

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
load_curiosity_modules
setup_job_scratch
configure_b300_triton

umask 002
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]] || ! "$PYTHON_BIN" -c 'import lm_eval, transformers, accelerate, immutabledict, langdetect, nltk' >/dev/null 2>&1; then
    echo "[eval-setup] Syncing frozen Python 3.12 eval dependencies into $REPO_DIR/.venv..."
    uv sync --frozen --extra eval --python 3.12
fi

filter_healthy_gpus "$PYTHON_BIN"
IFS=',' read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
N_GPUS="${#GPUS[@]}"

# Load optional read-only HF token without failing for public benchmarks/models.
if [[ -z "${HF_TOKEN:-}" && -z "${HUGGING_FACE_HUB_TOKEN:-}" ]]; then
    for candidate in "${HF_TOKEN_FILE:-$HOME/.secrets/hf_token}" "$HOME/.cache/huggingface/token" "$HOME/.huggingface/token"; do
        if [[ -f "$candidate" ]]; then
            mode="$(stat -c '%a' "$candidate")"
            if [[ "$mode" == "600" || "$mode" == "400" ]]; then
                HF_TOKEN="$(tr -d '\r\n' <"$candidate")"
                export HF_TOKEN
                break
            fi
        fi
    done
fi

BENCHMARKS_DIR="${BENCHMARKS_DIR:-$CURIOSITY_TEAM_DIR/benchmarks}"
mkdir -p "$CURIOSITY_TEAM_DIR/evaluations" "$CURIOSITY_TEAM_DIR/results" "$BENCHMARKS_DIR"

if [[ ! -d "$BENCHMARKS_DIR/ita-bench/tasks" ]]; then
    echo "[eval-setup] Fetching SapienzaNLP/ita-bench into $BENCHMARKS_DIR..."
    "$PYTHON_BIN" "$REPO_DIR/src/pavullmo/evaluate.py" \
        --fetch-itabench \
        --benchmarks-dir "$BENCHMARKS_DIR"
fi

export NLTK_DATA="${NLTK_DATA:-$HOME/nltk_data}"
mkdir -p "$NLTK_DATA"
chmod 700 "$NLTK_DATA"
"$PYTHON_BIN" - <<'PY'
import os, nltk
dest = os.environ["NLTK_DATA"]
for resource, pkg in (("tokenizers/punkt", "punkt"), ("tokenizers/punkt_tab", "punkt_tab")):
    try:
        nltk.data.find(resource)
    except LookupError:
        ok = nltk.download(pkg, download_dir=dest, quiet=True)
        if not ok:
            raise RuntimeError(f"nltk.download({pkg!r}) into {dest!r} failed")
        nltk.data.find(resource)
PY

export MPLCONFIGDIR="${MPLCONFIGDIR:-$JOB_SCRATCH/matplotlib}"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

EVAL_MODE="${EVAL_MODE:-auto}"
if [[ "$EVAL_MODE" == "auto" && $# -eq 0 ]]; then
    EVAL_MODE="chat"
fi

BASE_ARGS=()
if [[ "$EVAL_MODE" == "chat" ]]; then
    SFT_RUN_DIR="${SFT_RUN_DIR:-}"
    if [[ -z "$SFT_RUN_DIR" ]]; then
        for candidate in \
            "$CURIOSITY_TEAM_DIR/runs/sft_final/sft_300m_4k_mtfinal_bs256_6_muon_lr6e3_mlr1" \
            "$CURIOSITY_TEAM_DIR/runs/sft/sft_300m_4k_mtfinal_bs256_6_muon_lr6e3_mlr1"; do
            if [[ -d "$candidate" ]]; then
                SFT_RUN_DIR="$candidate"
                break
            fi
        done
    fi
    if [[ -z "$SFT_RUN_DIR" || ! -d "$SFT_RUN_DIR" ]]; then
        echo "ERROR: Could not locate sft_final run directory under $CURIOSITY_TEAM_DIR/runs/{sft_final,sft}. Set SFT_RUN_DIR explicitly." >&2
        exit 1
    fi

    SFT_FW2RAW_RUN_DIR="${SFT_FW2RAW_RUN_DIR:-}"
    if [[ -z "$SFT_FW2RAW_RUN_DIR" && "${INCLUDE_FW2RAW:-1}" == "1" ]]; then
        candidate="$CURIOSITY_TEAM_DIR/runs/sft/sft_300m_4k_fw2raw_6_muon_lr6e3_mlr1"
        if [[ -d "$candidate" ]]; then
            SFT_FW2RAW_RUN_DIR="$candidate"
        fi
    fi

    TOKENIZER_PATH="${TOKENIZER_PATH:-$CURIOSITY_TEAM_DIR/tokenizers/fw2hq_16k_v2/tokenizer.model}"
    if [[ ! -f "$TOKENIZER_PATH" ]]; then
        echo "ERROR: Tokenizer not found: $TOKENIZER_PATH" >&2
        exit 1
    fi

    CHAT_CFG="$JOB_SCRATCH/chat_eval_config.toml"
    export SFT_RUN_DIR SFT_FW2RAW_RUN_DIR TOKENIZER_PATH CHAT_CFG BENCHMARKS_DIR CURIOSITY_TEAM_DIR
    export EVAL_NAME="${EVAL_NAME:-sft_chat_itabench}"
    export INCLUDE_1B="${INCLUDE_1B:-0}"
    export MC_LIMIT="${MC_LIMIT:-0}"
    export IFEVAL_LIMIT="${IFEVAL_LIMIT:-0}"
    export PAVULLMO_BS="${PAVULLMO_BS:-64}"
    export HF_SMALL_BS="${HF_SMALL_BS:-64}"
    export HF_1B_BS="${HF_1B_BS:-32}"

    "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path
from config import EvalConfig, EvalModelConfig, EvalRuntimeConfig, EvalSuiteConfig, ModelMetadataOverride

CHAT_SYSTEM_PROMPT = (
    "Sei un assistente AI competente in italiano. "
    "Rispondi in modo accurato e segui esattamente le istruzioni dell'utente."
)

team_dir = os.environ["CURIOSITY_TEAM_DIR"]
models = [
    EvalModelConfig(
        id="pavullmo-sft-final",
        backend="pavullmo",
        role="sft",
        path=os.environ["SFT_RUN_DIR"],
        tokenizer=os.environ["TOKENIZER_PATH"],
        dtype="bfloat16",
        batch_size=os.environ["PAVULLMO_BS"],
        apply_chat_template=True,
        system_instruction=CHAT_SYSTEM_PROMPT,
        metadata=ModelMetadataOverride(
            training_tokens=12_872_000_744,
            italian_tokens=12_872_000_744,
            compute_budget_note="10.21B FW2-HQ pretrain + ~2.02B 4K YaRN midtrain (step 1922) + 0.65B SFT (step 2024)",
        ),
    ),
]
fw2raw_dir = os.environ.get("SFT_FW2RAW_RUN_DIR", "")
if fw2raw_dir:
    models.append(
        EvalModelConfig(
            id="pavullmo-sft-fw2raw",
            backend="pavullmo",
            role="sft",
            path=fw2raw_dir,
            tokenizer=os.environ["TOKENIZER_PATH"],
            dtype="bfloat16",
            batch_size=os.environ["PAVULLMO_BS"],
            apply_chat_template=True,
            system_instruction=CHAT_SYSTEM_PROMPT,
            metadata=ModelMetadataOverride(
                training_tokens=12_872_000_744,
                italian_tokens=12_872_000_744,
                compute_budget_note="10.21B FW2-raw pretrain + ~2.02B 4K YaRN midtrain (step 1922) + 0.65B SFT (step 2024)",
            ),
        )
    )
models.extend([
    EvalModelConfig(
        id="qwen2.5-0.5b-instruct",
        backend="hf",
        role="baseline",
        path="Qwen/Qwen2.5-0.5B-Instruct",
        dtype="bfloat16",
        batch_size=os.environ["HF_SMALL_BS"],
        max_length=4096,
        apply_chat_template=True,
        system_instruction=CHAT_SYSTEM_PROMPT,
    ),
    EvalModelConfig(
        id="smollm2-360m-instruct",
        backend="hf",
        role="baseline",
        path="HuggingFaceTB/SmolLM2-360M-Instruct",
        dtype="bfloat16",
        batch_size=os.environ["HF_SMALL_BS"],
        max_length=4096,
        apply_chat_template=True,
        system_instruction=CHAT_SYSTEM_PROMPT,
    ),
])
if os.environ.get("INCLUDE_1B", "0") == "1":
    models.extend([
        EvalModelConfig(
            id="qwen2.5-1.5b-instruct",
            backend="hf",
            role="baseline",
            path="Qwen/Qwen2.5-1.5B-Instruct",
            dtype="bfloat16",
            batch_size=os.environ["HF_1B_BS"],
            max_length=4096,
            apply_chat_template=True,
            system_instruction=CHAT_SYSTEM_PROMPT,
        ),
        EvalModelConfig(
            id="smollm2-1.7b-instruct",
            backend="hf",
            role="baseline",
            path="HuggingFaceTB/SmolLM2-1.7B-Instruct",
            dtype="bfloat16",
            batch_size=os.environ["HF_1B_BS"],
            max_length=4096,
            apply_chat_template=True,
            system_instruction=CHAT_SYSTEM_PROMPT,
        ),
    ])

cfg = EvalConfig(
    name=os.environ["EVAL_NAME"],
    models=models,
    suites=[
        EvalSuiteConfig(
            name="itabench_chat_mc",
            kind="itabench",
            tasks=["itabench_adapt_cloze", "itabench_adapt_mc", "itabench_trans_it-it"],
            num_fewshot=0,
            limit=int(os.environ["MC_LIMIT"]),
            log_samples=False,
        ),
        EvalSuiteConfig(
            name="itabench_chat_ifeval",
            kind="itabench",
            tasks=["itabench_leaderboard_ifeval_it"],
            num_fewshot=0,
            limit=int(os.environ["IFEVAL_LIMIT"]),
            log_samples=True,
        ),
    ],
    runtime=EvalRuntimeConfig(
        output_dir=f"{team_dir}/evaluations",
        results_csv=f"{team_dir}/results/eval_runs.csv",
        benchmarks_dir=os.environ["BENCHMARKS_DIR"],
        dataset_dir=f"{team_dir}/datasets/tokens",
        device="cuda",
        skip_existing=True,
        generate_plots=True,
    ),
)
cfg.save(Path(os.environ["CHAT_CFG"]))
PY
    BASE_ARGS=(--config "$CHAT_CFG" "$@")
else
    if [[ $# -eq 0 ]]; then
        echo "ERROR: Pass --config ... arguments or set EVAL_MODE=chat." >&2
        exit 2
    fi
    CURIOSITY_EVAL_RUNTIME="$JOB_SCRATCH/curiosity_eval_runtime.toml"
    CURIOSITY_TEAM_DIR="$CURIOSITY_TEAM_DIR" \
    BENCHMARKS_DIR="$BENCHMARKS_DIR" \
    CURIOSITY_EVAL_RUNTIME="$CURIOSITY_EVAL_RUNTIME" \
        "$PYTHON_BIN" - <<'PY'
import json
import os
from pathlib import Path

team_dir = os.environ["CURIOSITY_TEAM_DIR"]
preset = Path(os.environ["CURIOSITY_EVAL_RUNTIME"])
preset.write_text(
    "[runtime]\n"
    f"output_dir = {json.dumps(f'{team_dir}/evaluations')}\n"
    f"results_csv = {json.dumps(f'{team_dir}/results/eval_runs.csv')}\n"
    f"benchmarks_dir = {json.dumps(os.environ['BENCHMARKS_DIR'])}\n"
    f"dataset_dir = {json.dumps(f'{team_dir}/datasets/tokens')}\n",
    encoding="utf-8",
)
PY
    BASE_ARGS=("$@" --extends "$CURIOSITY_EVAL_RUNTIME")
fi

mapfile -t JOBS < <("$PYTHON_BIN" "$REPO_DIR/src/pavullmo/evaluate.py" "${BASE_ARGS[@]}" --list-jobs)
if [[ ${#JOBS[@]} -eq 0 ]]; then
    echo "ERROR: No evaluation shards resolved." >&2
    exit 1
fi

echo "=== Prefetching HF Models & Benchmark Datasets ==="
PREFETCH_JSON="$JOB_SCRATCH/prefetch_spec.json"
"$PYTHON_BIN" - "${BASE_ARGS[@]}" "$PREFETCH_JSON" <<'PY'
import json
import sys
from pathlib import Path
from lm_eval.tasks import TaskManager, get_task_dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from pavullmo.cli import parse_extends, parse_overrides
from pavullmo.evaluate import build_parser, prepare_eval_config
from evaluation.suites.itabench import _relative_yaml_function_compat

argv = sys.argv[1:-1]
out_path = Path(sys.argv[-1])
args = build_parser().parse_args(argv)
cfg = prepare_eval_config(
    args.config,
    parse_overrides(args.override),
    extends=parse_extends(args.extends),
)

for model in cfg.models:
    if model.backend == "hf":
        kwargs = {}
        if model.trust_remote_code:
            kwargs["trust_remote_code"] = True
        if model.revision:
            kwargs["revision"] = model.revision
        print(f"Prefetching HF model: {model.path}", flush=True)
        AutoTokenizer.from_pretrained(model.path, **kwargs)
        AutoModelForCausalLM.from_pretrained(model.path, **kwargs)

suite_task_sets = []
seen_task_sets = set()
for s in cfg.suites:
    if s.kind not in ("itabench", "lm_eval") or not s.tasks:
        continue
    key = tuple(dict.fromkeys(s.tasks))
    if key not in seen_task_sets:
        seen_task_sets.add(key)
        suite_task_sets.append((s.name, list(key)))
if suite_task_sets:
    itabench_dir = Path(cfg.runtime.benchmarks_dir) / "ita-bench" / "tasks"
    with _relative_yaml_function_compat():
        tm = TaskManager(include_path=str(itabench_dir)) if itabench_dir.is_dir() else TaskManager()
        for suite_name, suite_tasks in suite_task_sets:
            print(f"Prefetching task datasets for suite '{suite_name}': {suite_tasks}", flush=True)
            get_task_dict(suite_tasks, tm)

out_path.write_text(json.dumps({"name": cfg.name, "output_dir": cfg.runtime.output_dir}), encoding="utf-8")
PY

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "=== Running ${#JOBS[@]} Evaluation Shards across ${N_GPUS} B300 GPU(s) (${CUDA_VISIBLE_DEVICES}) ==="
printf '  shard: %s\n' "${JOBS[@]}"

declare -a SLOT_PIDS=()
declare -a SLOT_LOGS=()
declare -a SLOT_RCS=()
declare -a SLOT_LABELS=()
for ((slot=0; slot<N_GPUS; slot++)); do
    SLOT_PIDS[slot]=""
    SLOT_LOGS[slot]=""
    SLOT_RCS[slot]=""
    SLOT_LABELS[slot]=""
done

FAILURES=0
reap_finished_slots() {
    local slot pid rc label log
    for ((slot=0; slot<N_GPUS; slot++)); do
        pid="${SLOT_PIDS[slot]}"
        if [[ -n "$pid" && -f "${SLOT_RCS[slot]}" ]]; then
            wait "$pid" || true
            rc="$(<"${SLOT_RCS[slot]}")"
            label="${SLOT_LABELS[slot]}"
            log="${SLOT_LOGS[slot]}"
            rm -f -- "${SLOT_RCS[slot]}"
            SLOT_PIDS[slot]=""
            SLOT_RCS[slot]=""
            if [[ "$rc" != "0" ]]; then
                echo "[worker-FAIL] $label (exit=$rc, log=$log)" >&2
                tail -n 60 "$log" >&2 || true
                FAILURES=$((FAILURES + 1))
            else
                echo "[worker-DONE] $label (GPU slot $slot)"
            fi
        fi
    done
}

next_job_idx=0
total_jobs="${#JOBS[@]}"
while (( next_job_idx < total_jobs )); do
    reap_finished_slots
    launched=0
    for ((slot=0; slot<N_GPUS && next_job_idx<total_jobs; slot++)); do
        if [[ -z "${SLOT_PIDS[slot]}" ]]; then
            IFS=$'\t' read -r model_id suite_name <<< "${JOBS[next_job_idx]}"
            gpu="${GPUS[slot]}"
            label="${model_id}/${suite_name}"
            log_file="$JOB_SCRATCH/worker_${next_job_idx}_${model_id}_${suite_name}.log"
            rc_file="$JOB_SCRATCH/worker_${next_job_idx}.rc"
            echo "[worker-START] $label on physical GPU $gpu (slot $slot)"
            (
                set +e
                CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" "$REPO_DIR/src/pavullmo/evaluate.py" \
                    "${BASE_ARGS[@]}" \
                    --only-model "$model_id" \
                    --only-suite "$suite_name" \
                    --no-report \
                    --no-csv \
                    >"$log_file" 2>&1
                echo "$?" >"$rc_file"
            ) &
            SLOT_PIDS[slot]=$!
            SLOT_LOGS[slot]="$log_file"
            SLOT_RCS[slot]="$rc_file"
            SLOT_LABELS[slot]="$label"
            next_job_idx=$((next_job_idx + 1))
            launched=1
        fi
    done
    if (( launched == 0 )); then
        sleep 1
    fi
done

while true; do
    reap_finished_slots
    active=0
    for ((slot=0; slot<N_GPUS; slot++)); do
        if [[ -n "${SLOT_PIDS[slot]}" ]]; then
            active=1
            break
        fi
    done
    if (( active == 0 )); then
        break
    fi
    sleep 1
done

if (( FAILURES > 0 )); then
    echo "ERROR: $FAILURES evaluation shard(s) failed; aborting coordinator report." >&2
    exit 1
fi

echo "=== Coordinator Finalization (CSV sync + report/plots) ==="
"$PYTHON_BIN" "$REPO_DIR/src/pavullmo/evaluate.py" "${BASE_ARGS[@]}" --report-only
echo "=== Evaluation Complete ==="
