# PavuLLMo Evaluation Framework

The evaluation framework follows the repository's four-layer separation:

1. **`src/config/eval_schema.py`**: Pure Pydantic configuration schemas (`EvalConfig`, `EvalModelConfig`, `EvalSuiteConfig`, `DatasetStatsConfig`, `DatasetEntryConfig`) supporting TOML `extends`, typed `--override`, and standalone config snapshots.
2. **`src/evaluation/`**: Reusable evaluation package (`models/`, `suites/`, `runner.py`, `report.py`, `dataset_stats.py`) without CLI argument parsing.
3. **`src/pavullmo/`**: Thin CLI entry points (`evaluate.py`, `dataset_stats.py`) and partial TOML presets under `src/pavullmo/configs/eval/`.
4. **`artifacts/`**: Gitignored runtime artifacts (`artifacts/benchmarks/ita-bench`, `artifacts/evaluations/`, `artifacts/results/eval_runs.csv`).

## Setup

Install the optional evaluation dependencies (`lm-eval`, `transformers`, `accelerate`, `safetensors`, `protobuf`) while keeping `torch==2.9.1+cu128` and `datasets<4.0.0`:

```bash
uv sync --extra eval
```

> Note: The `eval` extra installs `lm-eval`, `transformers`, `accelerate`, `safetensors`, `protobuf`, `immutabledict`, and `langdetect`. Running `math_it` additionally requires `math_verify` and `antlr4-python3-runtime==4.11`, and `ifeval_it` uses NLTK `punkt` + `punkt_tab` (cached under `$NLTK_DATA`).

Fetch `SapienzaNLP/ita-bench` task definitions into `artifacts/benchmarks/ita-bench`:

```bash
uv run --extra eval python src/pavullmo/evaluate.py --fetch-itabench
```

Inspect built-in open-source baselines and their recorded token/compute budgets:

```bash
uv run --extra eval python src/pavullmo/evaluate.py --list-baselines
```

## Running Evaluations

Run ITA-Bench across open-source baselines:

```bash
uv run --extra eval python src/pavullmo/evaluate.py \
  --config itabench_base --extends baselines_all \
  --override 'name=baselines_itabench'
```

Evaluate a PavuLLMo model (and optional intermediate checkpoint trajectory) alongside baselines by creating an experiment TOML config:

```toml
name = "pavullmo_300m_vs_baselines"
extends = ["eval/itabench_base.toml", "eval/baselines_small.toml"]

# Note: defining [[models]] in this file replaces the list from extends,
# so list both PavuLLMo and any baselines in the same file when mixing them.
[[models]]
id = "pavullmo-300m-base"
backend = "pavullmo"
role = "base"
path = "artifacts/runs/my_300m_run"
tokenizer = "artifacts/tokenizers/production_16k/tokenizer.model"
all_checkpoints = true
checkpoint_stride = 2
max_checkpoints = 6
dtype = "bfloat16"
batch_size = "auto"

[[models]]
id = "minerva-350m"
backend = "hf"
role = "baseline"
path = "SapienzaNLP/Minerva-350M-base-v1.0"
```

Outputs are saved to:
- `artifacts/evaluations/<name>/config.toml`
- `artifacts/evaluations/<name>/results/<model_id>/<checkpoint_label>/<suite>.json`
- `artifacts/evaluations/<name>/report/summary.md`, `summary.csv`, and comparison/compute-efficiency/trajectory `.png` plots
- `artifacts/results/eval_runs.csv`

## Adding New Evaluation Suites

1. Implement a class matching `EvalSuite` in `src/evaluation/suites/` and decorate it with `@register_suite("my_suite")`.
2. For standard `lm-evaluation-harness` benchmarks (e.g. `hellaswag`, `mmlu`, `belebele`), no new Python code is required — configure `kind = "lm_eval"` and `tasks = [...]` in TOML.
3. For held-out token cross-entropy / perplexity across PavuLLMo datasets, use `kind = "val_loss"` and list dataset artifact paths in `tasks = [...]`.

## Chat / Instruct Evaluation Track

Keep base/midtrain completion evaluations (`apply_chat_template = false`) separate from chat/instruction-following evaluations (`apply_chat_template = true`):

- `PavullmoLM` implements `chat.py` token-template parity (`<system>\n...\n<user>\n...\n<assistant>` with piece-level role token encoding, `DEFAULT_CHAT_SYSTEM_PROMPT`, role stop tokens `{<system>, <user>, <assistant>}`, and batched left-padded KV-cached decoding via `DecoderTransformer.forward_with_cache`).
- Bundled chat presets live under `src/pavullmo/configs/eval/`:
  - `itabench_chat.toml` (`itabench_leaderboard_ifeval_it` + `itabench_gsm8k_generation_it-it`)
  - `baselines_chat_small.toml` (`Qwen2.5-0.5B-Instruct`, `SmolLM2-360M-Instruct`)
  - `baselines_chat_all.toml` (adds `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`)
- Per-model chat settings on `EvalModelConfig`: `apply_chat_template`, `system_instruction`, and `fewshot_as_multiturn`.

## Multi-GPU Sharding & Curiosity 4-GPU Runner

Each `(model, suite)` pair can run independently on its own GPU while one final coordinator writes `config.toml`, deduplicates `eval_runs.csv`, and generates reports/plots:

```bash
# List `<model_id>\t<suite_name>` shards
uv run python src/pavullmo/evaluate.py --config my_eval.toml --list-jobs

# Worker shard on GPU 0 (writes shard JSON/samples only)
CUDA_VISIBLE_DEVICES=0 uv run python src/pavullmo/evaluate.py \
  --config my_eval.toml --only-model pavullmo-sft-final --only-suite itabench_chat_ifeval --no-report --no-csv

# Coordinator pass after all shards finish
uv run python src/pavullmo/evaluate.py --config my_eval.toml --report-only
```

On Curiosity (`slogin01`), submit the 4-GPU B300 chat evaluation worker pool with:

```bash
bash scripts/curiosity/submit_eval_chat.sh
# Or include 1.5B/1.7B Instruct baselines:
bash scripts/curiosity/submit_eval_chat.sh --include-1b
# Or launch any eval config across 4 B300 GPUs:
sbatch scripts/curiosity/eval_4gpu.sbatch --config itabench_base --extends baselines_all --override 'name=baselines_itabench'
```

## Dataset Statistics (Pre-training, Mid-training, SFT)

Profile token streams (`token_stream`), indexed SFT streams (`sft_stream`), Parquet shards (`parquet`), or JSONL corpora (`jsonl`):

```bash
uv run python src/pavullmo/dataset_stats.py \
  --config dataset_stats_example \
  --override 'name=stage_audit'
```

Reports include total tokens, document/example counts, length percentiles (`min`, `p10`–`p99`, `max`, `mean`, `std`), context-length truncation rates, source/domain shares, and SFT prompt-vs-assistant ratios, exported as JSON, CSV, Markdown, and Matplotlib plots.
