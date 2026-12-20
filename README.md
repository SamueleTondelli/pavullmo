# PavuLLMo

PavuLLMo trains small Italian decoder-only Transformer language models from scratch.
The 300M model uses a Peri-LN architecture with GQA (6 query / 3 KV heads), QK-Norm, SwiGLU, RoPE/YaRN, and Muon+AdamW, trained in three stages:

1. **Pretraining** (`300m_pretrain`) — 10.21B tokens at 1024 context (WSD without cooldown)
2. **Midtraining** (`300m_midtrain`) — 2.01B tokens at 4096 context (YaRN context extension + WSD cooldown)
3. **Supervised Fine-Tuning** (`300m_sft`) — 4096 context chat SFT

## Setup

Clone with the dataset-filtering submodule and install dependencies with `uv` (Python 3.12, CUDA BF16 GPU required for training):

```bash
git clone --recurse-submodules https://github.com/SamueleTondelli/pavullmo.git
cd pavullmo
uv sync
uv run pavullmo-check
```

If already cloned without submodules:

```bash
git submodule update --init --recursive
```

Install the `external/dataset` submodule's environment (used to filter FineWeb2-HQ locally):

```bash
cd external/dataset
uv sync --locked --group embeddings --group gpt
```

## Reproduce the 300M Training Run

The three single-GPU configs under `src/pavullmo/configs/runs/` use default local paths (`artifacts/datasets`, `artifacts/runs`, `artifacts/results/`) and scale `training.grad_accum_steps` to match the global batch sizes of the original multi-GPU runs:

```bash
# 1. Pretraining (seq_len=1024, global BS 1024, 9,737 steps)
uv run python src/pavullmo/pretrain.py --config runs/300m_pretrain

# 2. Midtraining (seq_len=4096 YaRN, global BS 256, 1,922 steps; initializes from 300m_pretrain)
uv run python src/pavullmo/pretrain.py --config runs/300m_midtrain

# 3. Supervised Fine-Tuning (seq_len=4096 YaRN, global BS 256, 2,024 steps; initializes from 300m_midtrain)
uv run python src/pavullmo/sft_trainer.py --config runs/300m_sft
```

To run with multi-GPU DDP instead, append `--extends ddp_config`, divide `training.grad_accum_steps` by the number of GPUs via `--override`, and launch with `torchrun`.

## Reproduce the Pretraining and Midtraining Datasets

All steps below run locally and write raw Parquet corpora to `artifacts/raw/`, the SentencePiece tokenizer to `artifacts/tokenizers/fw2hq_16k_v2/`, and tokenized `uint16` datasets to `artifacts/datasets/`.

### 1. Filter FineWeb2-HQ locally (`external/dataset` submodule)

```bash
cd external/dataset

# Pretraining corpus + midtraining web replay (500–50,000 chars)
uv run --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq_hf \
  --local-only --num-chunks 1 --chunk 1 \
  --work-dir ../../artifacts/raw/fw2-hq-filtered

# Midtraining long-web slice: 16k–50k chars (with MT-farm/wiki/docplayer hygiene)
uv run --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq_hf \
  --local-only --num-chunks 1 --chunk 1 \
  --min-chars 16000 --max-chars 50000 \
  --mt-hygiene --drop-wiki --drop-docplayer \
  --work-dir ../../artifacts/raw/fw2-hq-filtered-midtrain-16k-50k

# Midtraining long-web slice: 50k–100k chars (with MT-farm/wiki/docplayer hygiene)
uv run --group embeddings --group gpt python -u -m pipelines.filter_fineweb2_hq_hf \
  --local-only --num-chunks 1 --chunk 1 \
  --min-chars 50000 --max-chars 100000 \
  --mt-hygiene --drop-wiki --drop-docplayer \
  --work-dir ../../artifacts/raw/fw2-hq-filtered-midtrain-50k-100k

cd ../..
```

### 2. Train the SentencePiece tokenizer (`fw2hq_16k_v2`)

```bash
uv run python src/dataset/tokenizer/train_tokenizer.py \
  --parquet-dir artifacts/raw/fw2-hq-filtered/chunk-01/data \
  --model-prefix artifacts/tokenizers/fw2hq_16k_v2 \
  --vocab-size 16384 \
  --byte-budget 1073741824 \
  --val-holdout-permille 20 \
  --max-sentence-length 65536 \
  --character-coverage 0.9995 \
  --split-digits \
  --preserve-whitespace \
  --num-threads 16
```

### 3. Build the FinePDFs-Edu and Wikipedia midtraining subsets locally

```bash
# Italian FinePDFs-Edu (docling, edu >= 1.5, 1k–16k tokens, prose + repetition filters)
uv run python src/dataset/mid-training/build_finepdfs_subset.py \
  --revision 9cfabe2127faca99b3d5c4dc6d1fcb397399ebde \
  --tokenizer artifacts/tokenizers/fw2hq_16k_v2/tokenizer.model \
  --output-dir artifacts/raw/finepdfs-edu-ita-midtrain

# Italian Wikipedia 20231101 (512–32k SP tokens, tail-cleaned, disambiguation removed)
uv run python src/dataset/mid-training/build_wikipedia_subset.py \
  --revision b04c8d1ceb2f5cd4588862100d08de323dccfbaa \
  --tokenizer artifacts/tokenizers/fw2hq_16k_v2/tokenizer.model \
  --output-dir artifacts/raw/wikipedia-ita-midtrain
```

### 4. Tokenize the pretraining dataset

```bash
uv run python src/dataset/tokenize_parquet.py \
  --input-dir artifacts/raw/fw2-hq-filtered/chunk-01/data \
  --tokenizer artifacts/tokenizers/fw2hq_16k_v2/tokenizer.model \
  --output-dir artifacts/datasets \
  --train-name fw2hq_full_v2_train \
  --val-name fw2hq_full_v2_val \
  --train-tokens 0 \
  --val-tokens 20000000 \
  --val-holdout-permille 20 \
  --shard-tokens 50000000 \
  --workers 16
```

### 5. Mix and Best-Fit pack the 4K midtraining dataset

```bash
uv run python src/dataset/mid-training/pack_midtrain.py \
  --source finepdfs=artifacts/raw/finepdfs-edu-ita-midtrain \
  --source web_16k_50k=artifacts/raw/fw2-hq-filtered-midtrain-16k-50k/chunk-01/data:550000000 \
  --source web_50k_100k=artifacts/raw/fw2-hq-filtered-midtrain-50k-100k/chunk-01/data:350000000 \
  --source web_replay=artifacts/raw/fw2-hq-filtered/chunk-01/data:350000000 \
  --source wiki=artifacts/raw/wikipedia-ita-midtrain:550000000 \
  --source-max-chars web_replay=15999 \
  --tokenizer artifacts/tokenizers/fw2hq_16k_v2/tokenizer.model \
  --output-dir artifacts/datasets \
  --train-name midtrain_4k_tokv2_train \
  --val-name midtrain_4k_tokv2_val \
  --seq-len 4096 \
  --val-holdout-permille 10 \
  --val-tokens 20971520 \
  --shard-tokens 50000000 \
  --min-remainder-tokens 256 \
  --workers 8 \
  --seed 42
```

## Reproduce the SFT Dataset

Requires the `fw2hq_16k_v2` tokenizer from Step 2 above.

### 1. Download the three upstream SFT corpora

```bash
# Due Chiacchiere (Italian multi-turn conversations)
uv run python src/dataset/sft-dataset/download_sft_dataset.py \
  --repo-id DeepMount00/due-chiacchiere \
  --output-dir artifacts/raw/sft/due-chiacchiere

# Dromedario-3 (Italian and Italian-translated SFT)
uv run python src/dataset/sft-dataset/download_sft_dataset.py \
  --repo-id sapienzanlp/dromedario-3-sft-dataset \
  --output-dir artifacts/raw/sft/dromedario-3-it

# NVIDIA Nemotron-Post-Training-Dataset-v2 (Italian split only)
uv run python src/dataset/sft-dataset/download_sft_dataset.py \
  --repo-id nvidia/Nemotron-Post-Training-Dataset-v2 \
  --include "data/multilingual_it-*.parquet" \
  --output-dir artifacts/raw/sft/nemotron-v2-it
```

### 2. Filter, deduplicate, and split each source

```bash
uv run python src/dataset/sft-dataset/prepare_due_chiacchiere_sft.py \
  --input artifacts/raw/sft/due-chiacchiere \
  --output-dir artifacts/raw/sft/due-chiacchiere-filtered

uv run python src/dataset/sft-dataset/filter_dromedario_sft.py \
  --input artifacts/raw/sft/dromedario-3-it \
  --output-dir artifacts/raw/sft/dromedario-3-it-filtered

uv run python src/dataset/sft-dataset/filter_nemotron_sft.py \
  --input artifacts/raw/sft/nemotron-v2-it \
  --output-dir artifacts/raw/sft/nemotron-v2-it-filtered
```

### 3. Mix and remove repetition loops

```bash
uv run python src/dataset/sft-dataset/mix_sft_datasets.py \
  --source due_chiacchiere=artifacts/raw/sft/due-chiacchiere-filtered \
  --source dromedario=artifacts/raw/sft/dromedario-3-it-filtered \
  --source nemotron=artifacts/raw/sft/nemotron-v2-it-filtered \
  --output-dir artifacts/raw/sft/sft-mix \
  --seed 42
```

### 4. Tokenize for 4K SFT (`artifacts/datasets/sft_mix_4096_tokv2`)

```bash
uv run python src/dataset/sft-dataset/tokenize_sft.py \
  --dataset-dir artifacts/raw/sft/sft-mix \
  --output-dir artifacts/datasets/sft_mix_4096_tokv2 \
  --tokenizer artifacts/tokenizers/fw2hq_16k_v2/tokenizer.model \
  --context-length 4096 \
  --fit-turns \
  --skip-overlong
```
