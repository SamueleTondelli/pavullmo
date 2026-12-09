# PavuLLMo post-training

The post-training pipeline keeps source preparation, dataset composition, and
Modal training separate. Local data remains plain JSONL; tokenization happens
inside the Modal training container.

## Layout

```text
dataset_sources/                  one adapter per web or synthetic source
dataset/
  sources/                        one complete normalized JSONL per source
    <source>.jsonl
    <source>.metadata.json
  splits/                         merged final training inputs
    train.jsonl
    validation.jsonl
    test.jsonl
    metadata.json
build_post_dataset.py             validate, deduplicate, merge, and split
create_modal_volume.py            validate and upload checkpoint + final splits
train_sft.py                      SFT implementation and Modal entry point
chat.py                           local inference for a downloaded checkpoint
modal_chat.py                     inference from the Modal output volume
sft_data.py                       shared conversation validation/tokenization
```

Generated dataset files are ignored by Git. Adapter code and filtering policy
remain tracked.

## 1. Prepare source datasets

Run any desired adapters. Each produces one full normalized source file rather
than deciding the final train/validation/test assignment.

```bash
uv run python src/post-training/dataset_sources/italian_open_sft_chat.py
```

See `dataset_sources/README.md` for the common schema and instructions for
adding downloaded or synthetically generated sources.

## 2. Build the final dataset

The builder scans every `dataset/sources/*.jsonl` file by default. It validates
and token-length-checks each conversation, rejects duplicate IDs, removes exact
duplicate conversations, merges all selected sources, and creates deterministic
90%/5%/5% splits. Related examples that share a `split_group` stay together in
one split, which is especially important for synthetic variants derived from a
common seed or source document.

```bash
uv run python src/post-training/build_post_dataset.py
```

Select a deliberate subset by repeating `--source`:

```bash
uv run python src/post-training/build_post_dataset.py \
  --source src/post-training/dataset/sources/italian_open_sft_chat.jsonl \
  --source src/post-training/dataset/sources/my_synthetic_dataset.jsonl
```

Use `--validation-fraction`, `--test-fraction`, and `--seed` to control the
split. `dataset/splits/metadata.json` records every source hash, output hash,
count, tokenizer, context length, and deduplication count.

## 3. Upload the inputs

The uploader validates the JSONL splits, their hashes, and compatibility with
the base checkpoint before writing them to the Modal input Volume.

```bash
uv run --extra cloud python src/post-training/create_modal_volume.py --force
```

The Volume layout is:

```text
/checkpoints/35m_tok16k_tuned_4b.pt.zip
/dataset/metadata.json
/dataset/train.jsonl
/dataset/validation.jsonl
/dataset/test.jsonl
```

## 4. Train on Modal

`train_sft.py` contains both the SFT implementation and its Modal App. It reads
the JSONL splits and tokenizes them once when the remote worker starts.

```bash
EXPERIMENT_NAME=italian_mixed_sft_v1 \
EPOCHS=1 BATCH_SIZE=16 GRAD_ACCUM_STEPS=2 LR=1e-5 \
WARMUP_STEPS=20 VALIDATION_INTERVAL=100 COMPILE_MODEL=false \
uv run --extra cloud modal run --detach src/post-training/train_sft.py
```

The job stores checkpoints, TensorBoard events, `metrics.csv`, loss plots, and
`post_training_runs.csv` in `pavullmo-post-training-outputs`. The final
checkpoint embeds the full dataset metadata. Set `EVALUATE_TEST=true` only for
the selected final run.

Infrastructure overrides are `MODAL_POST_INPUT_VOLUME_NAME`,
`MODAL_POST_OUTPUT_VOLUME_NAME`, `BASE_CHECKPOINT_NAME`, `MODAL_GPU`,
`MODAL_CPU`, `MODAL_MEMORY_MB`, and `MODAL_TIMEOUT_SECONDS`.

## 5. Chat with a checkpoint

Run inference directly from the output Volume:

```bash
SFT_CHECKPOINT_NAME=italian_mixed_sft_v1.pt \
uv run --extra cloud modal run src/post-training/modal_chat.py \
  --prompt "Spiegami in tre frasi perché il cielo appare blu."
```

For local interactive inference, download a checkpoint and pass it to
`chat.py`. Chat formatting matches training: BOS, optional `<system>`,
`<user>`, then `<assistant>`.
