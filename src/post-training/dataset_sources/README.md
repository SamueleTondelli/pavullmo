# Dataset source adapters

Each Python script in this directory owns one external or synthetic data source.
An adapter must write exactly one complete, normalized JSONL file under
`../dataset/sources/` and a neighboring `.metadata.json` provenance file.

Every JSONL row must contain:

```json
{
  "id": "source_name:stable_source_id",
  "source_dataset": "source_name",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

Additional scalar provenance and quality fields are encouraged. IDs must be
stable and namespaced by source. Conversations must pass `validate_messages`
from `../sft_data.py`; adapters should also reject examples that exceed the
model context after PavuLLMo chat formatting.

If several examples are derived from the same document, prompt, or synthetic
seed, give them the same `split_group` string. The common builder keeps each
group wholly inside one final split to prevent closely related examples from
leaking across training and evaluation.

Adapters never create train/validation/test files. After preparing all desired
sources, run `../build_post_dataset.py` once to deduplicate, merge, and split
the complete collection.

## Available adapters

- `italian_open_sft_chat.py`: downloads and filters
  `SerFabio89/italian-open-sft-chat-dataset`. Its default selection is short,
  single-turn examples from the `magpie` and `meta` subsets. The upstream
  dataset is CC BY-NC 4.0.

Run it from the repository root:

```bash
uv run python src/post-training/dataset_sources/italian_open_sft_chat.py
```
