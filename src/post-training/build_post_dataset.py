"""Merge normalized SFT sources and create deterministic JSONL splits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import sentencepiece as spm

from sft_data import encode_example, validate_messages


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
DEFAULT_SOURCE_DIR = SCRIPT_DIR / "dataset" / "sources"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "dataset" / "splits"
DEFAULT_TOKENIZER = PROJECT_DIR / "src" / "tokenizer" / "16k" / "tokenizer.model"
SPLITS = ("train", "validation", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, deduplicate, merge, and split normalized SFT JSONL sources."
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="directory of normalized *.jsonl source files",
    )
    parser.add_argument(
        "--source",
        type=Path,
        action="append",
        dest="sources",
        help="explicit source file; repeat to select sources instead of scanning --source-dir",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--test-fraction", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_messages(messages: list[object]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_source(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on {path}:{line_number}: {error}") from error
            if not isinstance(example, dict):
                raise ValueError(f"{path}:{line_number} must contain a JSON object")
            yield line_number, example


def select_source_files(args: argparse.Namespace) -> list[Path]:
    if args.sources:
        paths = [path.expanduser().resolve() for path in args.sources]
    else:
        source_dir = args.source_dir.expanduser().resolve()
        if not source_dir.is_dir():
            raise FileNotFoundError(
                f"source directory not found: {source_dir}; run a dataset adapter first"
            )
        paths = sorted(source_dir.glob("*.jsonl"))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    if not paths:
        raise ValueError("no normalized JSONL source files were selected")
    return paths


def split_examples(
    examples: list[dict[str, Any]],
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, list[dict[str, Any]]]:
    if not 0.0 < validation_fraction < 1.0 or not 0.0 < test_fraction < 1.0:
        raise ValueError("validation and test fractions must be between zero and one")
    if validation_fraction + test_fraction >= 1.0:
        raise ValueError("validation and test fractions must sum to less than one")
    groups: dict[str, list[dict[str, Any]]] = {}
    for example in examples:
        split_group = example.get("split_group", example["id"])
        if not isinstance(split_group, str) or not split_group.strip():
            raise ValueError(f"{example['id']!r} has an invalid split_group")
        groups.setdefault(split_group, []).append(example)
    if len(groups) < 3:
        raise ValueError("at least three independent split groups are required")

    ordered_groups = sorted(
        groups.items(),
        key=lambda item: hashlib.sha256(
            f"{seed}:{item[0]}".encode("utf-8")
        ).digest(),
    )
    validation_target = max(1, round(len(examples) * validation_fraction))
    test_target = max(1, round(len(examples) * test_fraction))
    train_target = len(examples) - validation_target - test_target
    if train_target < 1:
        raise ValueError("split fractions leave no training examples")
    splits = {name: [] for name in SPLITS}
    for _, group_examples in ordered_groups:
        if len(splits["train"]) < train_target:
            destination = "train"
        elif len(splits["validation"]) < validation_target:
            destination = "validation"
        else:
            destination = "test"
        splits[destination].extend(group_examples)
    if any(not split for split in splits.values()):
        raise ValueError("split groups are too large to populate all three splits")
    return splits


def main() -> None:
    args = parse_args()
    if args.context_length <= 1:
        raise ValueError("--context-length must be greater than one")
    source_files = select_source_files(args)
    tokenizer_path = args.tokenizer.expanduser().resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    examples: list[dict[str, Any]] = []
    seen_ids: dict[str, Path] = {}
    seen_conversations: set[str] = set()
    duplicate_conversations = 0
    source_summaries: dict[str, Any] = {}

    for source_path in source_files:
        source_count = 0
        source_tokens = 0
        for line_number, example in read_source(source_path):
            example_id = example.get("id")
            messages = example.get("messages")
            if not isinstance(example_id, str) or not example_id.strip():
                raise ValueError(f"{source_path}:{line_number} requires a non-empty id")
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"{source_path}:{line_number} requires messages")
            validate_messages(example_id, messages)
            if example_id in seen_ids:
                raise ValueError(
                    f"duplicate id {example_id!r} in {seen_ids[example_id]} and {source_path}"
                )
            seen_ids[example_id] = source_path
            conversation_key = canonical_messages(messages)
            if conversation_key in seen_conversations:
                duplicate_conversations += 1
                continue
            seen_conversations.add(conversation_key)
            encoded = encode_example(example, tokenizer, args.context_length)
            source_count += 1
            source_tokens += int(encoded["token_ids"].numel())
            examples.append(example)
        source_summaries[source_path.stem] = {
            "path": str(source_path),
            "sha256": sha256_file(source_path),
            "examples": source_count,
            "tokens": source_tokens,
        }

    splits = split_examples(
        examples,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, Any] = {}
    for split_name in SPLITS:
        output_path = output_dir / f"{split_name}.jsonl"
        token_count = 0
        assistant_targets = 0
        with output_path.open("w", encoding="utf-8") as output:
            for example in splits[split_name]:
                output.write(json.dumps(example, ensure_ascii=False) + "\n")
                encoded = encode_example(example, tokenizer, args.context_length)
                token_count += int(encoded["token_ids"].numel())
                assistant_targets += int(encoded["loss_mask"].sum().item())
        split_summaries[split_name] = {
            "file": output_path.name,
            "sha256": sha256_file(output_path),
            "examples": len(splits[split_name]),
            "tokens": token_count,
            "assistant_targets": assistant_targets,
        }

    metadata = {
        "format_version": 2,
        "split_strategy": "deterministic_hash_after_merge",
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "test_fraction": args.test_fraction,
        "context_length": args.context_length,
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "vocab_size": tokenizer.vocab_size(),
        "special_token_ids": {
            "unk": tokenizer.unk_id(),
            "bos": tokenizer.bos_id(),
            "eos": tokenizer.eos_id(),
            "pad": tokenizer.pad_id(),
            "system": tokenizer.piece_to_id("<system>"),
            "user": tokenizer.piece_to_id("<user>"),
            "assistant": tokenizer.piece_to_id("<assistant>"),
        },
        "sources": source_summaries,
        "duplicates_removed": duplicate_conversations,
        "splits": split_summaries,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
