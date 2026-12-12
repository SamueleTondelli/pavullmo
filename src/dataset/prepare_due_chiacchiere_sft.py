"""Filter, deduplicate, drop random system prompts, and split Due Chiacchiere for SFT."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

from tqdm import tqdm

try:
    from src.dataset import study_sft_dataset
except ModuleNotFoundError:
    _dataset_dir = str(Path(__file__).resolve().parent)
    if _dataset_dir not in sys.path:
        sys.path.insert(0, _dataset_dir)
    import study_sft_dataset


DEFAULT_INPUT_DIR = Path("~/sft-datasets/due-chiacchiere")
DEFAULT_OUTPUT_DIR = Path("~/sft-datasets/due-chiacchiere-filtered")
DEFAULT_EXCLUDED_TOPICS = (
    "Programmazione e Sviluppo Software",
    "Tecnologia e Informatica",
    "Matematica e Problem Solving",
    "Fisica e Ingegneria",
)
DEFAULT_DROP_SYSTEM_PROB = 0.25
DEFAULT_VAL_FRACTION = 0.01
DEFAULT_TEST_FRACTION = 0.01
DEFAULT_SEED = 42
SPLITS = ("train", "validation", "test")


def _hash_fraction(key: str) -> float:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def prepare_due_chiacchiere_sft(
    *,
    input_path: Path = DEFAULT_INPUT_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    exclude_topics: Sequence[str] = DEFAULT_EXCLUDED_TOPICS,
    drop_system_prob: float = DEFAULT_DROP_SYSTEM_PROB,
    val_fraction: float = DEFAULT_VAL_FRACTION,
    test_fraction: float = DEFAULT_TEST_FRACTION,
    seed: int = DEFAULT_SEED,
    keep_special_tag_collisions: bool = False,
    messages_column: str | None = None,
    topic_column: str | None = None,
    sub_topic_column: str | None = None,
    batch_size: int = 1024,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build filtered, deduplicated, split JSONL files ready for tokenize_sft.py."""
    if not 0.0 <= drop_system_prob <= 1.0:
        raise ValueError(f"--drop-system-prob must be in [0, 1], got {drop_system_prob}")
    if not 0.0 <= val_fraction < 1.0 or not 0.0 <= test_fraction < 1.0:
        raise ValueError("split fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1.0:
        raise ValueError("val_fraction + test_fraction must be < 1.0")
    if batch_size < 1:
        raise ValueError("--batch-size must be >= 1")

    resolved_input = input_path.expanduser().resolve()
    resolved_output = output_dir.expanduser().resolve()
    if resolved_output.exists() and any(resolved_output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{resolved_output} is not empty; pass --overwrite to replace its files"
        )
    resolved_output.mkdir(parents=True, exist_ok=True)

    data_files = study_sft_dataset.discover_data_files(resolved_input)
    schema, msg_col, top_col, sub_col, est_rows = study_sft_dataset.detect_columns(
        data_files,
        messages_column=messages_column,
        topic_column=topic_column,
        sub_topic_column=sub_topic_column,
    )
    select_cols = [c for c in (msg_col, top_col, sub_col) if c is not None]
    excluded_norm = {t.strip().casefold() for t in exclude_topics if t.strip()}

    counts: Counter[str] = Counter()
    excluded_by_topic: Counter[str] = Counter()
    kept_by_topic: Counter[str] = Counter()
    seen_hashes: set[str] = set()

    split_stats: dict[str, dict[str, Any]] = {
        name: {"examples": 0, "system_prompts_dropped": 0, "hasher": hashlib.sha256()}
        for name in SPLITS
    }
    tmp_paths: dict[str, Path] = {}
    handles: dict[str, Any] = {}

    progress = tqdm(total=est_rows, desc="Preparing SFT splits", unit="rows")
    try:
        for split_name in SPLITS:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{split_name}.jsonl.",
                suffix=".tmp",
                dir=str(resolved_output),
            )
            tmp_paths[split_name] = Path(tmp_name)
            handles[split_name] = os.fdopen(fd, "wb")

        for batch in study_sft_dataset._iter_row_batches(
            data_files, select_cols, batch_size
        ):
            for row in batch:
                counts["total_scanned"] += 1

                raw_topic = row.get(top_col) if top_col else None
                topic = (
                    (str(raw_topic).strip() or "(missing)")
                    if raw_topic is not None
                    else "(missing)"
                ) if top_col else None

                raw_sub = row.get(sub_col) if sub_col else None
                sub_topic = (
                    (str(raw_sub).strip() or "(missing)")
                    if raw_sub is not None
                    else "(missing)"
                ) if sub_col else None

                if topic is not None and topic.casefold() in excluded_norm:
                    counts["excluded_by_topic"] += 1
                    excluded_by_topic[topic] += 1
                    continue

                messages, norm_err = study_sft_dataset.normalize_messages(
                    row.get(msg_col)
                )
                if messages is None:
                    counts["invalid_structure"] += 1
                    continue

                _, is_valid_sft = study_sft_dataset._audit_structure(messages)
                if not is_valid_sft:
                    counts["invalid_structure"] += 1
                    continue

                if not keep_special_tag_collisions:
                    has_tag = any(
                        study_sft_dataset.RESERVED_TAG_RE.search(m["content"])
                        for m in messages
                    )
                    if has_tag:
                        counts["dropped_reserved_tag_collisions"] += 1
                        continue
                    has_repl = any("\ufffd" in m["content"] for m in messages)
                    if has_repl:
                        counts["dropped_replacement_chars"] += 1
                        continue

                cleaned_messages = [
                    {"role": m["role"], "content": m["content"].strip()}
                    for m in messages
                ]
                canonical = json.dumps(
                    cleaned_messages, ensure_ascii=False, separators=(",", ":")
                )
                content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
                if content_hash in seen_hashes:
                    counts["duplicates_removed"] += 1
                    continue
                seen_hashes.add(content_hash)

                split_val = _hash_fraction(f"{seed}:split:{content_hash}")
                if split_val < test_fraction:
                    split_name = "test"
                elif split_val < test_fraction + val_fraction:
                    split_name = "validation"
                else:
                    split_name = "train"

                dropped_system = False
                final_messages = cleaned_messages
                if cleaned_messages[0]["role"] == "system":
                    counts["rows_with_system_prompt"] += 1
                    if _hash_fraction(f"{seed}:drop_system:{content_hash}") < drop_system_prob:
                        final_messages = cleaned_messages[1:]
                        dropped_system = True
                        counts["system_prompts_dropped"] += 1

                record: dict[str, Any] = {
                    "id": f"due_chiacchiere_{content_hash[:16]}",
                    "messages": final_messages,
                    "system_prompt_dropped": dropped_system,
                }
                if topic is not None:
                    record["topic"] = topic
                    kept_by_topic[topic] += 1
                if sub_topic is not None:
                    record["sub_topic"] = sub_topic

                line_bytes = (
                    json.dumps(record, ensure_ascii=False) + "\n"
                ).encode("utf-8")
                handles[split_name].write(line_bytes)
                split_stats[split_name]["hasher"].update(line_bytes)
                split_stats[split_name]["examples"] += 1
                if dropped_system:
                    split_stats[split_name]["system_prompts_dropped"] += 1
                counts["kept"] += 1
            progress.update(len(batch))

        for split_name, frac in (
            ("train", 1.0 - val_fraction - test_fraction),
            ("validation", val_fraction),
            ("test", test_fraction),
        ):
            if frac > 0.0 and split_stats[split_name]["examples"] == 0:
                raise ValueError(
                    f"Split {split_name!r} received 0 examples (fraction={frac}); "
                    "check input size or split fractions"
                )

        for split_name, handle in handles.items():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        handles.clear()

        for split_name, tmp_path in tmp_paths.items():
            os.replace(tmp_path, resolved_output / f"{split_name}.jsonl")
        tmp_paths.clear()
    except BaseException:
        for handle in handles.values():
            try:
                handle.close()
            except OSError:
                pass
        for tmp_path in tmp_paths.values():
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        progress.close()

    with_sys = counts["rows_with_system_prompt"]
    dropped_sys = counts["system_prompts_dropped"]
    actual_drop_rate = round(dropped_sys / with_sys, 6) if with_sys else 0.0

    metadata: dict[str, Any] = {
        "format_version": 2,
        "split_strategy": "deterministic_hash_after_filter_and_dedup",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(resolved_input),
        "input_files": [p.name for p in data_files],
        "input_schema": schema,
        "seed": seed,
        "validation_fraction": val_fraction,
        "test_fraction": test_fraction,
        "drop_system_prob": drop_system_prob,
        "actual_system_drop_fraction": actual_drop_rate,
        "keep_special_tag_collisions": keep_special_tag_collisions,
        "excluded_topics": sorted(exclude_topics),
        "counts": {
            "total_scanned": counts["total_scanned"],
            "excluded_by_topic": counts["excluded_by_topic"],
            "excluded_by_topic_breakdown": dict(sorted(excluded_by_topic.items())),
            "invalid_structure": counts["invalid_structure"],
            "dropped_reserved_tag_collisions": counts["dropped_reserved_tag_collisions"],
            "dropped_replacement_chars": counts["dropped_replacement_chars"],
            "duplicates_removed": counts["duplicates_removed"],
            "kept": counts["kept"],
            "rows_with_system_prompt": with_sys,
            "system_prompts_dropped": dropped_sys,
            "kept_distinct_topics": len(kept_by_topic),
        },
        "splits": {
            name: {
                "file": f"{name}.jsonl",
                "sha256": split_stats[name]["hasher"].hexdigest(),
                "examples": split_stats[name]["examples"],
                "system_prompts_dropped": split_stats[name]["system_prompts_dropped"],
            }
            for name in SPLITS
        },
    }
    _atomic_write_json(resolved_output / "metadata.json", metadata)

    print(f"\n=== Prepared SFT Dataset: {resolved_output} ===")
    print(
        f"Scanned: {counts['total_scanned']:,} | Excluded topics: {counts['excluded_by_topic']:,} | "
        f"Invalid/tag/repl/dup: {counts['invalid_structure'] + counts['dropped_reserved_tag_collisions'] + counts['dropped_replacement_chars'] + counts['duplicates_removed']:,} | "
        f"Kept: {counts['kept']:,}"
    )
    print(
        f"System prompts dropped: {dropped_sys:,}/{with_sys:,} ({100.0 * actual_drop_rate:.2f}%)"
    )
    for name in SPLITS:
        info = metadata["splits"][name]
        print(
            f"  {name:<10} {info['examples']:>8,} examples "
            f"(system_dropped={info['system_prompts_dropped']:,}) -> {info['file']}"
        )
    print(f"Metadata written to: {resolved_output / 'metadata.json'}\n")
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Filter unwanted categories from Due Chiacchiere, deduplicate, randomly drop "
            "a fraction of system prompts, and write train/validation/test JSONL splits."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Source dataset directory or file (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Destination splits directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--exclude-topic",
        action="append",
        default=[],
        help=(
            "Repeatable case-insensitive topic to exclude. When omitted (and "
            "--no-default-exclusions is not set), excludes the 4 default STEM/code topics."
        ),
    )
    parser.add_argument(
        "--no-default-exclusions",
        action="store_true",
        help="Do not apply the 4 default STEM/code topic exclusions",
    )
    parser.add_argument(
        "--drop-system-prob",
        type=float,
        default=DEFAULT_DROP_SYSTEM_PROB,
        help=f"Probability of dropping a leading system message (default: {DEFAULT_DROP_SYSTEM_PROB})",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_VAL_FRACTION,
        help=f"Validation split fraction (default: {DEFAULT_VAL_FRACTION})",
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=DEFAULT_TEST_FRACTION,
        help=f"Test split fraction (default: {DEFAULT_TEST_FRACTION})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic hash seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--keep-special-tag-collisions",
        action="store_true",
        help="Keep rows whose text contains literal <system>/<user>/<assistant>/<s>/</s>/<pad>/<unk> or U+FFFD",
    )
    parser.add_argument(
        "--messages-column",
        default=None,
        help="Override auto-detected messages column name",
    )
    parser.add_argument(
        "--topic-column",
        default=None,
        help="Override auto-detected topic column name",
    )
    parser.add_argument(
        "--sub-topic-column",
        default=None,
        help="Override auto-detected sub-topic column name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1024,
        help="Rows per input batch (default: 1024)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files in --output-dir",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.exclude_topic:
        excluded: Sequence[str] = args.exclude_topic
    elif args.no_default_exclusions:
        excluded = ()
    else:
        excluded = DEFAULT_EXCLUDED_TOPICS

    prepare_due_chiacchiere_sft(
        input_path=args.input,
        output_dir=args.output_dir,
        exclude_topics=excluded,
        drop_system_prob=args.drop_system_prob,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        keep_special_tag_collisions=args.keep_special_tag_collisions,
        messages_column=args.messages_column,
        topic_column=args.topic_column,
        sub_topic_column=args.sub_topic_column,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
