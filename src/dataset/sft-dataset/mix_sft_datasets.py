"""Merge, deduplicate, optionally weight/cap, and shuffle filtered SFT JSONL datasets."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
from typing import Any

from tqdm import tqdm

_SFT_DIR = str(Path(__file__).resolve().parent)
if _SFT_DIR not in sys.path:
    sys.path.insert(0, _SFT_DIR)

import sft_content_filters  # noqa: E402
import tokenize_sft  # noqa: E402


# Process evaluation splits before train so cross-split leak prevention never drops test/val items.
PROCESS_ORDER = ("test", "validation", "train")
OUTPUT_SPLITS = ("train", "validation", "test")
DEFAULT_SEED = 42
PROVENANCE_FIELDS = (
    "topic",
    "sub_topic",
    "domain",
    "task",
    "source",
    "lang_orig",
    "reasoning",
    "generator",
    "system_prompt_dropped",
)


@dataclass(frozen=True)
class IndexedRecord:
    """Byte-offset pointer to one validated JSONL example."""

    source_name: str
    file_path: Path
    byte_offset: int
    byte_len: int
    content_hash: str
    rep: int = 0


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


def _parse_kv_source(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"--source must have format NAME=DIR, got {spec!r}")
    name, _, raw_dir = spec.partition("=")
    name = name.strip()
    raw_dir = raw_dir.strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"Invalid source name {name!r} in --source {spec!r}")
    if not raw_dir:
        raise ValueError(f"Missing directory path in --source {spec!r}")
    return name, Path(raw_dir).expanduser().resolve()


def _parse_kv_float(spec: str, flag: str) -> tuple[str, float]:
    if "=" not in spec:
        raise ValueError(f"{flag} must have format NAME=VALUE, got {spec!r}")
    name, _, raw_val = spec.partition("=")
    name = name.strip()
    try:
        value = float(raw_val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float in {flag} {spec!r}: {exc}") from exc
    if not name:
        raise ValueError(f"Missing source name in {flag} {spec!r}")
    if value <= 0.0:
        raise ValueError(f"{flag} factor must be > 0, got {value} in {spec!r}")
    return name, value


def _parse_kv_int(spec: str, flag: str) -> tuple[str, int]:
    if "=" not in spec:
        raise ValueError(f"{flag} must have format NAME=VALUE, got {spec!r}")
    name, _, raw_val = spec.partition("=")
    name = name.strip()
    try:
        value = int(raw_val.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer in {flag} {spec!r}: {exc}") from exc
    if not name:
        raise ValueError(f"Missing source name in {flag} {spec!r}")
    if value < 1:
        raise ValueError(f"{flag} value must be >= 1, got {value} in {spec!r}")
    return name, value


def _parse_scoped_regex(
    spec: str,
    known_sources: set[str],
    flag: str,
) -> tuple[str | None, re.Pattern[str]]:
    if "=" in spec:
        prefix, _, pattern = spec.partition("=")
        if re.fullmatch(r"[A-Za-z0-9_.-]+", prefix):
            if prefix not in known_sources:
                raise ValueError(
                    f"Unknown source {prefix!r} in {flag} {spec!r}; "
                    f"known sources: {sorted(known_sources)}"
                )
            if not pattern:
                raise ValueError(f"Empty regex pattern in {flag} {spec!r}")
            return prefix, re.compile(pattern, re.IGNORECASE)
    if not spec.strip():
        raise ValueError(f"Empty regex pattern in {flag}")
    return None, re.compile(spec, re.IGNORECASE)


def _matches_scoped_patterns(
    source_name: str,
    values: Sequence[Any],
    patterns: Sequence[tuple[str | None, re.Pattern[str]]],
) -> bool:
    if not patterns:
        return False
    text_values = [str(v).strip() for v in values if v is not None and str(v).strip()]
    if not text_values:
        return False
    for target_source, pat in patterns:
        if target_source is not None and target_source != source_name:
            continue
        if any(pat.search(val) for val in text_values):
            return True
    return False


def _clean_messages(raw_messages: Any, example_id: str) -> list[dict[str, str]]:
    if not isinstance(raw_messages, list):
        raise ValueError(f"{example_id!r} must have a list 'messages'")
    tokenize_sft.validate_messages(example_id, raw_messages)
    return [
        {"role": msg["role"], "content": msg["content"].strip()}
        for msg in raw_messages
    ]


def _sample_train_items(
    items: list[IndexedRecord],
    *,
    source_name: str,
    upsample_factor: float,
    max_examples: int | None,
    seed: int,
) -> list[IndexedRecord]:
    selected: list[IndexedRecord]
    if upsample_factor == 1.0 or not items:
        selected = list(items)
    elif upsample_factor < 1.0:
        target = max(1, round(len(items) * upsample_factor))
        rng = random.Random(f"{seed}:sample:{source_name}")
        chosen_indices = sorted(rng.sample(range(len(items)), k=min(target, len(items))))
        selected = [items[i] for i in chosen_indices]
    else:
        full_passes = int(upsample_factor)
        remainder = upsample_factor - full_passes
        selected = []
        for rep in range(full_passes):
            for rec in items:
                selected.append(
                    IndexedRecord(
                        source_name=rec.source_name,
                        file_path=rec.file_path,
                        byte_offset=rec.byte_offset,
                        byte_len=rec.byte_len,
                        content_hash=rec.content_hash,
                        rep=rep,
                    )
                )
        extra_count = round(len(items) * remainder)
        if extra_count > 0:
            rng = random.Random(f"{seed}:sample:{source_name}")
            chosen_indices = sorted(rng.sample(range(len(items)), k=min(extra_count, len(items))))
            for i in chosen_indices:
                rec = items[i]
                selected.append(
                    IndexedRecord(
                        source_name=rec.source_name,
                        file_path=rec.file_path,
                        byte_offset=rec.byte_offset,
                        byte_len=rec.byte_len,
                        content_hash=rec.content_hash,
                        rep=full_passes,
                    )
                )

    if max_examples is not None and len(selected) > max_examples:
        rng = random.Random(f"{seed}:cap:{source_name}")
        chosen_indices = sorted(rng.sample(range(len(selected)), k=max_examples))
        selected = [selected[i] for i in chosen_indices]

    return selected


def _build_output_id(raw_id: Any, source_name: str, content_hash: str, rep: int) -> str:
    if isinstance(raw_id, str) and raw_id.strip():
        base = raw_id.strip()
        prefix = f"{source_name}__"
        if not base.startswith(prefix):
            base = f"{prefix}{base}"
    else:
        base = f"{source_name}__{content_hash[:16]}"
    if rep > 0:
        return f"{base}__rep{rep}"
    return base


def mix_sft_datasets(
    *,
    sources: Sequence[tuple[str, Path]],
    output_dir: Path,
    upsample: dict[str, float] | None = None,
    max_train_examples: dict[str, int] | None = None,
    exclude_domain_patterns: Sequence[tuple[str | None, re.Pattern[str]]] = (),
    exclude_sub_topic_patterns: Sequence[tuple[str | None, re.Pattern[str]]] = (),
    dedup: bool = True,
    filter_repetition: bool = True,
    shuffle_eval: bool = False,
    seed: int = DEFAULT_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Merge multiple split SFT datasets with leak-free deduplication and shuffling."""
    if not sources:
        raise ValueError("At least one --source NAME=DIR must be provided")

    source_names = [name for name, _ in sources]
    if len(set(source_names)) != len(source_names):
        raise ValueError(f"Duplicate source names in {source_names}")
    known_sources = set(source_names)

    upsample_map = dict(upsample or {})
    for name, factor in upsample_map.items():
        if name not in known_sources:
            raise ValueError(f"Unknown source {name!r} in upsample; known: {source_names}")
        if factor <= 0.0:
            raise ValueError(f"Upsample factor for {name!r} must be > 0, got {factor}")

    cap_map = dict(max_train_examples or {})
    for name, cap in cap_map.items():
        if name not in known_sources:
            raise ValueError(f"Unknown source {name!r} in max_train_examples; known: {source_names}")
        if cap < 1:
            raise ValueError(f"Max train examples for {name!r} must be >= 1, got {cap}")

    resolved_sources: list[tuple[str, Path]] = []
    source_split_files: dict[str, dict[str, Path]] = {}
    for name, raw_dir in sources:
        src_dir = raw_dir.expanduser().resolve()
        if not src_dir.is_dir():
            raise NotADirectoryError(f"Source directory for {name!r} not found: {src_dir}")
        resolved_sources.append((name, src_dir))
        source_split_files[name] = {
            split_name: tokenize_sft._resolve_split_file(src_dir, split_name)
            for split_name in OUTPUT_SPLITS
        }

    resolved_output = output_dir.expanduser().resolve()
    if resolved_output.exists() and any(resolved_output.iterdir()) and not overwrite:
        raise FileExistsError(
            f"{resolved_output} is not empty; pass --overwrite to replace its files"
        )
    resolved_output.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    repetition_reasons: Counter[str] = Counter()
    excluded_by_source: dict[str, Counter[str]] = {name: Counter() for name in source_names}
    seen_test_hashes: set[str] = set()
    seen_val_hashes: set[str] = set()
    seen_train_hashes: set[str] = set()

    split_records: dict[str, list[IndexedRecord]] = {}

    for split_name in PROCESS_ORDER:
        per_source_items: dict[str, list[IndexedRecord]] = {name: [] for name in source_names}
        for name, _ in resolved_sources:
            split_path = source_split_files[name][split_name]
            with split_path.open("rb") as handle:
                pbar = tqdm(
                    desc=f"Indexing {name}/{split_name}",
                    unit="rows",
                    leave=False,
                )
                try:
                    while True:
                        offset = handle.tell()
                        raw_line = handle.readline()
                        if not raw_line:
                            break
                        if not raw_line.strip():
                            continue
                        counts[f"scanned_{split_name}"] += 1
                        counts["total_scanned"] += 1
                        pbar.update(1)

                        obj = json.loads(raw_line.decode("utf-8"))
                        if not isinstance(obj, dict):
                            raise ValueError(f"Expected JSON object in {split_path}@{offset}")

                        if _matches_scoped_patterns(
                            name,
                            (obj.get("domain"), obj.get("topic")),
                            exclude_domain_patterns,
                        ):
                            counts["excluded_by_domain"] += 1
                            excluded_by_source[name]["excluded_by_domain"] += 1
                            continue
                        if _matches_scoped_patterns(
                            name,
                            (obj.get("task"), obj.get("sub_topic")),
                            exclude_sub_topic_patterns,
                        ):
                            counts["excluded_by_sub_topic"] += 1
                            excluded_by_source[name]["excluded_by_sub_topic"] += 1
                            continue

                        ex_id = str(obj.get("id") or f"{name}@{offset}")
                        cleaned_messages = _clean_messages(obj.get("messages"), ex_id)
                        if filter_repetition:
                            rep_reason = sft_content_filters.conversation_has_repetition_loop(
                                cleaned_messages
                            )
                            if rep_reason is not None:
                                counts["excluded_by_repetition_loop"] += 1
                                repetition_reasons[rep_reason] += 1
                                excluded_by_source[name]["excluded_by_repetition_loop"] += 1
                                continue
                        canonical = json.dumps(
                            cleaned_messages, ensure_ascii=False, separators=(",", ":")
                        )
                        content_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

                        if dedup:
                            if split_name == "test":
                                if content_hash in seen_test_hashes:
                                    counts["duplicates_removed"] += 1
                                    excluded_by_source[name]["duplicates_removed"] += 1
                                    continue
                                seen_test_hashes.add(content_hash)
                            elif split_name == "validation":
                                if content_hash in seen_test_hashes:
                                    counts["cross_split_leaks_removed"] += 1
                                    excluded_by_source[name]["cross_split_leaks_removed"] += 1
                                    continue
                                if content_hash in seen_val_hashes:
                                    counts["duplicates_removed"] += 1
                                    excluded_by_source[name]["duplicates_removed"] += 1
                                    continue
                                seen_val_hashes.add(content_hash)
                            else:
                                if content_hash in seen_test_hashes or content_hash in seen_val_hashes:
                                    counts["cross_split_leaks_removed"] += 1
                                    excluded_by_source[name]["cross_split_leaks_removed"] += 1
                                    continue
                                if content_hash in seen_train_hashes:
                                    counts["duplicates_removed"] += 1
                                    excluded_by_source[name]["duplicates_removed"] += 1
                                    continue
                                seen_train_hashes.add(content_hash)

                        per_source_items[name].append(
                            IndexedRecord(
                                source_name=name,
                                file_path=split_path,
                                byte_offset=offset,
                                byte_len=len(raw_line),
                                content_hash=content_hash,
                                rep=0,
                            )
                        )
                finally:
                    pbar.close()

        combined: list[IndexedRecord] = []
        if split_name == "train":
            for name in source_names:
                sampled = _sample_train_items(
                    per_source_items[name],
                    source_name=name,
                    upsample_factor=upsample_map.get(name, 1.0),
                    max_examples=cap_map.get(name),
                    seed=seed,
                )
                combined.extend(sampled)
            random.Random(f"{seed}:shuffle:train").shuffle(combined)
        else:
            for name in source_names:
                combined.extend(per_source_items[name])
            if shuffle_eval:
                random.Random(f"{seed}:shuffle:{split_name}").shuffle(combined)

        if not combined:
            raise ValueError(
                f"Merged split {split_name!r} received 0 examples; "
                f"counts={dict(sorted(counts.items()))}"
            )
        split_records[split_name] = combined

    split_metadata: dict[str, Any] = {}
    tmp_paths: dict[str, Path] = {}
    open_readers: dict[Path, Any] = {}

    try:
        for split_name in OUTPUT_SPLITS:
            records = split_records[split_name]
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{split_name}.jsonl.",
                suffix=".tmp",
                dir=str(resolved_output),
            )
            tmp_path = Path(tmp_name)
            tmp_paths[split_name] = tmp_path

            hasher = hashlib.sha256()
            by_source: Counter[str] = Counter()

            with os.fdopen(fd, "wb") as out_handle:
                for rec in tqdm(records, desc=f"Writing {split_name}.jsonl", unit="rows"):
                    reader = open_readers.get(rec.file_path)
                    if reader is None:
                        reader = rec.file_path.open("rb")
                        open_readers[rec.file_path] = reader
                    reader.seek(rec.byte_offset)
                    raw_line = reader.read(rec.byte_len)
                    obj = json.loads(raw_line.decode("utf-8"))

                    cleaned_messages = [
                        {"role": m["role"], "content": m["content"].strip()}
                        for m in obj["messages"]
                    ]
                    out_obj: dict[str, Any] = {
                        "id": _build_output_id(
                            obj.get("id"), rec.source_name, rec.content_hash, rec.rep
                        ),
                        "messages": cleaned_messages,
                        "source_dataset": rec.source_name,
                    }
                    for field in PROVENANCE_FIELDS:
                        val = obj.get(field)
                        if val is not None:
                            out_obj[field] = val

                    line_bytes = (json.dumps(out_obj, ensure_ascii=False) + "\n").encode("utf-8")
                    out_handle.write(line_bytes)
                    hasher.update(line_bytes)
                    by_source[rec.source_name] += 1

                out_handle.flush()
                os.fsync(out_handle.fileno())

            total_split = len(records)
            split_metadata[split_name] = {
                "file": f"{split_name}.jsonl",
                "sha256": hasher.hexdigest(),
                "examples": total_split,
                "by_source": {
                    name: {
                        "examples": by_source[name],
                        "pct": round(100.0 * by_source[name] / total_split, 2),
                    }
                    for name in source_names
                },
            }

        for reader in open_readers.values():
            reader.close()
        open_readers.clear()

        for split_name, tmp_path in tmp_paths.items():
            os.replace(tmp_path, resolved_output / f"{split_name}.jsonl")
        tmp_paths.clear()
    except BaseException:
        for reader in open_readers.values():
            try:
                reader.close()
            except OSError:
                pass
        for tmp_path in tmp_paths.values():
            tmp_path.unlink(missing_ok=True)
        raise

    metadata: dict[str, Any] = {
        "format_version": 1,
        "dataset": "mixed_sft",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "dedup": dedup,
        "filter_repetition": filter_repetition,
        "repetition_reasons": dict(sorted(repetition_reasons.items())),
        "shuffle_eval": shuffle_eval,
        "sources": {name: str(path) for name, path in resolved_sources},
        "upsample": {name: upsample_map.get(name, 1.0) for name in source_names},
        "max_train_examples": cap_map,
        "exclude_domain_patterns": [
            f"{src}={pat.pattern}" if src else pat.pattern
            for src, pat in exclude_domain_patterns
        ],
        "exclude_sub_topic_patterns": [
            f"{src}={pat.pattern}" if src else pat.pattern
            for src, pat in exclude_sub_topic_patterns
        ],
        "counts": dict(sorted(counts.items())),
        "excluded_by_source": {
            name: dict(sorted(c.items())) for name, c in excluded_by_source.items() if c
        },
        "splits": split_metadata,
    }
    _atomic_write_json(resolved_output / "metadata.json", metadata)

    print(f"\n=== Mixed SFT Dataset: {resolved_output} ===")
    print(
        f"Scanned: {counts['total_scanned']:,} | "
        f"Domain/sub-topic excluded: {counts['excluded_by_domain']:,}/{counts['excluded_by_sub_topic']:,} | "
        f"Repetition loops removed: {counts['excluded_by_repetition_loop']:,} | "
        f"Dups removed: {counts['duplicates_removed']:,} | "
        f"Cross-split leaks removed: {counts['cross_split_leaks_removed']:,}"
    )
    for split_name in OUTPUT_SPLITS:
        info = split_metadata[split_name]
        mix_str = ", ".join(
            f"{name}={info['by_source'][name]['examples']:,} ({info['by_source'][name]['pct']}%)"
            for name in source_names
        )
        print(f"  {split_name:<10} {info['examples']:>8,} examples -> {mix_str}")
    print(f"Metadata written to: {resolved_output / 'metadata.json'}\n")
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge multiple filtered SFT JSONL datasets (train/validation/test) into a single "
            "shuffled, leak-free, deduplicated dataset ready for tokenize_sft.py."
        )
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        metavar="NAME=DIR",
        help="Repeatable source dataset mapping (e.g. --source dromedario=~/sft-datasets/dromedario-3-it-full-filtered)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for merged train.jsonl / validation.jsonl / test.jsonl",
    )
    parser.add_argument(
        "--upsample",
        action="append",
        default=[],
        metavar="NAME=FACTOR",
        help="Repeatable train-split multiplier > 0 (e.g. --upsample nemotron=2.0 or --upsample dromedario=0.5)",
    )
    parser.add_argument(
        "--max-train-examples",
        action="append",
        default=[],
        metavar="NAME=N",
        help="Repeatable deterministic cap on train examples for a source (applied after upsampling)",
    )
    parser.add_argument(
        "--exclude-domain",
        action="append",
        default=[],
        metavar="[NAME=]REGEX",
        help="Repeatable case-insensitive regex matching domain/topic to exclude (optionally scoped with NAME=)",
    )
    parser.add_argument(
        "--exclude-sub-topic",
        action="append",
        default=[],
        metavar="[NAME=]REGEX",
        help="Repeatable case-insensitive regex matching task/sub_topic to exclude (optionally scoped with NAME=)",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="Disable exact canonical message deduplication and cross-split leak checks",
    )
    parser.add_argument(
        "--no-filter-repetition",
        action="store_true",
        help="Disable degenerate assistant repetition-loop filtering",
    )
    parser.add_argument(
        "--shuffle-eval",
        action="store_true",
        help="Also shuffle validation and test splits (train is always shuffled)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic random seed (default: {DEFAULT_SEED})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing files in --output-dir",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        sources = [_parse_kv_source(spec) for spec in args.source]
        known = {name for name, _ in sources}
        upsample = dict(_parse_kv_float(spec, "--upsample") for spec in args.upsample)
        max_train = dict(_parse_kv_int(spec, "--max-train-examples") for spec in args.max_train_examples)
        excl_domain = [
            _parse_scoped_regex(spec, known, "--exclude-domain")
            for spec in args.exclude_domain
        ]
        excl_sub = [
            _parse_scoped_regex(spec, known, "--exclude-sub-topic")
            for spec in args.exclude_sub_topic
        ]
    except ValueError as exc:
        raise SystemExit(f"Argument error: {exc}") from exc

    mix_sft_datasets(
        sources=sources,
        output_dir=args.output_dir,
        upsample=upsample,
        max_train_examples=max_train,
        exclude_domain_patterns=excl_domain,
        exclude_sub_topic_patterns=excl_sub,
        dedup=not args.no_dedup,
        filter_repetition=not args.no_filter_repetition,
        shuffle_eval=args.shuffle_eval,
        seed=args.seed,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
