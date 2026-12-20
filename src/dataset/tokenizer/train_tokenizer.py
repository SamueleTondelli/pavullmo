"""Train SentencePiece from either legacy streaming data or frozen documents."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Iterator, Sequence

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[3] / "artifacts" / "cache" / "huggingface"))

from datasets import load_dataset
import pyarrow.parquet as pq
import sentencepiece as spm
from tqdm import tqdm

try:
    from src.dataset.tokenize_parquet import (
        is_validation_document,
        iter_parquet_texts,
        list_parquet_files,
    )
except ModuleNotFoundError:
    _dataset_dir = str(Path(__file__).resolve().parents[1])
    if _dataset_dir not in sys.path:
        sys.path.insert(0, _dataset_dir)
    from tokenize_parquet import (
        is_validation_document,
        iter_parquet_texts,
        list_parquet_files,
    )


DATASET = "gsarti/clean_mc4_it"
VARIANT = "tiny"
N_THREADS = 8
DEFAULT_MIXTURE = "balanced"
DEFAULT_MAX_SENTENCE_LENGTH = 65_536


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab-size", type=int, required=True)
    parser.add_argument(
        "--byte-budget",
        type=int,
        required=True,
        help="raw UTF-8 text bytes used to train the tokenizer",
    )
    parser.add_argument(
        "--model-prefix",
        type=str,
        required=True,
        help="directory where tokenizer.model and tokenizer.vocab are saved",
    )
    parser.add_argument(
        "--documents-dir",
        type=Path,
        help="tokenizer-independent corpus produced by build_dataset.py --documents-only",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        help="directory of flat Parquet shards (e.g. fw2-hq-filtered/data)",
    )
    parser.add_argument(
        "--text-column",
        default="text",
        help="text column name when reading --parquet-dir (default: text)",
    )
    parser.add_argument(
        "--val-holdout-permille",
        type=int,
        default=20,
        help="validation holdout per-mille excluded when reading --parquet-dir (default: 20)",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=N_THREADS,
        help=f"SentencePiece trainer threads (default: {N_THREADS})",
    )
    parser.add_argument(
        "--max-input-files",
        type=int,
        help="optional cap on Parquet files read from --parquet-dir",
    )
    parser.add_argument(
        "--mixture",
        default=DEFAULT_MIXTURE,
        help=f"source weights from the corpus manifest (default: {DEFAULT_MIXTURE})",
    )
    parser.add_argument(
        "--max-sentence-length",
        type=int,
        default=DEFAULT_MAX_SENTENCE_LENGTH,
        help=(
            "maximum UTF-8 sentence length accepted by SentencePiece; the larger "
            "default accommodates the pipeline's document chunks"
        ),
    )
    parser.add_argument(
        "--character-coverage",
        type=float,
        default=1.0,
        help=(
            "SentencePiece character coverage in (0, 1] (default: 1.0; use 0.9995 "
            "or 0.9999 with byte_fallback=True to avoid rare-Unicode vocab bloat)"
        ),
    )
    parser.add_argument(
        "--split-digits",
        action="store_true",
        help="split all digits into individual single-character tokens",
    )
    parser.add_argument(
        "--preserve-whitespace",
        action="store_true",
        help=(
            "preserve newlines, tabs, and repeated spaces via "
            "normalization_rule_name='identity', remove_extra_whitespaces=False, "
            "and allow_whitespace_only_pieces=True"
        ),
    )
    return parser.parse_args(argv)


def byte_allocations(total: int, weights: dict[str, float]) -> dict[str, int]:
    if any(weight < 0 for weight in weights.values()):
        raise ValueError(f"mixture weights must be non-negative: {weights}")
    keys = list(weights)
    positive_keys = [key for key in keys if weights[key] > 0]
    if not positive_keys:
        raise ValueError(f"mixture weights must include a positive weight: {weights}")
    result = {key: int(total * weights[key]) for key in keys}
    result[positive_keys[-1]] += total - sum(result.values())
    return result


def legacy_text_iterator(byte_budget: int, stats: dict[str, int]) -> Iterator[str]:
    dataset = load_dataset(DATASET, VARIANT, split="train", streaming=True)
    for document in dataset:
        if stats["bytes"] >= byte_budget:
            break
        text = document["text"].strip()
        if not text:
            continue
        text_bytes = len(text.encode("utf-8"))
        stats["bytes"] += text_bytes
        stats["documents"] += 1
        yield text


def materialized_source_texts(source_dir: Path) -> Iterator[str]:
    files = sorted(source_dir.glob("part-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet document shards in {source_dir}")
    for path in files:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["text"]):
            yield from batch.column("text").to_pylist()


def materialized_text_iterator(
    documents_dir: Path,
    byte_budget: int,
    mixture: str,
    stats: dict[str, object],
) -> Iterator[str]:
    manifest_path = documents_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"materialized corpus manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get('format_version') != 2 or not manifest.get('deduplication'):
        raise ValueError('Rebuild frozen documents with global deduplication before tokenizer training')
    stats['document_manifest_sha256'] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    stats['temporary_splits'] = manifest.get('temporary', False)
    mixtures = manifest.get("mixtures", {})
    if mixture not in mixtures:
        raise ValueError(
            f"mixture {mixture!r} not found in {manifest_path}; "
            f"available: {sorted(mixtures)}"
        )
    weights = mixtures[mixture]
    targets = byte_allocations(byte_budget, weights)
    source_stats: dict[str, dict[str, int]] = {}
    stats["mixture"] = mixture
    stats["weights"] = weights
    stats["sources"] = source_stats

    for source, target in targets.items():
        if target == 0:
            source_stats[source] = {
                "target_bytes": 0,
                "actual_bytes": 0,
                "chunks": 0,
            }
            continue
        directory = documents_dir / 'train' / source
        records = manifest['partitions']['train'][source]['files']
        if {p.name for p in directory.glob('part-*.parquet')} != {r['file'] for r in records}:
            raise ValueError(f'Shard inventory mismatch: {directory}')
        for record in records:
            digest = hashlib.sha256()
            with (directory / record['file']).open('rb') as file:
                for block in iter(lambda: file.read(1024*1024), b''):
                    digest.update(block)
            if digest.hexdigest() != record['sha256']:
                raise ValueError(f'Shard checksum mismatch: {directory / record["file"]}')
        used = 0
        documents = 0
        for text in materialized_source_texts(documents_dir / "train" / source):
            if used >= target:
                break
            text_bytes = len(text.encode("utf-8"))
            used += text_bytes
            documents += 1
            yield text
        if used < target:
            raise RuntimeError(
                f"materialized source {source!r} supplied {used:,} bytes; "
                f"tokenizer mixture requires at least {target:,}"
            )
        source_stats[source] = {
            "target_bytes": target,
            "actual_bytes": used,
            "chunks": documents,
        }


def chunk_text_by_utf8_bytes(text: str, max_bytes: int) -> Iterator[str]:
    """Split long documents cleanly within SentencePiece's UTF-8 byte sentence limit."""
    if max_bytes <= 0:
        raise ValueError("max_bytes must be positive")
    if len(text.encode("utf-8")) <= max_bytes:
        yield text
        return

    current_lines: list[str] = []
    current_bytes = 0

    def flush_current() -> Iterator[str]:
        nonlocal current_lines, current_bytes
        if current_lines:
            yield "\n".join(current_lines)
            current_lines = []
            current_bytes = 0

    for line in text.splitlines():
        if not line:
            continue
        line_bytes = len(line.encode("utf-8"))
        if line_bytes > max_bytes:
            yield from flush_current()
            raw = line.encode("utf-8")
            pos = 0
            while pos < len(raw):
                end = min(pos + max_bytes, len(raw))
                if end < len(raw):
                    while end > pos and (raw[end] & 0xC0) == 0x80:
                        end -= 1
                    if end == pos:
                        # Advance over one complete multi-byte UTF-8 character if max_bytes < 4.
                        end = pos + 1
                        while end < len(raw) and (raw[end] & 0xC0) == 0x80:
                            end += 1
                piece = raw[pos:end].decode("utf-8").strip()
                if piece:
                    yield piece
                pos = end
            continue

        added_bytes = line_bytes + (1 if current_lines else 0)
        if current_lines and current_bytes + added_bytes > max_bytes:
            yield from flush_current()
            added_bytes = line_bytes
        current_lines.append(line)
        current_bytes += added_bytes

    yield from flush_current()


def parquet_text_iterator(
    parquet_dir: Path,
    byte_budget: int,
    *,
    text_column: str,
    val_holdout_permille: int,
    max_sentence_length: int,
    max_input_files: int | None,
    stats: dict[str, object],
) -> Iterator[str]:
    """Stream non-validation text chunks from local Parquet shards up to byte_budget."""
    files = list_parquet_files(parquet_dir, max_input_files)
    stats.update(
        {
            "bytes": 0,
            "documents": 0,
            "documents_skipped_val": 0,
            "chunks": 0,
            "val_holdout_permille": val_holdout_permille,
            "text_column": text_column,
            "parquet_files": [path.name for path in files],
        }
    )
    for text in iter_parquet_texts(files, text_column=text_column):
        if int(stats["bytes"]) >= byte_budget:
            break
        if is_validation_document(text, val_holdout_permille):
            stats["documents_skipped_val"] = int(stats["documents_skipped_val"]) + 1
            continue
        stats["documents"] = int(stats["documents"]) + 1
        for piece in chunk_text_by_utf8_bytes(text, max_sentence_length):
            if int(stats["bytes"]) >= byte_budget:
                break
            stats["bytes"] = int(stats["bytes"]) + len(piece.encode("utf-8"))
            stats["chunks"] = int(stats["chunks"]) + 1
            yield piece

    if int(stats["bytes"]) == 0:
        raise RuntimeError(f"no training text found in {parquet_dir}")


def progress_iterator(
    texts: Iterator[str], byte_budget: int, stats: dict[str, object]
) -> Iterator[str]:
    with tqdm(
        total=byte_budget,
        desc="Reading tokenizer corpus",
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
    ) as progress:
        previous = 0
        for text in texts:
            if "sources" in stats:
                # Per-source statistics are finalized at source boundaries, so
                # count this row directly while the current source is active.
                progress.update(len(text.encode("utf-8")))
            else:
                current = int(stats["bytes"])
                progress.update(current - previous)
                previous = current
            yield text


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if (
        args.vocab_size <= 0
        or args.byte_budget <= 0
        or args.num_threads <= 0
    ):
        raise ValueError(
            "--vocab-size, --byte-budget, and --num-threads must be positive"
        )
    if args.max_sentence_length < 4:
        raise ValueError("--max-sentence-length must be at least 4")
    if not (0.0 < args.character_coverage <= 1.0):
        raise ValueError("--character-coverage must be in (0, 1]")
    if args.documents_dir is not None and args.parquet_dir is not None:
        raise ValueError("specify at most one of --documents-dir or --parquet-dir")
    if not 0 <= args.val_holdout_permille < 1_000:
        raise ValueError("--val-holdout-permille must be in [0, 1000)")

    output_dir = Path(args.model_prefix)
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_prefix = output_dir / "tokenizer"
    stats: dict[str, object]
    if args.parquet_dir is not None:
        parquet_dir = args.parquet_dir.expanduser().resolve()
        stats = {}
        texts = parquet_text_iterator(
            parquet_dir,
            args.byte_budget,
            text_column=args.text_column,
            val_holdout_permille=args.val_holdout_permille,
            max_sentence_length=args.max_sentence_length,
            max_input_files=args.max_input_files,
            stats=stats,
        )
        source_description = str(parquet_dir)
    elif args.documents_dir is not None:
        documents_dir = args.documents_dir.resolve()
        stats = {}
        texts = materialized_text_iterator(
            documents_dir, args.byte_budget, args.mixture, stats
        )
        source_description = str(documents_dir)
    else:
        stats = {"bytes": 0, "documents": 0}
        texts = legacy_text_iterator(args.byte_budget, stats)  # type: ignore[arg-type]
        source_description = f"{DATASET}/{VARIANT} streaming train"

    print(
        f"Training vocab size {args.vocab_size:,} on {args.byte_budget:,} bytes "
        f"from {source_description}; saving to {tokenizer_prefix}.*"
    )
    train_kwargs: dict[str, object] = {
        "sentence_iterator": progress_iterator(texts, args.byte_budget, stats),
        "model_prefix": str(tokenizer_prefix),
        "vocab_size": args.vocab_size,
        "model_type": "bpe",
        "character_coverage": args.character_coverage,
        "byte_fallback": True,
        "split_digits": args.split_digits,
        "unk_id": 0,
        "bos_id": 1,
        "eos_id": 2,
        "pad_id": 3,
        "user_defined_symbols": ["<system>", "<user>", "<assistant>"],
        "num_threads": args.num_threads,
        "max_sentence_length": args.max_sentence_length,
    }
    if args.preserve_whitespace:
        train_kwargs.update(
            {
                "normalization_rule_name": "identity",
                "remove_extra_whitespaces": False,
                "allow_whitespace_only_pieces": True,
            }
        )
    spm.SentencePieceTrainer.train(**train_kwargs)
    metadata = {
        "vocab_size": args.vocab_size,
        "requested_byte_budget": args.byte_budget,
        "max_sentence_length": args.max_sentence_length,
        "character_coverage": args.character_coverage,
        "split_digits": args.split_digits,
        "preserve_whitespace": args.preserve_whitespace,
        "source": source_description,
        "statistics": stats,
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
