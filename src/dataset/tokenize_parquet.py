"""Tokenize local Parquet text shards into sharded uint16 training/validation artifacts."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pyarrow.parquet as pq
import sentencepiece as spm

try:
    from build_dataset import (
        ArtifactBuilder,
        DEFAULT_SHARD_TOKENS,
        encode_document,
        sha256_file,
        validate_tokenizer,
    )
except ModuleNotFoundError:
    from src.dataset.build_dataset import (
        ArtifactBuilder,
        DEFAULT_SHARD_TOKENS,
        encode_document,
        sha256_file,
        validate_tokenizer,
    )


DEFAULT_VAL_HOLDOUT_PERMILLE = 20
DEFAULT_TEXT_COLUMN = "text"
DEFAULT_DOC_BATCH_SIZE = 512

_WORKER_TOKENIZER: spm.SentencePieceProcessor | None = None


def normalized_text_hash(text: str) -> str:
    """Return a whitespace-normalized SHA-256 hex digest for a document."""
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def split_bucket(text: str, modulus: int = 1_000) -> int:
    """Assign a deterministic integer bucket in [0, modulus) from document text."""
    digest = hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % modulus


def is_validation_document(text: str, holdout_permille: int) -> bool:
    """Return True if a document hashes into the validation holdout slice."""
    if not 0 <= holdout_permille < 1_000:
        raise ValueError(
            f"val_holdout_permille must be in [0, 1000), got {holdout_permille}"
        )
    return holdout_permille > 0 and split_bucket(text, 1_000) < holdout_permille


def list_parquet_files(
    input_dir: Path, max_input_files: int | None = None
) -> list[Path]:
    """Return sorted Parquet files from a directory, optionally capped."""
    resolved = input_dir.expanduser().resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"Parquet input directory not found: {resolved}")
    files = sorted(path for path in resolved.glob("*.parquet") if path.is_file())
    if not files:
        raise FileNotFoundError(f"no Parquet files found in {resolved}")
    if max_input_files is not None:
        if max_input_files < 1:
            raise ValueError("--max-input-files must be >= 1")
        files = files[:max_input_files]
    return files


def iter_parquet_file_texts(
    path: Path,
    *,
    text_column: str = DEFAULT_TEXT_COLUMN,
    batch_size: int = 1024,
) -> Iterator[str]:
    """Yield stripped, non-empty text strings from one Parquet file."""
    parquet_file = pq.ParquetFile(path)
    if text_column not in parquet_file.schema_arrow.names:
        raise ValueError(
            f"Column {text_column!r} not found in {path}; "
            f"available columns: {parquet_file.schema_arrow.names}"
        )
    for batch in parquet_file.iter_batches(batch_size=batch_size, columns=[text_column]):
        for value in batch.column(0).to_pylist():
            if isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    yield stripped


def iter_parquet_texts(
    parquet_files: Sequence[Path],
    *,
    text_column: str = DEFAULT_TEXT_COLUMN,
    batch_size: int = 1024,
) -> Iterator[str]:
    """Yield stripped, non-empty text strings across ordered Parquet files."""
    for path in parquet_files:
        yield from iter_parquet_file_texts(
            path, text_column=text_column, batch_size=batch_size
        )


def _init_worker(tokenizer_path: str) -> None:
    global _WORKER_TOKENIZER
    tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)
    validate_tokenizer(tokenizer)
    _WORKER_TOKENIZER = tokenizer


def _encode_batch(items: list[tuple[str, str]]) -> list[tuple[str, list[int], int]]:
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("worker tokenizer is not initialized")
    tokenizer = _WORKER_TOKENIZER
    return [
        (split, encode_document(tokenizer, text), len(text.encode("utf-8")))
        for split, text in items
    ]


def _encode_batch_local(
    tokenizer: spm.SentencePieceProcessor, items: list[tuple[str, str]]
) -> list[tuple[str, list[int], int]]:
    return [
        (split, encode_document(tokenizer, text), len(text.encode("utf-8")))
        for split, text in items
    ]


def _cleanup_builder(builder: ArtifactBuilder | None) -> None:
    if builder is None:
        return
    try:
        builder.writer.close()
    except OSError:
        pass
    shutil.rmtree(builder.temporary_dir, ignore_errors=True)


def tokenize_parquet(
    *,
    input_dir: Path,
    tokenizer_path: Path,
    output_dir: Path,
    text_column: str = DEFAULT_TEXT_COLUMN,
    train_name: str = "train",
    val_name: str = "validation",
    train_tokens: int = 0,
    val_tokens: int = 0,
    val_holdout_permille: int = DEFAULT_VAL_HOLDOUT_PERMILLE,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    workers: int = 1,
    max_input_files: int | None = None,
    overwrite: bool = False,
    doc_batch_size: int = DEFAULT_DOC_BATCH_SIZE,
) -> dict[str, Any]:
    """Tokenize local Parquet shards into sharded uint16 train and val artifacts."""
    if train_tokens < 0:
        raise ValueError("--train-tokens must be >= 0")
    if val_tokens < 0:
        raise ValueError("--val-tokens must be >= 0")
    if not 0 <= val_holdout_permille < 1_000:
        raise ValueError("--val-holdout-permille must be in [0, 1000)")
    if val_tokens > 0 and val_holdout_permille == 0:
        raise ValueError("--val-holdout-permille must be > 0 when --val-tokens > 0")
    if val_tokens > 0 and train_name == val_name:
        raise ValueError("--train-name and --val-name must be distinct")
    if shard_tokens <= 0:
        raise ValueError("--shard-tokens must be > 0")
    if workers < 1:
        raise ValueError("--workers must be >= 1")
    if doc_batch_size < 1:
        raise ValueError("doc_batch_size must be >= 1")

    resolved_tokenizer = tokenizer_path.expanduser().resolve()
    if not resolved_tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer model not found: {resolved_tokenizer}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(resolved_tokenizer))
    validate_tokenizer(tokenizer)
    tokenizer_sha256 = sha256_file(resolved_tokenizer)

    resolved_input_dir = input_dir.expanduser().resolve()
    parquet_files = list_parquet_files(resolved_input_dir, max_input_files)

    resolved_output_dir = output_dir.expanduser().resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    train_builder: ArtifactBuilder | None = None
    val_builder: ArtifactBuilder | None = None
    try:
        train_builder = ArtifactBuilder(
            resolved_output_dir, train_name, shard_tokens, overwrite
        )
        if val_tokens > 0:
            val_builder = ArtifactBuilder(
                resolved_output_dir, val_name, shard_tokens, overwrite
            )

        train_remaining: int | None = train_tokens if train_tokens > 0 else None
        val_remaining: int = val_tokens
        train_done = False
        val_done = val_builder is None

        train_docs_written = 0
        val_docs_written = 0
        train_source_bytes = 0
        val_source_bytes = 0
        train_ends_at_boundary = True
        val_ends_at_boundary = True
        scanned_files: list[str] = []

        def consume_encoded(encoded_items: list[tuple[str, list[int], int]]) -> bool:
            nonlocal train_remaining, val_remaining, train_done, val_done
            nonlocal train_docs_written, val_docs_written
            nonlocal train_source_bytes, val_source_bytes
            nonlocal train_ends_at_boundary, val_ends_at_boundary

            for split, tokens, text_bytes in encoded_items:
                if split == "train":
                    if train_done:
                        continue
                    if train_remaining is None:
                        train_builder.writer.write(tokens)
                        train_source_bytes += text_bytes
                        train_docs_written += 1
                        train_ends_at_boundary = True
                    else:
                        take = min(train_remaining, len(tokens))
                        train_builder.writer.write(tokens[:take])
                        train_source_bytes += (
                            text_bytes
                            if take >= len(tokens)
                            else (
                                len(tokenizer.decode(list(tokens[1:take])).encode("utf-8"))
                                if take > 1
                                else 0
                            )
                        )
                        train_remaining -= take
                        train_docs_written += 1
                        if train_remaining == 0:
                            train_ends_at_boundary = take == len(tokens)
                            train_done = True
                else:
                    if val_done or val_builder is None:
                        continue
                    take = min(val_remaining, len(tokens))
                    val_builder.writer.write(tokens[:take])
                    val_source_bytes += (
                        text_bytes
                        if take >= len(tokens)
                        else (
                            len(tokenizer.decode(list(tokens[1:take])).encode("utf-8"))
                            if take > 1
                            else 0
                        )
                    )
                    val_remaining -= take
                    val_docs_written += 1
                    if val_remaining == 0:
                        val_ends_at_boundary = take == len(tokens)
                        val_done = True
                if train_done and val_done:
                    return True
            return train_done and val_done

        max_in_flight = workers * 2
        executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(resolved_tokenizer),),
            )
            if workers > 1
            else None
        )
        try:
            for path in parquet_files:
                if train_done and val_done:
                    break
                scanned_files.append(path.name)
                pending: deque[Future[list[tuple[str, list[int], int]]]] = deque()
                batch: list[tuple[str, str]] = []

                for text in iter_parquet_file_texts(path, text_column=text_column):
                    split = (
                        "validation"
                        if is_validation_document(text, val_holdout_permille)
                        else "train"
                    )
                    if split == "train" and train_done:
                        continue
                    if split == "validation" and val_done:
                        continue

                    batch.append((split, text))
                    if len(batch) < doc_batch_size:
                        continue

                    if executor is None:
                        stopped = consume_encoded(_encode_batch_local(tokenizer, batch))
                        batch = []
                        if stopped:
                            break
                    else:
                        pending.append(executor.submit(_encode_batch, batch))
                        batch = []
                        if len(pending) >= max_in_flight:
                            if consume_encoded(pending.popleft().result()):
                                break

                if not (train_done and val_done) and batch:
                    if executor is None:
                        consume_encoded(_encode_batch_local(tokenizer, batch))
                    else:
                        pending.append(executor.submit(_encode_batch, batch))
                    batch = []

                if executor is not None:
                    while pending and not (train_done and val_done):
                        consume_encoded(pending.popleft().result())
                    for leftover in pending:
                        leftover.cancel()

                if train_done and val_done:
                    break
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        actual_train = train_builder.writer.total_tokens
        if train_tokens > 0 and actual_train < train_tokens:
            raise RuntimeError(
                f"training corpus exhausted after {actual_train:,} tokens; "
                f"requested {train_tokens:,}"
            )
        if actual_train == 0:
            raise RuntimeError(
                f"no training tokens produced from {resolved_input_dir}"
            )
        if val_builder is not None and val_builder.writer.total_tokens < val_tokens:
            raise RuntimeError(
                f"validation holdout exhausted after {val_builder.writer.total_tokens:,} tokens; "
                f"requested {val_tokens:,}"
            )

        dataset_name = (
            resolved_input_dir.parent.name
            if resolved_input_dir.name == "data"
            else resolved_input_dir.name
        )
        shared_metadata: dict[str, object] = {
            "dataset": {
                "name": dataset_name,
                "input_dir": str(resolved_input_dir),
                "text_column": text_column,
                "val_holdout_permille": val_holdout_permille,
                "split_assignment": (
                    f"sha256(normalized_text)[:8] mod 1000 < {val_holdout_permille} is validation"
                ),
                "parquet_files_scanned": scanned_files,
            },
            "tokenizer": {
                "file": str(resolved_tokenizer),
                "sha256": tokenizer_sha256,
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
            },
            "document_encoding": ["BOS", "content", "EOS"],
        }

        train_builder.finish(
            {
                **shared_metadata,
                "split": "train",
                "target_token_count": train_tokens if train_tokens > 0 else actual_train,
                "documents_written": train_docs_written,
                "source_text_byte_count": train_source_bytes,
                "ends_at_document_boundary": train_ends_at_boundary,
            }
        )
        summary: dict[str, Any] = {
            "train": {
                "dir": str(train_builder.final_dir),
                "tokens": actual_train,
                "documents": train_docs_written,
                "shards": len(train_builder.writer.shards),
            },
            "tokenizer_sha256": tokenizer_sha256,
            "vocab_size": tokenizer.vocab_size(),
            "parquet_files_scanned": len(scanned_files),
        }

        if val_builder is not None:
            actual_val = val_builder.writer.total_tokens
            val_builder.finish(
                {
                    **shared_metadata,
                    "split": "validation",
                    "target_token_count": val_tokens,
                    "documents_written": val_docs_written,
                    "source_text_byte_count": val_source_bytes,
                    "ends_at_document_boundary": val_ends_at_boundary,
                }
            )
            summary["validation"] = {
                "dir": str(val_builder.final_dir),
                "tokens": actual_val,
                "documents": val_docs_written,
                "shards": len(val_builder.writer.shards),
            }

        return summary
    except BaseException:
        _cleanup_builder(train_builder)
        _cleanup_builder(val_builder)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Directory containing input *.parquet files",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to SentencePiece tokenizer.model",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Parent directory where train/validation token artifacts are written",
    )
    parser.add_argument(
        "--text-column",
        default=DEFAULT_TEXT_COLUMN,
        help=f"Parquet text column name (default: {DEFAULT_TEXT_COLUMN})",
    )
    parser.add_argument(
        "--train-name",
        default="train",
        help="Subdirectory name for the training token artifact (default: train)",
    )
    parser.add_argument(
        "--val-name",
        default="validation",
        help="Subdirectory name for the validation token artifact (default: validation)",
    )
    parser.add_argument(
        "--train-tokens",
        type=int,
        default=0,
        help="Exact training token budget (0 tokenizes all training documents)",
    )
    parser.add_argument(
        "--val-tokens",
        type=int,
        default=0,
        help="Exact validation token budget (0 skips validation output)",
    )
    parser.add_argument(
        "--val-holdout-permille",
        type=int,
        default=DEFAULT_VAL_HOLDOUT_PERMILLE,
        help=(
            "Deterministic per-mille holdout reserved for validation "
            f"(default: {DEFAULT_VAL_HOLDOUT_PERMILLE})"
        ),
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=f"Maximum tokens per binary shard (default: {DEFAULT_SHARD_TOKENS:,})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for parallel SentencePiece encoding (default: 1)",
    )
    parser.add_argument(
        "--max-input-files",
        type=int,
        help="Optional cap on the number of sorted Parquet files to scan",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output artifact directories",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = tokenize_parquet(
        input_dir=args.input_dir,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        text_column=args.text_column,
        train_name=args.train_name,
        val_name=args.val_name,
        train_tokens=args.train_tokens,
        val_tokens=args.val_tokens,
        val_holdout_permille=args.val_holdout_permille,
        shard_tokens=args.shard_tokens,
        workers=args.workers,
        max_input_files=args.max_input_files,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
