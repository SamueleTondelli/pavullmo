"""Sample source documents and build local, pre-tokenized datasets.

FineWeb2 Italian is the default source. Only documents with a GlotLID language
score of at least 0.98 are used. The legacy ``clean_mc4_it`` source remains
available through ``--source clean_mc4_it``.

``--sample-only`` writes an inspectable Parquet sample before tokenization. In
artifact-building mode, the training artifacts contain exactly 10M, 100M, and
1B tokens. Every document is encoded as ``[BOS, *content_tokens, EOS]``. A
size boundary can therefore cut through the final document; this is recorded
in the artifact metadata. Tokens are stored in sharded little-endian uint16
files so they can later be memory-mapped at any context length.
"""

from __future__ import annotations

import argparse
from array import array
from dataclasses import dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
from typing import Iterable, Iterator, Mapping, Sequence

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parents[2] / "artifacts" / "cache" / "huggingface"))

from datasets import load_dataset
import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
from tqdm import tqdm


DATASET_NAME = "gsarti/clean_mc4_it"
DATASET_VARIANT = "tiny"
FINEWEB2_DATASET_NAME = "HuggingFaceFW/fineweb-2"
FINEWEB2_DATASET_VARIANT = "ita_Latn"
DEFAULT_SOURCE = "fineweb2"
DEFAULT_LANGUAGE_SCORE = 0.98
DEFAULT_SAMPLE_DOCUMENTS = 10_000
DEFAULT_SHUFFLE_SEED = 42
DEFAULT_SHUFFLE_BUFFER = 10_000
DEFAULT_SAMPLE_SOURCE_SHARDS = 85
TRAIN_TARGETS = {
    "10m": 10_000_000,
    "100m": 100_000_000,
    "1b": 1_000_000_000,
}
DEFAULT_SHARD_TOKENS = 50_000_000  # 100 MB per full uint16 shard.
UINT16_MAX = 65_535

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = PROJECT_ROOT / "artifacts" / "tokenizers" / "tokenizer.model"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "datasets"
DEFAULT_SAMPLE_OUTPUT = Path(__file__).resolve().parents[2] / "artifacts" / "fineweb2_sample.parquet"


@dataclass(frozen=True)
class SourceConfig:
    """Hugging Face source details and its split naming."""

    name: str
    variant: str
    train_split: str
    validation_split: str
    language: str | None = None
    language_score_field: str | None = None
    requires_remote_code: bool = False


SOURCES = {
    "fineweb2": SourceConfig(
        name=FINEWEB2_DATASET_NAME,
        variant=FINEWEB2_DATASET_VARIANT,
        train_split="train",
        validation_split="test",
        language="ita",
        language_score_field="language_score",
    ),
    "clean_mc4_it": SourceConfig(
        name=DATASET_NAME,
        variant=DATASET_VARIANT,
        train_split="train",
        validation_split="validation",
        requires_remote_code=True,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample source documents as Parquet or pre-tokenize 10M, 100M, "
            "and 1B-token training datasets plus validation."
        )
    )
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES),
        default=DEFAULT_SOURCE,
        help=(
            f"source dataset (default: {DEFAULT_SOURCE}); clean_mc4_it keeps "
            "the previous source available"
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER,
        help=f"SentencePiece model (default: {DEFAULT_TOKENIZER})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"artifact directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=(
            "maximum tokens per binary shard "
            f"(default: {DEFAULT_SHARD_TOKENS:,})"
        ),
    )
    parser.add_argument(
        "--dataset-revision",
        default="main",
        help="Hugging Face dataset revision (default: main)",
    )
    parser.add_argument(
        "--min-language-score",
        type=float,
        default=DEFAULT_LANGUAGE_SCORE,
        help=(
            "minimum source language confidence for sources that provide it "
            f"(default: {DEFAULT_LANGUAGE_SCORE})"
        ),
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=DEFAULT_SHUFFLE_SEED,
        help=f"seed used for streaming shuffle (default: {DEFAULT_SHUFFLE_SEED})",
    )
    parser.add_argument(
        "--shuffle-buffer",
        type=int,
        default=DEFAULT_SHUFFLE_BUFFER,
        help=(
            "documents held by the approximate streaming shuffle "
            f"(default: {DEFAULT_SHUFFLE_BUFFER:,})"
        ),
    )
    parser.add_argument(
        "--sample-only",
        action="store_true",
        help="write an inspectable Parquet sample instead of token artifacts",
    )
    parser.add_argument(
        "--sample-documents",
        type=int,
        default=DEFAULT_SAMPLE_DOCUMENTS,
        help=(
            "accepted documents in the Parquet sample "
            f"(default: {DEFAULT_SAMPLE_DOCUMENTS:,})"
        ),
    )
    parser.add_argument(
        "--sample-output",
        type=Path,
        default=DEFAULT_SAMPLE_OUTPUT,
        help=f"Parquet sample path (default: {DEFAULT_SAMPLE_OUTPUT})",
    )
    parser.add_argument(
        "--sample-source-shards",
        type=int,
        default=DEFAULT_SAMPLE_SOURCE_SHARDS,
        help=(
            "source files represented in a Parquet sample "
            f"(default: {DEFAULT_SAMPLE_SOURCE_SHARDS})"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing artifacts inside --output-dir",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help=(
            "allow Hugging Face dataset scripts for legacy sources (requires "
            "a 40-character hexadecimal commit SHA in --dataset-revision)"
        ),
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a sibling temporary file, fsync, and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def uint16_bytes(token_ids: Sequence[int]) -> bytes:
    """Encode token IDs using the artifact's explicit little-endian format."""

    values = array("H", token_ids)
    if values.itemsize != 2:
        raise RuntimeError("this platform does not provide a 16-bit unsigned short")
    if sys.byteorder != "little":
        values.byteswap()
    return values.tobytes()


class ShardedTokenWriter:
    """Write a flat uint16 token stream into fixed-size shards."""

    def __init__(self, directory: Path, shard_tokens: int) -> None:
        self.directory = directory
        self.shard_tokens = shard_tokens
        self.total_tokens = 0
        self._file = None
        self._shard_index = 0
        self._shard_token_count = 0
        self._shard_digest = None
        self._shard_path = None
        self.shards: list[dict[str, int | str]] = []

    def _open_shard(self) -> None:
        self._shard_path = self.directory / f"tokens-{self._shard_index:05d}.bin"
        self._file = self._shard_path.open("wb", buffering=1024 * 1024)
        self._shard_token_count = 0
        self._shard_digest = hashlib.sha256()

    def _close_shard(self) -> None:
        if self._file is None:
            return

        self._file.close()
        assert self._shard_path is not None
        assert self._shard_digest is not None
        self.shards.append(
            {
                "file": self._shard_path.name,
                "tokens": self._shard_token_count,
                "bytes": self._shard_token_count * 2,
                "sha256": self._shard_digest.hexdigest(),
            }
        )
        self._file = None
        self._shard_index += 1

    def write(self, token_ids: Sequence[int]) -> None:
        position = 0
        while position < len(token_ids):
            if self._file is None:
                self._open_shard()

            capacity = self.shard_tokens - self._shard_token_count
            chunk = token_ids[position : position + capacity]
            data = uint16_bytes(chunk)
            self._file.write(data)
            self._shard_digest.update(data)

            written = len(chunk)
            position += written
            self.total_tokens += written
            self._shard_token_count += written

            if self._shard_token_count == self.shard_tokens:
                self._close_shard()

    def close(self) -> None:
        self._close_shard()


class ArtifactBuilder:
    """Own the temporary directory and metadata for one dataset artifact."""

    def __init__(
        self,
        output_root: Path,
        name: str,
        shard_tokens: int,
        overwrite: bool,
    ) -> None:
        if (
            not isinstance(name, str)
            or not name
            or name in {".", ".."}
            or Path(name).name != name
            or "/" in name
            or "\\" in name
            or "\x00" in name
        ):
            raise ValueError(f"invalid artifact name: {name!r}")
        if output_root.is_symlink():
            raise ValueError(f"refusing symlink output directory: {output_root}")
        self.output_root = output_root.resolve()
        raw_final = self.output_root / name
        raw_tmp = self.output_root / f".{name}.tmp"
        if raw_final.is_symlink():
            raise ValueError(f"refusing symlink artifact path: {raw_final}")
        if raw_tmp.is_symlink():
            raise ValueError(f"refusing symlink temporary path: {raw_tmp}")
        self.final_dir = raw_final
        self.temporary_dir = raw_tmp
        self._validate_child(self.final_dir)
        self._validate_child(self.temporary_dir)

        self.overwrite = overwrite
        if self.final_dir.exists() and not overwrite:
            raise FileExistsError(
                f"{self.final_dir} already exists; pass --overwrite to replace it"
            )
        if self.temporary_dir.exists():
            if not overwrite:
                raise FileExistsError(
                    f"{self.temporary_dir} already exists; pass --overwrite to replace it"
                )
            shutil.rmtree(self.temporary_dir)

        self.temporary_dir.mkdir(parents=True)
        self.writer = ShardedTokenWriter(self.temporary_dir, shard_tokens)

    def _validate_child(self, path: Path) -> None:
        if path.parent != self.output_root:
            raise ValueError(f"refusing to manage path outside output directory: {path}")

    def abort(self) -> None:
        try:
            self.writer.close()
        except OSError:
            pass
        shutil.rmtree(self.temporary_dir, ignore_errors=True)

    def finish(self, metadata: dict[str, object]) -> None:
        self.writer.close()
        if self.writer.total_tokens <= 0:
            raise RuntimeError(f"refusing to publish empty 0-token artifact: {self.final_dir}")
        metadata = {
            "format_version": 1,
            "storage": {
                "dtype": "uint16",
                "endianness": "little",
                "layout": "flat_token_stream",
                "shard_token_limit": self.writer.shard_tokens,
            },
            "token_count": self.writer.total_tokens,
            "shards": self.writer.shards,
            **metadata,
        }
        atomic_write_text(
            self.temporary_dir / "metadata.json",
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        )
        if self.final_dir.is_symlink():
            raise ValueError(f"refusing symlink artifact path: {self.final_dir}")
        if self.final_dir.exists():
            if not self.overwrite:
                raise FileExistsError(f"artifact appeared while building: {self.final_dir}")
            shutil.rmtree(self.final_dir)
        self.temporary_dir.rename(self.final_dir)


def validate_tokenizer(tokenizer: spm.SentencePieceProcessor) -> None:
    if tokenizer.bos_id() != 1:
        raise ValueError(f"expected BOS=1, found BOS={tokenizer.bos_id()}")
    if tokenizer.eos_id() != 2:
        raise ValueError(f"expected EOS=2, found EOS={tokenizer.eos_id()}")
    if tokenizer.pad_id() != 3:
        raise ValueError(f"expected PAD=3, found PAD={tokenizer.pad_id()}")
    if tokenizer.vocab_size() > UINT16_MAX + 1:
        raise ValueError(
            f"vocabulary of {tokenizer.vocab_size():,} tokens does not fit in uint16"
        )


def encode_document(
    tokenizer: spm.SentencePieceProcessor, text: str
) -> list[int]:
    content = tokenizer.encode(text.strip(), out_type=int)
    return [tokenizer.bos_id(), *content, tokenizer.eos_id()]


def written_source_bytes(
    tokenizer: spm.SentencePieceProcessor | None,
    text: str,
    tokens: Sequence[int],
    take: int,
) -> int:
    """Return UTF-8 byte count of the written portion of an encoded document."""
    if take <= 0:
        return 0
    raw_bytes = len(text.strip().encode("utf-8"))
    if take >= len(tokens):
        return raw_bytes
    if take <= 1:
        return 0
    if tokenizer is None:
        return round(raw_bytes * take / len(tokens))
    return len(tokenizer.decode(list(tokens[1:take])).encode("utf-8"))


def _validate_remote_code_opt_in(
    source: SourceConfig, revision: str, trust_remote_code: bool
) -> bool:
    if not source.requires_remote_code:
        return False
    if not trust_remote_code:
        raise ValueError(
            f"Source {source.name!r} requires legacy dataset script execution; "
            "pass --trust-remote-code together with a 40-character commit SHA in --dataset-revision"
        )
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
        raise ValueError(
            f"Source {source.name!r} with --trust-remote-code requires a 40-character hexadecimal "
            f"commit SHA in --dataset-revision, got {revision!r}"
        )
    return True


def dataset_stream(
    split: str,
    revision: str,
    *,
    trust_remote_code: bool = False,
) -> Iterable[dict[str, object]]:
    """Return the legacy clean_mc4_it stream.

    This function intentionally retains its original signature and behaviour,
    requiring explicit opt-in and a pinned commit SHA for legacy remote code.
    New code should use :func:`source_stream`.
    """
    allow_remote = _validate_remote_code_opt_in(
        SOURCES["clean_mc4_it"], revision, trust_remote_code
    )
    return load_dataset(
        DATASET_NAME,
        DATASET_VARIANT,
        split=split,
        streaming=True,
        revision=revision,
        **({"trust_remote_code": True} if allow_remote else {}),
    )


def source_stream(
    source: SourceConfig,
    split: str,
    revision: str,
    *,
    shuffle_seed: int | None = None,
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER,
    trust_remote_code: bool = False,
) -> Iterable[dict[str, object]]:
    """Stream a configured source, optionally with an approximate shuffle."""

    allow_remote = _validate_remote_code_opt_in(
        source, revision, trust_remote_code
    )
    dataset = load_dataset(
        source.name,
        source.variant,
        split=split,
        streaming=True,
        revision=revision,
        **({"trust_remote_code": True} if allow_remote else {}),
    )
    if shuffle_seed is not None:
        dataset = dataset.shuffle(seed=shuffle_seed, buffer_size=shuffle_buffer)
    return dataset


def iter_accepted_documents(
    documents: Iterable[Mapping[str, object]],
    source: SourceConfig,
    min_language_score: float | None,
    counters: dict[str, int] | None = None,
) -> Iterator[dict[str, object]]:
    """Yield nonempty, target-language documents passing source confidence."""

    stats = counters if counters is not None else {}
    for original in documents:
        stats["documents_seen"] = stats.get("documents_seen", 0) + 1
        text = original.get("text")
        if not isinstance(text, str) or not text.strip():
            stats["rejected_empty"] = stats.get("rejected_empty", 0) + 1
            continue

        if source.language is not None and original.get("language") != source.language:
            stats["rejected_language"] = stats.get("rejected_language", 0) + 1
            continue

        if source.language_score_field is not None and min_language_score is not None:
            score = original.get(source.language_score_field)
            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not math.isfinite(float(score))
                or float(score) < min_language_score
            ):
                stats["rejected_language_score"] = (
                    stats.get("rejected_language_score", 0) + 1
                )
                continue

        stats["documents_accepted"] = stats.get("documents_accepted", 0) + 1
        yield dict(original)


def close_iterator(iterator: object) -> None:
    """Close a streaming iterator when its implementation supports cleanup."""

    close = getattr(iterator, "close", None)
    if callable(close):
        close()


def export_parquet_sample(
    source: SourceConfig,
    revision: str,
    output_path: Path,
    document_count: int,
    min_language_score: float | None,
    shuffle_seed: int,
    shuffle_buffer: int,
    overwrite: bool,
    sample_source_shards: int = DEFAULT_SAMPLE_SOURCE_SHARDS,
    trust_remote_code: bool = False,
) -> None:
    """Write a deterministic streaming sample while preserving source fields."""

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists; pass --overwrite to replace it"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    if temporary_path.exists():
        if not overwrite:
            raise FileExistsError(
                f"{temporary_path} already exists; pass --overwrite to replace it"
            )
        temporary_path.unlink()

    counters: dict[str, int] = {}
    documents = source_stream(
        source,
        source.train_split,
        revision,
        trust_remote_code=trust_remote_code,
    )
    available_shards = getattr(documents, "num_shards", 1)
    represented_shards = min(
        available_shards, sample_source_shards, document_count
    )
    shard_indices = list(range(available_shards))
    random.Random(shuffle_seed).shuffle(shard_indices)
    shard_indices = shard_indices[:represented_shards]
    base_quota, extra = divmod(document_count, represented_shards)

    rows: list[dict[str, object]] = []
    progress = tqdm(total=document_count, desc="Sampling documents", unit="docs")
    try:
        for position, shard_index in enumerate(shard_indices):
            quota = base_quota + (position < extra)
            shard = documents.shard(available_shards, shard_index).shuffle(
                seed=shuffle_seed + shard_index,
                buffer_size=shuffle_buffer,
            )
            shard_iterator = iter(shard)
            accepted_documents = iter_accepted_documents(
                shard_iterator, source, min_language_score, counters
            )
            accepted_from_shard = 0
            try:
                for document in accepted_documents:
                    rows.append(
                        {
                            **document,
                            "source_dataset": source.name,
                            "source_variant": source.variant,
                            "source_revision": revision,
                            "sample_source_shard": shard_index,
                        }
                    )
                    accepted_from_shard += 1
                    progress.update()
                    if accepted_from_shard == quota:
                        break
            finally:
                close_iterator(accepted_documents)
                close_iterator(shard_iterator)
    finally:
        progress.close()
        del documents
        # Hugging Face streaming reads Parquet in background C++ threads. Make
        # their Python wrappers collectible before interpreter finalization.
        gc.collect()

    if len(rows) != document_count:
        raise RuntimeError(
            f"source ended after {len(rows):,} accepted documents; "
            f"expected {document_count:,}"
        )

    table = pa.Table.from_pylist(rows)
    metadata = {
        **(table.schema.metadata or {}),
        b"pavullmo_sample": json.dumps(
            {
                "format_version": 1,
                "dataset": source.name,
                "variant": source.variant,
                "split": source.train_split,
                "revision": revision,
                "sample_documents": document_count,
                "min_language_score": min_language_score,
                "shuffle_seed": shuffle_seed,
                "shuffle_buffer": shuffle_buffer,
                "sampling": "equal_quota_across_source_shards_then_buffer_shuffle",
                "available_source_shards": available_shards,
                "represented_source_shards": represented_shards,
                "source_shard_indices": shard_indices,
                "counters": counters,
            },
            sort_keys=True,
        ).encode("utf-8"),
    }
    table = table.replace_schema_metadata(metadata)
    try:
        pq.write_table(table, temporary_path, compression="zstd")
        temporary_path.replace(output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    print(
        f"Built {output_path}: {document_count:,} documents "
        f"({counters.get('rejected_language_score', 0):,} below language threshold)"
    )


def common_metadata(
    tokenizer: spm.SentencePieceProcessor,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    split: str,
    revision: str,
    source: SourceConfig | None = None,
    min_language_score: float | None = None,
) -> dict[str, object]:
    source = source or SOURCES["clean_mc4_it"]
    return {
        "dataset": {
            "name": source.name,
            "variant": source.variant,
            "split": split,
            "revision": revision,
            "language": source.language,
            "min_language_score": (
                min_language_score if source.language_score_field else None
            ),
        },
        "tokenizer": {
            "file": str(tokenizer_path.resolve()),
            "sha256": tokenizer_sha256,
            "vocab_size": tokenizer.vocab_size(),
            "special_token_ids": {
                "unk": tokenizer.unk_id(),
                "bos": tokenizer.bos_id(),
                "eos": tokenizer.eos_id(),
                "pad": tokenizer.pad_id(),
            },
        },
        "document_encoding": ["BOS", "content", "EOS"],
    }


def build_training_artifacts(
    tokenizer: spm.SentencePieceProcessor,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    output_dir: Path,
    shard_tokens: int,
    revision: str,
    overwrite: bool,
    source: SourceConfig | None = None,
    min_language_score: float | None = None,
    shuffle_seed: int | None = None,
    shuffle_buffer: int = DEFAULT_SHUFFLE_BUFFER,
    trust_remote_code: bool = False,
) -> None:
    source = source or SOURCES["clean_mc4_it"]
    builders: dict[str, ArtifactBuilder] = {}
    finished_names: set[str] = set()
    completed_at_boundary = {name: False for name in TRAIN_TARGETS}
    documents_seen_at_completion = {name: 0 for name in TRAIN_TARGETS}
    nonempty_seen_at_completion = {name: 0 for name in TRAIN_TARGETS}
    source_text_bytes = {name: 0 for name in TRAIN_TARGETS}
    source_counters_at_completion: dict[str, dict[str, int]] = {}
    nonempty_documents_seen = 0

    try:
        for name in TRAIN_TARGETS:
            builders[name] = ArtifactBuilder(output_dir, f"train_{name}", shard_tokens, overwrite)

        progress = tqdm(
            total=max(TRAIN_TARGETS.values()),
            desc=f"Tokenizing {source.variant} train",
            unit="tok",
            unit_scale=True,
        )
        source_counters: dict[str, int] = {}
        documents = source_stream(
            source,
            source.train_split,
            revision,
            shuffle_seed=shuffle_seed,
            shuffle_buffer=shuffle_buffer,
            trust_remote_code=trust_remote_code,
        )
        accepted = iter_accepted_documents(
            documents, source, min_language_score, source_counters
        )
        try:
            for document in accepted:
                text = document.get("text")
                assert isinstance(text, str) and text.strip()

                nonempty_documents_seen += 1
                tokens = encode_document(tokenizer, text)
                previous_largest_count = builders["1b"].writer.total_tokens

                for name, target in TRAIN_TARGETS.items():
                    builder = builders[name]
                    remaining = target - builder.writer.total_tokens
                    if remaining <= 0:
                        continue

                    take = min(remaining, len(tokens))
                    builder.writer.write(tokens[:take])
                    source_text_bytes[name] += written_source_bytes(tokenizer, text, tokens, take)
                    if builder.writer.total_tokens == target:
                        completed_at_boundary[name] = take == len(tokens)
                        documents_seen_at_completion[name] = source_counters["documents_seen"]
                        nonempty_seen_at_completion[name] = nonempty_documents_seen
                        source_counters_at_completion[name] = dict(source_counters)

                progress.update(builders["1b"].writer.total_tokens - previous_largest_count)
                if builders["1b"].writer.total_tokens == TRAIN_TARGETS["1b"]:
                    break
        finally:
            progress.close()
            close_iterator(accepted)
            close_iterator(documents)

        largest_count = builders["1b"].writer.total_tokens
        if largest_count != TRAIN_TARGETS["1b"]:
            raise RuntimeError(
                "training stream ended after "
                f"{largest_count:,} tokens, before the 1,000,000,000-token target"
            )

        for name, target in TRAIN_TARGETS.items():
            builder = builders[name]
            builder.finish(
                {
                    **common_metadata(
                        tokenizer,
                        tokenizer_path,
                        tokenizer_sha256,
                        "train",
                        revision,
                        source,
                        min_language_score,
                    ),
                    "target_token_count": target,
                    "source_documents_seen": documents_seen_at_completion[name],
                    "nonempty_source_documents_seen": nonempty_seen_at_completion[name],
                    "source_text_byte_count": source_text_bytes[name],
                    "ends_at_document_boundary": completed_at_boundary[name],
                    "is_prefix_of": "train_1b" if name != "1b" else None,
                    "stream_shuffle": {
                        "seed": shuffle_seed,
                        "buffer_size": shuffle_buffer if shuffle_seed is not None else None,
                    },
                    "source_filter_counters": source_counters_at_completion[name],
                }
            )
            finished_names.add(name)
            print(f"Built {builder.final_dir}: {target:,} tokens")
    except BaseException:
        for name, builder in builders.items():
            if name not in finished_names:
                builder.abort()
        raise


def build_validation_artifact(
    tokenizer: spm.SentencePieceProcessor,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    output_dir: Path,
    shard_tokens: int,
    revision: str,
    overwrite: bool,
    source: SourceConfig | None = None,
    min_language_score: float | None = None,
    trust_remote_code: bool = False,
) -> None:
    source = source or SOURCES["clean_mc4_it"]
    builder = ArtifactBuilder(output_dir, "validation", shard_tokens, overwrite)
    finished = False
    documents_written = 0
    source_text_bytes = 0
    source_counters: dict[str, int] = {}

    try:
        stream = source_stream(
            source,
            source.validation_split,
            revision,
            trust_remote_code=trust_remote_code,
        )
        accepted = iter_accepted_documents(
            stream,
            source,
            min_language_score,
            source_counters,
        )
        progress = tqdm(accepted, desc="Tokenizing validation", unit="docs")
        try:
            for document in progress:
                text = document.get("text")
                assert isinstance(text, str) and text.strip()
                builder.writer.write(encode_document(tokenizer, text))
                source_text_bytes += len(text.strip().encode("utf-8"))
                documents_written += 1
        finally:
            progress.close()
            close_iterator(accepted)
            close_iterator(stream)

        builder.finish(
            {
                **common_metadata(
                    tokenizer,
                    tokenizer_path,
                    tokenizer_sha256,
                    source.validation_split,
                    revision,
                    source,
                    min_language_score,
                ),
                "source_documents_seen": source_counters.get("documents_seen", 0),
                "documents_written": documents_written,
                "source_text_byte_count": source_text_bytes,
                "ends_at_document_boundary": True,
                "source_filter_counters": source_counters,
            }
        )
        finished = True
        print(
            f"Built {builder.final_dir}: {builder.writer.total_tokens:,} tokens "
            f"from {documents_written:,} documents"
        )
    except BaseException:
        if not finished:
            builder.abort()
        raise


def main() -> None:
    # The production multi-source pipeline is now the default interface. Keep
    # the former sampling and single-source modes available for exploration and
    # backwards compatibility when their explicit flags are supplied.
    cli_args = sys.argv[1:]
    has_subcommand = bool(cli_args) and not cli_args[0].startswith("-")
    legacy_mode = (not has_subcommand) and any(
        arg == "--sample-only" or arg == "--source" or arg.startswith("--source=")
        for arg in cli_args
    )
    if not legacy_mode:
        if __package__:
            from .clean_dataset import main as production_main
        else:
            try:
                from clean_dataset import main as production_main
            except ModuleNotFoundError:
                from src.dataset.clean_dataset import main as production_main

        production_main()
        return

    args = parse_args()
    if args.shard_tokens <= 0:
        raise ValueError("--shard-tokens must be greater than zero")
    if args.sample_documents <= 0:
        raise ValueError("--sample-documents must be greater than zero")
    if args.shuffle_buffer <= 0:
        raise ValueError("--shuffle-buffer must be greater than zero")
    if args.sample_source_shards <= 0:
        raise ValueError("--sample-source-shards must be greater than zero")
    if not 0.0 <= args.min_language_score <= 1.0:
        raise ValueError("--min-language-score must be between zero and one")

    source = SOURCES[args.source]
    source_min_language_score = (
        args.min_language_score if source.language_score_field is not None else None
    )
    if args.sample_only:
        export_parquet_sample(
            source=source,
            revision=args.dataset_revision,
            output_path=args.sample_output,
            document_count=args.sample_documents,
            min_language_score=source_min_language_score,
            shuffle_seed=args.shuffle_seed,
            shuffle_buffer=args.shuffle_buffer,
            overwrite=args.overwrite,
            sample_source_shards=args.sample_source_shards,
            trust_remote_code=args.trust_remote_code,
        )
        return

    if not args.tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer model not found: {args.tokenizer}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    validate_tokenizer(tokenizer)
    tokenizer_sha256 = sha256_file(args.tokenizer)

    build_training_artifacts(
        tokenizer=tokenizer,
        tokenizer_path=args.tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        output_dir=args.output_dir,
        shard_tokens=args.shard_tokens,
        revision=args.dataset_revision,
        overwrite=args.overwrite,
        source=source,
        min_language_score=source_min_language_score,
        shuffle_seed=args.shuffle_seed,
        shuffle_buffer=args.shuffle_buffer,
        trust_remote_code=args.trust_remote_code,
    )
    build_validation_artifact(
        tokenizer=tokenizer,
        tokenizer_path=args.tokenizer,
        tokenizer_sha256=tokenizer_sha256,
        output_dir=args.output_dir,
        shard_tokens=args.shard_tokens,
        revision=args.dataset_revision,
        overwrite=args.overwrite,
        source=source,
        min_language_score=source_min_language_score,
        trust_remote_code=args.trust_remote_code,
    )


if __name__ == "__main__":
    main()
    # datasets 3.x can leave an Arrow callback racing with CPython 3.12
    # finalization after a remote Parquet stream is stopped early. All output
    # files are closed and atomically renamed before reaching this point, so a
    # direct successful process exit avoids that upstream shutdown-only abort.
    # Exceptions from main() still propagate normally and return a failure.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
