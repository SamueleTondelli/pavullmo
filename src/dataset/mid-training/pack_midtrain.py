"""Mix, tokenize, and Best-Fit pack Parquet sources into flat_token_stream uint16 shards.

Produces artifacts directly compatible with TokenBlockDataset / PretrainingTrainer
while maximizing BOS-aligned complete documents (zero mid-doc truncation for docs
<= seq_len) and preserving exact document boundaries for intra-document masking.
"""

from __future__ import annotations

import argparse
import bisect
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import pyarrow.parquet as pq
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "src" / "dataset"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))

from build_dataset import (  # noqa: E402
    ArtifactBuilder,
    DEFAULT_SHARD_TOKENS,
    encode_document,
    sha256_file,
    validate_tokenizer,
)
from tokenize_parquet import (  # noqa: E402
    DEFAULT_TEXT_COLUMN,
    is_validation_document,
    iter_parquet_file_texts,
)

DEFAULT_SEQ_LEN = 4096
DEFAULT_BUFFER_DOCS = 50_000
DEFAULT_MIN_REMAINDER_TOKENS = 256
DEFAULT_DOC_BATCH_SIZE = 512

_WORKER_TOKENIZER: spm.SentencePieceProcessor | None = None


@dataclass(frozen=True)
class SourceInput:
    name: str
    path: Path
    max_tokens: int | None  # None = consume entire source
    min_chars: int = 0
    max_chars: int = 0  # 0 = no upper limit


def parse_named_int(raw: str, flag: str) -> tuple[str, int]:
    """Parse NAME=INT for per-source integer options."""
    if "=" not in raw:
        raise ValueError(f"Invalid {flag} {raw!r}; expected NAME=INT")
    name, val_str = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty source name in {flag} {raw!r}")
    val = int(val_str.strip())
    if val <= 0:
        raise ValueError(f"Value for {flag} {raw!r} must be positive")
    return name, val


def parse_source_spec(raw: str) -> SourceInput:
    """Parse NAME=PATH or NAME=PATH:MAX_TOKENS."""
    if "=" not in raw:
        raise ValueError(f"Invalid --source {raw!r}; expected NAME=PATH or NAME=PATH:MAX_TOKENS")
    name, rest = raw.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty source name in --source {raw!r}")

    max_tokens: int | None = None
    path_str = rest
    if ":" in rest:
        candidate_path, candidate_cap = rest.rsplit(":", 1)
        if candidate_cap.isdigit():
            path_str = candidate_path
            parsed_cap = int(candidate_cap)
            if parsed_cap <= 0:
                raise ValueError(f"Source token budget must be positive in {raw!r}")
            max_tokens = parsed_cap

    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Source path not found for {name!r}: {path}")
    return SourceInput(name=name, path=path, max_tokens=max_tokens)


def discover_parquet_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(p for p in path.glob("*.parquet") if p.is_file())
    if not files:
        data_sub = path / "data"
        if data_sub.is_dir():
            files = sorted(p for p in data_sub.glob("*.parquet") if p.is_file())
    if not files:
        shards_sub = path / "shards"
        if shards_sub.is_dir():
            files = sorted(p for p in shards_sub.glob("*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"No .parquet files found under {path}")
    return files


class BestFitPacker:
    """Best-Fit Decreasing packer emitting fixed seq_len blocks aligned to BOS boundaries.

    Complete documents ([BOS, ..., EOS]) with length <= seq_len are packed whole into
    seq_len bins via Best-Fit Decreasing. Documents > seq_len emit full seq_len chunks,
    and any trailing continuation remainder (>= min_remainder_tokens, ending with EOS)
    is placed at position 0 of a fresh bin so subsequent BOS-prefixed docs still form
    clean intra-document boundaries.
    """

    def __init__(
        self,
        *,
        seq_len: int,
        bos_id: int,
        eos_id: int,
        pad_id: int,
        min_remainder_tokens: int = DEFAULT_MIN_REMAINDER_TOKENS,
    ) -> None:
        if seq_len <= 1:
            raise ValueError("seq_len must be > 1")
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.min_remainder_tokens = min_remainder_tokens

        self._complete_docs: list[list[int]] = []
        self._remainders: list[list[int]] = []
        self._full_blocks: list[list[int]] = []

        self.blocks_emitted = 0
        self.bos_aligned_blocks = 0
        self.real_tokens_written = 0
        self.pad_tokens_written = 0
        self.eos_tokens_written = 0
        self.docs_buffered = 0
        self.remainders_dropped = 0

    def add_document(self, tokens: list[int]) -> None:
        """Accept one encoded document [BOS, *content, EOS]."""
        length = len(tokens)
        if length < 2:
            return
        self.docs_buffered += 1
        if length == self.seq_len:
            self._full_blocks.append(tokens)
            return
        if length < self.seq_len:
            self._complete_docs.append(tokens)
            return

        # Long document (> seq_len): emit full seq_len chunks, then pack remainder at pos 0.
        pos = 0
        while pos + self.seq_len <= length:
            self._full_blocks.append(tokens[pos : pos + self.seq_len])
            pos += self.seq_len
        rem = tokens[pos:]
        if len(rem) >= self.min_remainder_tokens:
            self._remainders.append(rem)
        elif rem:
            self.remainders_dropped += 1

    def flush_blocks(self, rng: random.Random) -> list[list[int]]:
        """Pack all buffered items into padded seq_len blocks, shuffle, and reset buffer."""
        cap = self.seq_len
        bins: list[list[int]] = []
        by_free: dict[int, list[int]] = {}
        free_keys: list[int] = []

        def _register_bin(bin_idx: int, free: int) -> None:
            if free <= 0:
                return
            bucket = by_free.get(free)
            if bucket is None:
                by_free[free] = [bin_idx]
                bisect.insort(free_keys, free)
            else:
                bucket.append(bin_idx)

        def _pop_best_bin(needed: int) -> tuple[int, int] | None:
            pos = bisect.bisect_left(free_keys, needed)
            if pos >= len(free_keys):
                return None
            free = free_keys[pos]
            bucket = by_free[free]
            bin_idx = bucket.pop()
            if not bucket:
                del by_free[free]
                free_keys.pop(pos)
            return bin_idx, free

        # Continuation remainders always occupy slot 0 of a fresh bin so they never
        # follow another document without a BOS delimiter.
        for rem in self._remainders:
            bin_idx = len(bins)
            bins.append(list(rem))
            _register_bin(bin_idx, cap - len(rem))

        # Best-Fit Decreasing for complete [BOS, ..., EOS] documents.
        self._complete_docs.sort(key=len, reverse=True)
        for doc in self._complete_docs:
            doc_len = len(doc)
            found = _pop_best_bin(doc_len)
            if found is not None:
                bin_idx, free = found
                bins[bin_idx].extend(doc)
                _register_bin(bin_idx, free - doc_len)
            else:
                bin_idx = len(bins)
                bins.append(list(doc))
                _register_bin(bin_idx, cap - doc_len)

        blocks: list[list[int]] = []
        for blk in self._full_blocks:
            blocks.append(blk)
            self.real_tokens_written += cap
            self.eos_tokens_written += blk.count(self.eos_id)
            if blk[0] == self.bos_id:
                self.bos_aligned_blocks += 1

        for b in bins:
            real_len = len(b)
            pad_len = cap - real_len
            if pad_len > 0:
                b.extend([self.pad_id] * pad_len)
            blocks.append(b)
            self.real_tokens_written += real_len
            self.pad_tokens_written += pad_len
            self.eos_tokens_written += b.count(self.eos_id)
            if b[0] == self.bos_id:
                self.bos_aligned_blocks += 1

        self.blocks_emitted += len(blocks)
        self._complete_docs.clear()
        self._remainders.clear()
        self._full_blocks.clear()
        self.docs_buffered = 0

        rng.shuffle(blocks)
        return blocks

    @property
    def packing_efficiency_pct(self) -> float:
        total = self.real_tokens_written + self.pad_tokens_written
        return round(100.0 * self.real_tokens_written / total, 3) if total else 0.0


def _init_worker(tokenizer_path: str) -> None:
    global _WORKER_TOKENIZER
    tok = spm.SentencePieceProcessor(model_file=tokenizer_path)
    validate_tokenizer(tok)
    _WORKER_TOKENIZER = tok


def _encode_batch_worker(items: list[tuple[str, str]]) -> list[tuple[str, list[int], int]]:
    if _WORKER_TOKENIZER is None:
        raise RuntimeError("worker tokenizer is not initialized")
    tok = _WORKER_TOKENIZER
    return [(split, encode_document(tok, text), len(text.encode("utf-8"))) for split, text in items]


def _encode_batch_local(
    tok: spm.SentencePieceProcessor, items: list[tuple[str, str]]
) -> list[tuple[str, list[int], int]]:
    return [(split, encode_document(tok, text), len(text.encode("utf-8"))) for split, text in items]


def _cleanup_builder(builder: ArtifactBuilder | None) -> None:
    if builder is None:
        return
    try:
        builder.writer.close()
    except OSError:
        pass
    shutil.rmtree(builder.temporary_dir, ignore_errors=True)


def _iter_source_texts(
    source: SourceInput,
    *,
    text_column: str,
    seed: int,
    stats: dict[str, Any] | None = None,
) -> Iterator[str]:
    files = discover_parquet_files(source.path)
    rng = random.Random(f"{seed}:{source.name}")
    rng.shuffle(files)
    for file_path in files:
        for text in iter_parquet_file_texts(file_path, text_column=text_column):
            n_chars = len(text)
            if source.min_chars and n_chars < source.min_chars:
                if stats is not None:
                    stats["skipped_char_bounds"] += 1
                continue
            if source.max_chars and n_chars > source.max_chars:
                if stats is not None:
                    stats["skipped_char_bounds"] += 1
                continue
            yield text


def pack_midtrain_dataset(
    *,
    sources: Sequence[SourceInput],
    tokenizer_path: Path,
    output_dir: Path,
    seq_len: int = DEFAULT_SEQ_LEN,
    text_column: str = DEFAULT_TEXT_COLUMN,
    train_name: str = "train",
    val_name: str = "validation",
    val_holdout_permille: int = 10,
    val_tokens: int = 0,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    buffer_docs: int = DEFAULT_BUFFER_DOCS,
    min_remainder_tokens: int = DEFAULT_MIN_REMAINDER_TOKENS,
    workers: int = 8,
    doc_batch_size: int = DEFAULT_DOC_BATCH_SIZE,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not sources:
        raise ValueError("At least one --source is required")
    if not 0 <= val_holdout_permille < 1_000:
        raise ValueError("--val-holdout-permille must be in [0, 1000)")
    if val_tokens > 0 and val_holdout_permille == 0:
        raise ValueError("--val-holdout-permille must be > 0 when --val-tokens > 0")

    resolved_tokenizer = tokenizer_path.expanduser().resolve()
    if not resolved_tokenizer.is_file():
        raise FileNotFoundError(f"tokenizer model not found: {resolved_tokenizer}")
    tokenizer = spm.SentencePieceProcessor(model_file=str(resolved_tokenizer))
    validate_tokenizer(tokenizer)
    tokenizer_sha256 = sha256_file(resolved_tokenizer)

    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    pad_id = tokenizer.pad_id()

    resolved_output_dir = output_dir.expanduser().resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    train_builder: ArtifactBuilder | None = None
    val_builder: ArtifactBuilder | None = None
    t0 = time.perf_counter()

    try:
        train_builder = ArtifactBuilder(resolved_output_dir, train_name, shard_tokens, overwrite)
        want_val = val_holdout_permille > 0
        if want_val:
            val_builder = ArtifactBuilder(resolved_output_dir, val_name, shard_tokens, overwrite)

        train_packer = BestFitPacker(
            seq_len=seq_len,
            bos_id=bos_id,
            eos_id=eos_id,
            pad_id=pad_id,
            min_remainder_tokens=min_remainder_tokens,
        )
        val_packer = (
            BestFitPacker(
                seq_len=seq_len,
                bos_id=bos_id,
                eos_id=eos_id,
                pad_id=pad_id,
                min_remainder_tokens=min_remainder_tokens,
            )
            if want_val
            else None
        )
        rng = random.Random(seed)
        val_block_cap = (val_tokens // seq_len) if val_tokens > 0 else None
        val_blocks_written = 0

        source_stats: dict[str, dict[str, Any]] = {
            src.name: {
                "path": str(src.path),
                "max_tokens": src.max_tokens,
                "min_chars": src.min_chars,
                "max_chars": src.max_chars,
                "skipped_char_bounds": 0,
                "train_docs": 0,
                "train_tokens": 0,
                "train_bytes": 0,
                "val_docs": 0,
                "val_tokens": 0,
            }
            for src in sources
        }

        def flush_train() -> None:
            for blk in train_packer.flush_blocks(rng):
                train_builder.writer.write(blk)

        def flush_val() -> None:
            nonlocal val_blocks_written
            if val_packer is None or val_builder is None:
                return
            for blk in val_packer.flush_blocks(rng):
                if val_block_cap is not None and val_blocks_written >= val_block_cap:
                    break
                val_builder.writer.write(blk)
                val_blocks_written += 1

        max_in_flight = max(2, workers * 2)
        executor: ProcessPoolExecutor | None = (
            ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(resolved_tokenizer),),
            )
            if workers > 1
            else None
        )

        # Round-robin across active sources in small doc batches so rolling packing
        # buffers always contain a healthy mix of short + long docs from every source.
        source_iters = {
            src.name: _iter_source_texts(
                src, text_column=text_column, seed=seed, stats=source_stats[src.name]
            )
            for src in sources
        }
        active_sources = [src for src in sources]

        try:
            pending: deque[tuple[SourceInput, Future[list[tuple[str, list[int], int]]]]] = deque()

            def consume_encoded(
                src: SourceInput, encoded_items: list[tuple[str, list[int], int]]
            ) -> bool:
                stats = source_stats[src.name]
                hit_cap = False
                for split, tokens, text_bytes in encoded_items:
                    if split == "train":
                        if src.max_tokens is not None and stats["train_tokens"] >= src.max_tokens:
                            hit_cap = True
                            continue
                        train_packer.add_document(tokens)
                        stats["train_docs"] += 1
                        stats["train_tokens"] += len(tokens)
                        stats["train_bytes"] += text_bytes
                        if train_packer.docs_buffered >= buffer_docs:
                            flush_train()
                        if src.max_tokens is not None and stats["train_tokens"] >= src.max_tokens:
                            hit_cap = True
                    elif val_packer is not None:
                        if val_block_cap is not None and val_blocks_written >= val_block_cap:
                            continue
                        val_packer.add_document(tokens)
                        stats["val_docs"] += 1
                        stats["val_tokens"] += len(tokens)
                        if val_packer.docs_buffered >= max(4096, buffer_docs // 4):
                            flush_val()
                return hit_cap

            while active_sources:
                still_active: list[SourceInput] = []
                for src in active_sources:
                    stats = source_stats[src.name]
                    if src.max_tokens is not None and stats["train_tokens"] >= src.max_tokens:
                        continue
                    it = source_iters[src.name]
                    batch: list[tuple[str, str]] = []
                    exhausted = False
                    for _ in range(doc_batch_size):
                        try:
                            text = next(it)
                        except StopIteration:
                            exhausted = True
                            break
                        split = (
                            "validation"
                            if (want_val and is_validation_document(text, val_holdout_permille))
                            else "train"
                        )
                        batch.append((split, text))

                    if batch:
                        if executor is None:
                            hit_cap = consume_encoded(src, _encode_batch_local(tokenizer, batch))
                            if hit_cap:
                                exhausted = True
                        else:
                            pending.append((src, executor.submit(_encode_batch_worker, batch)))
                            while len(pending) >= max_in_flight:
                                p_src, fut = pending.popleft()
                                consume_encoded(p_src, fut.result())

                    if not exhausted and (
                        src.max_tokens is None or stats["train_tokens"] < src.max_tokens
                    ):
                        still_active.append(src)
                active_sources = still_active

            while pending:
                p_src, fut = pending.popleft()
                consume_encoded(p_src, fut.result())
        finally:
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)

        flush_train()
        flush_val()

        if train_packer.blocks_emitted == 0:
            raise RuntimeError("No training blocks produced")

        # Append one trailing PAD token so TokenBlockDataset's
        # block_count = (total_tokens - 1) // seq_len equals blocks_emitted exactly.
        train_builder.writer.write([pad_id])
        if val_builder is not None and val_packer is not None and val_packer.blocks_emitted > 0:
            val_builder.writer.write([pad_id])

        shared_metadata: dict[str, Any] = {
            "tokenizer": {
                "file": str(resolved_tokenizer),
                "sha256": tokenizer_sha256,
                "vocab_size": tokenizer.vocab_size(),
                "special_token_ids": {
                    "unk": tokenizer.unk_id(),
                    "bos": bos_id,
                    "eos": eos_id,
                    "pad": pad_id,
                    "system": tokenizer.piece_to_id("<system>"),
                    "user": tokenizer.piece_to_id("<user>"),
                    "assistant": tokenizer.piece_to_id("<assistant>"),
                },
            },
            "document_encoding": ["BOS", "content", "EOS"],
            "packing": {
                "algorithm": "best_fit_decreasing",
                "seq_len": seq_len,
                "min_remainder_tokens": min_remainder_tokens,
                "pad_token_id": pad_id,
                "trailing_sentinel_pad": True,
            },
            "sources": source_stats,
        }

        train_meta = {
            **shared_metadata,
            "split": "train",
            "blocks_written": train_packer.blocks_emitted,
            "bos_aligned_blocks": train_packer.bos_aligned_blocks,
            "bos_aligned_block_pct": round(
                100.0 * train_packer.bos_aligned_blocks / train_packer.blocks_emitted, 2
            ),
            "real_tokens": train_packer.real_tokens_written,
            "pad_tokens": train_packer.pad_tokens_written,
            "packing_efficiency_pct": train_packer.packing_efficiency_pct,
            "eos_tokens": train_packer.eos_tokens_written,
            "remainders_dropped": train_packer.remainders_dropped,
        }
        train_builder.finish(train_meta)

        summary: dict[str, Any] = {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "seq_len": seq_len,
            "tokenizer_sha256": tokenizer_sha256,
            "train": {
                "dir": str(train_builder.final_dir),
                "total_tokens": train_builder.writer.total_tokens,
                "blocks": train_packer.blocks_emitted,
                "real_tokens": train_packer.real_tokens_written,
                "pad_tokens": train_packer.pad_tokens_written,
                "packing_efficiency_pct": train_packer.packing_efficiency_pct,
                "bos_aligned_block_pct": train_meta["bos_aligned_block_pct"],
                "eos_tokens": train_packer.eos_tokens_written,
            },
            "sources": source_stats,
        }

        if val_builder is not None and val_packer is not None:
            if val_packer.blocks_emitted > 0:
                val_meta = {
                    **shared_metadata,
                    "split": "validation",
                    "blocks_written": val_blocks_written,
                    "bos_aligned_blocks": val_packer.bos_aligned_blocks,
                    "real_tokens": val_packer.real_tokens_written,
                    "pad_tokens": val_packer.pad_tokens_written,
                    "packing_efficiency_pct": val_packer.packing_efficiency_pct,
                    "eos_tokens": val_packer.eos_tokens_written,
                }
                val_builder.finish(val_meta)
                summary["validation"] = {
                    "dir": str(val_builder.final_dir),
                    "total_tokens": val_builder.writer.total_tokens,
                    "blocks": val_blocks_written,
                    "packing_efficiency_pct": val_packer.packing_efficiency_pct,
                    "eos_tokens": val_packer.eos_tokens_written,
                }
            else:
                _cleanup_builder(val_builder)
                val_builder = None

        return summary
    except BaseException:
        _cleanup_builder(train_builder)
        _cleanup_builder(val_builder)
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Input source as NAME=PATH or NAME=PATH:MAX_TOKENS (repeatable)",
    )
    parser.add_argument(
        "--source-min-chars",
        action="append",
        default=[],
        help="Minimum document character length for a source as NAME=CHARS (repeatable)",
    )
    parser.add_argument(
        "--source-max-chars",
        action="append",
        default=[],
        help="Maximum document character length for a source as NAME=CHARS (repeatable)",
    )
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to SentencePiece .model")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for artifacts")
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN)
    parser.add_argument("--train-name", default="train")
    parser.add_argument("--val-name", default="validation")
    parser.add_argument("--val-holdout-permille", type=int, default=10)
    parser.add_argument("--val-tokens", type=int, default=0)
    parser.add_argument("--shard-tokens", type=int, default=DEFAULT_SHARD_TOKENS)
    parser.add_argument("--buffer-docs", type=int, default=DEFAULT_BUFFER_DOCS)
    parser.add_argument("--min-remainder-tokens", type=int, default=DEFAULT_MIN_REMAINDER_TOKENS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    raw_sources = [parse_source_spec(s) for s in args.source]
    known_names = {s.name for s in raw_sources}

    min_chars_by_name: dict[str, int] = {}
    for entry in args.source_min_chars:
        name, val = parse_named_int(entry, "--source-min-chars")
        if name not in known_names:
            raise ValueError(f"--source-min-chars references unknown source {name!r}")
        min_chars_by_name[name] = val

    max_chars_by_name: dict[str, int] = {}
    for entry in args.source_max_chars:
        name, val = parse_named_int(entry, "--source-max-chars")
        if name not in known_names:
            raise ValueError(f"--source-max-chars references unknown source {name!r}")
        max_chars_by_name[name] = val

    sources: list[SourceInput] = []
    for s in raw_sources:
        lo = min_chars_by_name.get(s.name, 0)
        hi = max_chars_by_name.get(s.name, 0)
        if lo and hi and lo > hi:
            raise ValueError(f"Source {s.name!r} has min_chars ({lo}) > max_chars ({hi})")
        sources.append(
            SourceInput(
                name=s.name,
                path=s.path,
                max_tokens=s.max_tokens,
                min_chars=lo,
                max_chars=hi,
            )
        )

    summary = pack_midtrain_dataset(
        sources=sources,
        tokenizer_path=args.tokenizer,
        output_dir=args.output_dir,
        seq_len=args.seq_len,
        text_column=args.text_column,
        train_name=args.train_name,
        val_name=args.val_name,
        val_holdout_permille=args.val_holdout_permille,
        val_tokens=args.val_tokens,
        shard_tokens=args.shard_tokens,
        buffer_docs=args.buffer_docs,
        min_remainder_tokens=args.min_remainder_tokens,
        workers=args.workers,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
