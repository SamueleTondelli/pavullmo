"""Profile pre-training, mid-training, and SFT datasets across stages and formats."""

from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
from typing import Any

from loguru import logger
import numpy as np
import pyarrow.parquet as pq
import sentencepiece as spm

from config import DatasetEntryConfig, DatasetStatsConfig, configure_logging
from evaluation.models.metadata import format_tokens

_CHUNK_TOKENS = 4_194_304
_LENGTH_BUCKETS = (
    ("<=128", 0, 128),
    ("129-256", 129, 256),
    ("257-512", 257, 512),
    ("513-1024", 513, 1024),
    ("1025-2048", 1025, 2048),
    ("2049-4096", 2049, 4096),
    (">4096", 4097, None),
)
_SOURCE_CANDIDATES = ("source", "dataset", "origin", "corpus")
_DOMAIN_CANDIDATES = ("domain", "category", "topic", "subset", "subject")


def _resolve_entry_path(dataset_dir: Path, path_value: str) -> Path:
    raw = Path(path_value).expanduser()
    if raw.is_absolute():
        return raw.resolve()
    under_root = (dataset_dir / raw).resolve()
    if under_root.exists():
        return under_root
    return raw.resolve()


def detect_dataset_format(path: Path) -> str:
    """Detect token_stream, sft_stream, parquet, or jsonl from an artifact path."""
    if path.is_dir() and (path / "metadata.json").is_file():
        meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        layout = (meta.get("storage") or {}).get("layout", "")
        if layout == "indexed_sft_stream" or meta.get("dataset_kind") == "sft":
            return "sft_stream"
        if layout == "flat_token_stream" or "shards" in meta:
            return "token_stream"

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            return "parquet"
        if suffix in {".jsonl", ".ndjson"}:
            return "jsonl"

    if path.is_dir():
        if any(path.glob("*.parquet")):
            return "parquet"
        if any(path.glob("*.jsonl")) or any(path.glob("*.ndjson")):
            return "jsonl"

    raise ValueError(f"could not detect dataset format for {path}")


def summarize_distribution(
    values: list[int] | np.ndarray,
    *,
    context_lengths: list[int] | None = None,
) -> dict[str, Any]:
    """Compute count, percentiles, mean/std, histogram buckets, and truncation rates."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.size == 0:
        return {
            "count": 0,
            "total": 0,
            "min": 0,
            "p10": 0.0,
            "p25": 0.0,
            "p50": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
            "mean": 0.0,
            "std": 0.0,
            "buckets": {label: 0 for label, _, _ in _LENGTH_BUCKETS},
            "truncation_rates": {str(ctx): 0.0 for ctx in (context_lengths or [])},
        }

    pcts = np.percentile(arr, [10, 25, 50, 75, 90, 95, 99])
    buckets: dict[str, int] = {}
    for label, low, high in _LENGTH_BUCKETS:
        if high is None:
            buckets[label] = int(np.sum(arr >= low))
        else:
            buckets[label] = int(np.sum((arr >= low) & (arr <= high)))

    truncation = {
        str(ctx): float(np.mean(arr > ctx)) for ctx in (context_lengths or [])
    }

    return {
        "count": int(arr.size),
        "total": int(np.sum(arr)),
        "min": int(np.min(arr)),
        "p10": float(pcts[0]),
        "p25": float(pcts[1]),
        "p50": float(pcts[2]),
        "p75": float(pcts[3]),
        "p90": float(pcts[4]),
        "p95": float(pcts[5]),
        "p99": float(pcts[6]),
        "max": int(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "buckets": buckets,
        "truncation_rates": truncation,
    }


def _counter_shares(counter: Counter[str], total: int) -> dict[str, dict[str, Any]]:
    denom = max(total, 1)
    return {
        key: {"count": count, "share": count / denom}
        for key, count in counter.most_common()
    }


def _extract_provenance_from_metadata(
    meta: dict[str, Any], entry: DatasetEntryConfig
) -> tuple[dict[str, Any], dict[str, Any]]:
    sources: dict[str, Any] = {}
    domains: dict[str, Any] = {}

    if isinstance(meta.get("sources"), dict):
        for name, info in meta["sources"].items():
            sources[str(name)] = info
    elif isinstance(meta.get("mixture"), dict):
        for name, info in meta["mixture"].items():
            sources[str(name)] = info
    elif isinstance(meta.get("dataset"), dict):
        ds_name = meta["dataset"].get("name")
        if ds_name:
            sources[str(ds_name)] = {"tokens": meta.get("token_count", 0)}
    elif isinstance(meta.get("source"), dict):
        src_label = meta["source"].get("file") or meta["source"].get("name")
        if src_label:
            sources[str(src_label)] = {"tokens": meta.get("token_count", 0)}

    if entry.source and entry.source not in sources:
        sources[entry.source] = {"tokens": meta.get("token_count", 0)}
    if entry.domain:
        domains[entry.domain] = {"tokens": meta.get("token_count", 0)}

    return sources, domains


def _profile_token_stream(path: Path, entry: DatasetEntryConfig) -> dict[str, Any]:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    special = (meta.get("tokenizer") or {}).get("special_token_ids") or {}
    eos_id = int(special.get("eos", 2))
    shards = meta.get("shards") or []

    doc_lengths: list[int] = []
    total_tokens = 0
    global_offset = 0
    last_eos_pos = -1

    for shard_info in shards:
        shard_path = path / shard_info["file"]
        if not shard_path.is_file():
            raise FileNotFoundError(f"missing token shard: {shard_path}")
        mm = np.memmap(shard_path, dtype="<u2", mode="r")
        n_toks = int(mm.size)
        total_tokens += n_toks
        for start in range(0, n_toks, _CHUNK_TOKENS):
            chunk = mm[start : start + _CHUNK_TOKENS]
            eos_positions = np.nonzero(chunk == eos_id)[0]
            for pos in eos_positions:
                abs_pos = global_offset + start + int(pos)
                doc_lengths.append(abs_pos - last_eos_pos)
                last_eos_pos = abs_pos
                if entry.max_documents > 0 and len(doc_lengths) >= entry.max_documents:
                    break
            if entry.max_documents > 0 and len(doc_lengths) >= entry.max_documents:
                break
        global_offset += n_toks
        del mm
        if entry.max_documents > 0 and len(doc_lengths) >= entry.max_documents:
            break

    trailing_tokens = max(0, total_tokens - (last_eos_pos + 1))
    sources, domains = _extract_provenance_from_metadata(meta, entry)
    length_stats = summarize_distribution(
        doc_lengths, context_lengths=entry.context_lengths
    )

    return {
        "name": entry.name,
        "stage": entry.stage,
        "format": "token_stream",
        "path": str(path),
        "total_tokens": int(meta.get("token_count", total_tokens)),
        "scanned_tokens": total_tokens,
        "document_count": (
            len(doc_lengths)
            if doc_lengths
            else int(meta.get("documents_written", 0))
        ),
        "document_boundaries_found": bool(doc_lengths),
        "trailing_partial_tokens": trailing_tokens,
        "length_unit": "tokens",
        "length_distribution": length_stats,
        "sources": sources,
        "domains": domains,
        "tokenizer": meta.get("tokenizer") or {},
        "sft": {},
    }


def _profile_sft_stream(path: Path, entry: DatasetEntryConfig) -> dict[str, Any]:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    offsets_file = path / (meta.get("offsets") or {}).get("file", "offsets.bin")
    offsets = np.fromfile(offsets_file, dtype="<u8")
    if offsets.size < 2:
        raise ValueError(f"SFT offsets file has fewer than 2 entries: {offsets_file}")

    lengths = np.diff(offsets).astype(np.int64)
    if entry.max_documents > 0:
        lengths = lengths[: entry.max_documents]

    mask_shards = meta.get("mask_shards") or []
    assistant_counts: list[int] = []
    prompt_counts: list[int] = []
    assistant_ratios: list[float] = []

    if mask_shards:
        mask_arrays = [
            np.memmap(path / shard["file"], dtype=np.uint8, mode="r")
            for shard in mask_shards
        ]
        # Build cumulative shard token bounds to slice each example without concatenating.
        shard_bounds: list[tuple[int, int, np.memmap]] = []
        cursor = 0
        for arr in mask_arrays:
            shard_bounds.append((cursor, cursor + int(arr.size), arr))
            cursor += int(arr.size)

        for idx, length in enumerate(lengths):
            ex_start = int(offsets[idx])
            ex_end = int(offsets[idx + 1])
            asst_sum = 0
            # Follow tokenize_sft.py convention: target positions start at index 1.
            mask_start = ex_start + 1
            for s_start, s_end, arr in shard_bounds:
                if s_end <= mask_start or s_start >= ex_end:
                    continue
                lo = max(mask_start, s_start) - s_start
                hi = min(ex_end, s_end) - s_start
                asst_sum += int(np.sum(arr[lo:hi]))
            assistant_counts.append(asst_sum)
            prompt_counts.append(max(0, int(length) - asst_sum))
            denom = max(int(length) - 1, 1)
            assistant_ratios.append(asst_sum / denom)

        for arr in mask_arrays:
            del arr

    sources, domains = _extract_provenance_from_metadata(meta, entry)
    turn_counts: list[int] = []
    system_prompt_count = 0
    src_counter: Counter[str] = Counter()
    dom_counter: Counter[str] = Counter()

    source_file = (meta.get("source") or {}).get("file")
    if isinstance(source_file, str) and source_file and Path(source_file).is_file():
        with Path(source_file).open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if entry.max_documents > 0 and idx >= entry.max_documents:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                msgs = row.get("messages")
                if isinstance(msgs, list):
                    turn_counts.append(len(msgs))
                    if any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                        system_prompt_count += 1
                src_val = _pick_field(row, entry.source_column, _SOURCE_CANDIDATES)
                dom_val = _pick_field(row, entry.domain_column, _DOMAIN_CANDIDATES)
                if src_val:
                    src_counter[src_val] += 1
                if dom_val:
                    dom_counter[dom_val] += 1

    if src_counter:
        sources = _counter_shares(src_counter, int(lengths.size))
    if dom_counter:
        domains = _counter_shares(dom_counter, int(lengths.size))

    sft_info: dict[str, Any] = {
        "assistant_target_count": int(sum(assistant_counts))
        if assistant_counts
        else int(meta.get("assistant_target_count", 0)),
        "assistant_token_distribution": summarize_distribution(assistant_counts)
        if assistant_counts
        else {},
        "prompt_token_distribution": summarize_distribution(prompt_counts)
        if prompt_counts
        else {},
        "mean_assistant_ratio": float(np.mean(assistant_ratios))
        if assistant_ratios
        else 0.0,
        "system_prompt_examples": system_prompt_count,
        "turn_count_distribution": summarize_distribution(turn_counts)
        if turn_counts
        else {},
    }

    return {
        "name": entry.name,
        "stage": entry.stage,
        "format": "sft_stream",
        "path": str(path),
        "total_tokens": int(meta.get("token_count", int(np.sum(lengths)))),
        "scanned_tokens": int(np.sum(lengths)),
        "document_count": int(lengths.size),
        "document_boundaries_found": True,
        "trailing_partial_tokens": 0,
        "length_unit": "tokens",
        "length_distribution": summarize_distribution(
            lengths, context_lengths=entry.context_lengths
        ),
        "sources": sources,
        "domains": domains,
        "tokenizer": meta.get("tokenizer") or {},
        "sft": sft_info,
    }


def _pick_field(
    row: dict[str, Any], explicit_col: str, candidates: tuple[str, ...]
) -> str:
    if explicit_col:
        val = row.get(explicit_col)
        return str(val).strip() if val is not None and str(val).strip() else ""
    for col in candidates:
        val = row.get(col)
        if isinstance(val, str) and val.strip():
            return val.strip()
    meta = row.get("metadata")
    if isinstance(meta, dict):
        for col in candidates:
            val = meta.get(col)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _load_optional_tokenizer(
    tokenizer_path: str,
) -> spm.SentencePieceProcessor | None:
    if not tokenizer_path:
        return None
    resolved = Path(tokenizer_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"dataset stats tokenizer not found: {resolved}")
    return spm.SentencePieceProcessor(model_file=str(resolved))


def _profile_parquet(path: Path, entry: DatasetEntryConfig) -> dict[str, Any]:
    files = [path] if path.is_file() else sorted(p for p in path.glob("*.parquet") if p.is_file())
    if not files:
        raise FileNotFoundError(f"no parquet files found in {path}")

    tokenizer = _load_optional_tokenizer(entry.tokenizer)
    char_lengths: list[int] = []
    word_lengths: list[int] = []
    token_lengths: list[int] = []
    src_counter: Counter[str] = Counter()
    dom_counter: Counter[str] = Counter()
    total_docs = 0

    for pq_path in files:
        pq_file = pq.ParquetFile(pq_path)
        schema_names = set(pq_file.schema_arrow.names)
        if entry.text_column not in schema_names:
            raise ValueError(
                f"column {entry.text_column!r} not found in {pq_path}: {sorted(schema_names)}"
            )
        cols = [entry.text_column]
        src_col = entry.source_column or next(
            (c for c in _SOURCE_CANDIDATES if c in schema_names), ""
        )
        dom_col = entry.domain_column or next(
            (c for c in _DOMAIN_CANDIDATES if c in schema_names), ""
        )
        for extra in (src_col, dom_col):
            if extra and extra not in cols:
                cols.append(extra)

        for batch in pq_file.iter_batches(batch_size=1024, columns=cols):
            texts = batch.column(cols.index(entry.text_column)).to_pylist()
            srcs = (
                batch.column(cols.index(src_col)).to_pylist()
                if src_col
                else [entry.source] * len(texts)
            )
            doms = (
                batch.column(cols.index(dom_col)).to_pylist()
                if dom_col
                else [entry.domain] * len(texts)
            )
            for text, src, dom in zip(texts, srcs, doms):
                if not isinstance(text, str) or not text.strip():
                    continue
                total_docs += 1
                char_lengths.append(len(text))
                word_lengths.append(len(text.split()))
                if tokenizer is not None:
                    token_lengths.append(len(tokenizer.encode(text, out_type=int)) + 2)
                src_label = str(src).strip() if src else (entry.source or "unknown")
                dom_label = str(dom).strip() if dom else (entry.domain or "unknown")
                src_counter[src_label] += 1
                dom_counter[dom_label] += 1
                if entry.max_documents > 0 and total_docs >= entry.max_documents:
                    break
            if entry.max_documents > 0 and total_docs >= entry.max_documents:
                break
        if entry.max_documents > 0 and total_docs >= entry.max_documents:
            break

    primary_lengths = token_lengths if tokenizer is not None else word_lengths
    primary_unit = "tokens" if tokenizer is not None else "words"
    total_tokens = int(sum(token_lengths)) if tokenizer is not None else 0

    return {
        "name": entry.name,
        "stage": entry.stage,
        "format": "parquet",
        "path": str(path),
        "total_tokens": total_tokens,
        "scanned_tokens": total_tokens,
        "document_count": total_docs,
        "document_boundaries_found": True,
        "trailing_partial_tokens": 0,
        "length_unit": primary_unit,
        "length_distribution": summarize_distribution(
            primary_lengths,
            context_lengths=entry.context_lengths if tokenizer is not None else [],
        ),
        "char_distribution": summarize_distribution(char_lengths),
        "word_distribution": summarize_distribution(word_lengths),
        "sources": _counter_shares(src_counter, total_docs),
        "domains": _counter_shares(dom_counter, total_docs),
        "tokenizer": {"file": entry.tokenizer} if entry.tokenizer else {},
        "sft": {},
    }


def _profile_jsonl(path: Path, entry: DatasetEntryConfig) -> dict[str, Any]:
    files = (
        [path]
        if path.is_file()
        else sorted(
            p
            for p in (*path.glob("*.jsonl"), *path.glob("*.ndjson"))
            if p.is_file()
        )
    )
    if not files:
        raise FileNotFoundError(f"no jsonl files found in {path}")

    tokenizer = _load_optional_tokenizer(entry.tokenizer)
    char_lengths: list[int] = []
    word_lengths: list[int] = []
    token_lengths: list[int] = []
    turn_counts: list[int] = []
    prompt_chars: list[int] = []
    assistant_chars: list[int] = []
    assistant_ratios: list[float] = []
    system_prompt_count = 0
    src_counter: Counter[str] = Counter()
    dom_counter: Counter[str] = Counter()
    total_docs = 0
    saw_messages = False

    for jl_path in files:
        with jl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    continue

                if isinstance(row.get("messages"), list):
                    saw_messages = True
                    msgs = [m for m in row["messages"] if isinstance(m, dict)]
                    turn_counts.append(len(msgs))
                    if any(m.get("role") == "system" for m in msgs):
                        system_prompt_count += 1
                    p_txt = "\n".join(
                        str(m.get("content", ""))
                        for m in msgs
                        if m.get("role") != "assistant"
                    )
                    a_txt = "\n".join(
                        str(m.get("content", ""))
                        for m in msgs
                        if m.get("role") == "assistant"
                    )
                    full_txt = "\n".join(str(m.get("content", "")) for m in msgs)
                    prompt_chars.append(len(p_txt))
                    assistant_chars.append(len(a_txt))
                    tot_c = max(len(p_txt) + len(a_txt), 1)
                    assistant_ratios.append(len(a_txt) / tot_c)
                else:
                    raw_text = row.get(entry.text_column)
                    if not isinstance(raw_text, str) or not raw_text.strip():
                        continue
                    full_txt = raw_text

                total_docs += 1
                char_lengths.append(len(full_txt))
                word_lengths.append(len(full_txt.split()))
                if tokenizer is not None:
                    token_lengths.append(
                        len(tokenizer.encode(full_txt, out_type=int)) + 2
                    )

                src_label = _pick_field(row, entry.source_column, _SOURCE_CANDIDATES) or (
                    entry.source or "unknown"
                )
                dom_label = _pick_field(row, entry.domain_column, _DOMAIN_CANDIDATES) or (
                    entry.domain or "unknown"
                )
                src_counter[src_label] += 1
                dom_counter[dom_label] += 1

                if entry.max_documents > 0 and total_docs >= entry.max_documents:
                    break
        if entry.max_documents > 0 and total_docs >= entry.max_documents:
            break

    primary_lengths = token_lengths if tokenizer is not None else word_lengths
    primary_unit = "tokens" if tokenizer is not None else "words"
    total_tokens = int(sum(token_lengths)) if tokenizer is not None else 0

    sft_info: dict[str, Any] = {}
    if saw_messages:
        sft_info = {
            "system_prompt_examples": system_prompt_count,
            "turn_count_distribution": summarize_distribution(turn_counts),
            "prompt_char_distribution": summarize_distribution(prompt_chars),
            "assistant_char_distribution": summarize_distribution(assistant_chars),
            "mean_assistant_ratio": float(np.mean(assistant_ratios))
            if assistant_ratios
            else 0.0,
        }

    return {
        "name": entry.name,
        "stage": entry.stage,
        "format": "jsonl",
        "path": str(path),
        "total_tokens": total_tokens,
        "scanned_tokens": total_tokens,
        "document_count": total_docs,
        "document_boundaries_found": True,
        "trailing_partial_tokens": 0,
        "length_unit": primary_unit,
        "length_distribution": summarize_distribution(
            primary_lengths,
            context_lengths=entry.context_lengths if tokenizer is not None else [],
        ),
        "char_distribution": summarize_distribution(char_lengths),
        "word_distribution": summarize_distribution(word_lengths),
        "sources": _counter_shares(src_counter, total_docs),
        "domains": _counter_shares(dom_counter, total_docs),
        "tokenizer": {"file": entry.tokenizer} if entry.tokenizer else {},
        "sft": sft_info,
    }


def profile_dataset_entry(
    entry: DatasetEntryConfig,
    *,
    dataset_dir: Path,
) -> dict[str, Any]:
    """Compute statistics for one configured dataset artifact."""
    resolved = _resolve_entry_path(dataset_dir, entry.path)
    if not resolved.exists():
        raise FileNotFoundError(f"dataset path not found for {entry.name!r}: {resolved}")

    fmt = detect_dataset_format(resolved) if entry.format == "auto" else entry.format
    if fmt == "token_stream":
        return _profile_token_stream(resolved, entry)
    if fmt == "sft_stream":
        return _profile_sft_stream(resolved, entry)
    if fmt == "parquet":
        return _profile_parquet(resolved, entry)
    if fmt == "jsonl":
        return _profile_jsonl(resolved, entry)
    raise ValueError(f"unsupported dataset format {fmt!r}")


def _write_dataset_csv(records: list[dict[str, Any]], csv_path: Path) -> Path:
    fieldnames = [
        "name",
        "stage",
        "format",
        "path",
        "total_tokens",
        "document_count",
        "length_unit",
        "min",
        "p25",
        "p50",
        "p75",
        "p90",
        "p95",
        "p99",
        "max",
        "mean",
        "std",
        "sources_summary",
        "domains_summary",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            dist = rec.get("length_distribution") or {}
            writer.writerow(
                {
                    "name": rec.get("name", ""),
                    "stage": rec.get("stage", ""),
                    "format": rec.get("format", ""),
                    "path": rec.get("path", ""),
                    "total_tokens": rec.get("total_tokens", 0),
                    "document_count": rec.get("document_count", 0),
                    "length_unit": rec.get("length_unit", ""),
                    "min": dist.get("min", 0),
                    "p25": dist.get("p25", 0.0),
                    "p50": dist.get("p50", 0.0),
                    "p75": dist.get("p75", 0.0),
                    "p90": dist.get("p90", 0.0),
                    "p95": dist.get("p95", 0.0),
                    "p99": dist.get("p99", 0.0),
                    "max": dist.get("max", 0),
                    "mean": round(float(dist.get("mean", 0.0)), 3),
                    "std": round(float(dist.get("std", 0.0)), 3),
                    "sources_summary": ", ".join((rec.get("sources") or {}).keys()),
                    "domains_summary": ", ".join((rec.get("domains") or {}).keys()),
                }
            )
    return csv_path


def _generate_dataset_plots(
    records: list[dict[str, Any]], out_dir: Path
) -> list[Path]:
    if not records:
        return []
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots: list[Path] = []
    bucket_labels = [label for label, _, _ in _LENGTH_BUCKETS]

    # 1. Length distribution buckets across datasets.
    with_buckets = [
        rec
        for rec in records
        if sum((rec.get("length_distribution") or {}).get("buckets", {}).values()) > 0
    ]
    if with_buckets:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(bucket_labels))
        width = 0.8 / max(len(with_buckets), 1)
        for idx, rec in enumerate(with_buckets):
            buckets = rec["length_distribution"]["buckets"]
            total = max(sum(buckets.values()), 1)
            shares = [buckets.get(lbl, 0) / total for lbl in bucket_labels]
            ax.bar(
                x + (idx - (len(with_buckets) - 1) / 2) * width,
                shares,
                width=width,
                label=f"{rec['name']} ({rec['stage']}, {rec['length_unit']})",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(bucket_labels, rotation=20)
        ax.set_ylabel("Document Share")
        ax.set_title("Sequence Length Distributions by Dataset")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
        fig.tight_layout()
        dist_path = out_dir / "length_distributions.png"
        fig.savefig(dist_path, dpi=150)
        plt.close(fig)
        plots.append(dist_path)

    # 2. Total tokens per stage / dataset.
    with_tokens = [rec for rec in records if int(rec.get("total_tokens", 0)) > 0]
    if with_tokens:
        fig, ax = plt.subplots(figsize=(8, max(3.5, 0.5 * len(with_tokens) + 1.2)))
        names = [f"{rec['name']} ({rec['stage']})" for rec in with_tokens]
        vals = [int(rec["total_tokens"]) for rec in with_tokens]
        y = np.arange(len(names))
        ax.barh(y, vals, color="#2e8b57")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("Total Tokens (log scale)")
        ax.set_title("Dataset Scale Across Training Stages")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for idx, val in enumerate(vals):
            ax.text(val, idx, f" {format_tokens(val)}", va="center", fontsize=8)
        fig.tight_layout()
        comp_path = out_dir / "stage_composition.png"
        fig.savefig(comp_path, dpi=150)
        plt.close(fig)
        plots.append(comp_path)

    return plots


def _write_dataset_markdown(
    name: str,
    records: list[dict[str, Any]],
    plots: list[Path],
    md_path: Path,
) -> Path:
    def table(headers: list[str], rows: list[list[str]]) -> str:
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        for row in rows:
            lines.append(
                "| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |"
            )
        return "\n".join(lines)

    sections = [f"# Dataset Statistics Report: `{name}`\n"]

    overview_rows: list[list[str]] = []
    for rec in records:
        dist = rec.get("length_distribution") or {}
        overview_rows.append(
            [
                rec["name"],
                rec["stage"],
                rec["format"],
                format_tokens(int(rec.get("total_tokens", 0))),
                f"{int(rec.get('document_count', 0)):,}",
                rec.get("length_unit", "-"),
                f"{dist.get('mean', 0.0):.1f}",
                f"{dist.get('p50', 0.0):.1f}",
                f"{dist.get('p95', 0.0):.1f}",
                f"{dist.get('max', 0):,}",
            ]
        )
    sections.append("## Overview Across Stages\n")
    sections.append(
        table(
            [
                "Dataset",
                "Stage",
                "Format",
                "Tokens",
                "Docs / Examples",
                "Unit",
                "Mean",
                "p50",
                "p95",
                "Max",
            ],
            overview_rows,
        )
        + "\n"
    )

    for rec in records:
        sections.append(f"## `{rec['name']}` ({rec['stage']} / {rec['format']})\n")
        dist = rec.get("length_distribution") or {}
        trunc = dist.get("truncation_rates") or {}
        if trunc:
            trunc_rows = [[ctx, f"{100.0 * rate:.2f}%"] for ctx, rate in trunc.items()]
            sections.append("### Context Length Truncation Rates\n")
            sections.append(table(["Context Length", "Exceeding Rate"], trunc_rows) + "\n")

        sources = rec.get("sources") or {}
        if sources:
            src_rows = []
            for src_name, info in sources.items():
                if isinstance(info, dict) and "share" in info:
                    src_rows.append(
                        [src_name, f"{info.get('count', 0):,}", f"{100.0 * info['share']:.2f}%"]
                    )
                elif isinstance(info, dict) and "tokens" in info:
                    src_rows.append(
                        [src_name, format_tokens(int(info.get("tokens", 0))), "-"]
                    )
                else:
                    src_rows.append([src_name, str(info), "-"])
            sections.append("### Sources\n")
            sections.append(table(["Source", "Volume / Count", "Share"], src_rows) + "\n")

        domains = rec.get("domains") or {}
        if domains:
            dom_rows = []
            for dom_name, info in domains.items():
                if isinstance(info, dict) and "share" in info:
                    dom_rows.append(
                        [dom_name, f"{info.get('count', 0):,}", f"{100.0 * info['share']:.2f}%"]
                    )
                elif isinstance(info, dict) and "tokens" in info:
                    dom_rows.append(
                        [dom_name, format_tokens(int(info.get("tokens", 0))), "-"]
                    )
                else:
                    dom_rows.append([dom_name, str(info), "-"])
            sections.append("### Domains\n")
            sections.append(table(["Domain", "Volume / Count", "Share"], dom_rows) + "\n")

        sft = rec.get("sft") or {}
        if sft:
            sections.append("### SFT Conversation Breakdown\n")
            asst_dist = sft.get("assistant_token_distribution") or {}
            prompt_dist = sft.get("prompt_token_distribution") or {}
            turn_dist = sft.get("turn_count_distribution") or {}
            sft_rows = [
                ["Mean assistant share", f"{100.0 * float(sft.get('mean_assistant_ratio', 0.0)):.2f}%"],
                ["Examples with system prompt", f"{int(sft.get('system_prompt_examples', 0)):,}"],
                ["Assistant targets (tokens)", f"{int(sft.get('assistant_target_count', 0)):,}"],
            ]
            if turn_dist:
                sft_rows.append(
                    ["Turns per example (mean / max)", f"{turn_dist.get('mean', 0.0):.2f} / {turn_dist.get('max', 0)}"]
                )
            if prompt_dist:
                sft_rows.append(
                    ["Prompt tokens (mean / p95)", f"{prompt_dist.get('mean', 0.0):.1f} / {prompt_dist.get('p95', 0.0):.1f}"]
                )
            if asst_dist:
                sft_rows.append(
                    ["Assistant tokens (mean / p95)", f"{asst_dist.get('mean', 0.0):.1f} / {asst_dist.get('p95', 0.0):.1f}"]
                )
            prompt_chars = sft.get("prompt_char_distribution") or {}
            asst_chars = sft.get("assistant_char_distribution") or {}
            if prompt_chars:
                sft_rows.append(
                    ["Prompt chars (mean / p95)", f"{prompt_chars.get('mean', 0.0):.1f} / {prompt_chars.get('p95', 0.0):.1f}"]
                )
            if asst_chars:
                sft_rows.append(
                    ["Assistant chars (mean / p95)", f"{asst_chars.get('mean', 0.0):.1f} / {asst_chars.get('p95', 0.0):.1f}"]
                )
            sections.append(table(["Metric", "Value"], sft_rows) + "\n")

    if plots:
        sections.append("## Plots\n")
        for p in plots:
            sections.append(f"- `{p.name}`")
        sections.append("")

    md_path.write_text("\n".join(sections), encoding="utf-8")
    return md_path


def run_dataset_stats(config: DatasetStatsConfig) -> dict[str, Any]:
    """Profile all configured datasets across stages and write JSON/CSV/Markdown/plots."""
    if not config.datasets:
        raise ValueError("DatasetStatsConfig.datasets must contain at least one dataset")

    configure_logging(config.logging)
    dataset_root = Path(config.dataset_dir).expanduser().resolve()
    out_dir = Path(config.output_dir).expanduser().resolve() / config.name
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save(out_dir / "config.toml")

    records = [
        profile_dataset_entry(entry, dataset_dir=dataset_root)
        for entry in config.datasets
    ]

    json_path = out_dir / "dataset_stats.json"
    json_path.write_text(
        json.dumps({"name": config.name, "datasets": records}, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = _write_dataset_csv(records, out_dir / "dataset_stats.csv")
    plots = _generate_dataset_plots(records, out_dir) if config.generate_plots else []
    md_path = _write_dataset_markdown(
        config.name, records, plots, out_dir / "dataset_stats.md"
    )

    logger.success(
        "Dataset stats '{}' finished ({} datasets); report at {}",
        config.name,
        len(records),
        md_path,
    )
    return {
        "name": config.name,
        "output_dir": str(out_dir),
        "datasets": records,
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
    }
