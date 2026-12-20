"""Pipelined, resumable downloader + filter for wikimedia/wikipedia (20231101.it).

Overlaps downloading shard i+1 with filtering + SentencePiece token counting on
shard i. Saves zstd-compressed Parquet shards, per-shard JSON reports, summary.md,
and samples.md under artifacts/mid-training/wikipedia/filtered_min512/.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import queue
import random
import re
import sys
import threading
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from download_finepdfs_sample import (
    _load_hf_token,
    download_shard,
    list_remote_shards,
)
from filter_finepdfs import (
    DEFAULT_TOKENIZER,
    PROJECT_ROOT,
    repeated_line_ratio,
    repeated_ngram_ratio,
)

DEFAULT_REPO_ID = "wikimedia/wikipedia"
DEFAULT_SUBDIR = "20231101.it"
DEFAULT_RAW_DIR = PROJECT_ROOT / "artifacts" / "mid-training" / "wikipedia" / "raw"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "mid-training" / "wikipedia" / "filtered_min512"
)

# Standalone trailing Italian Wikipedia reference/link section headings.
TRAILING_SECTION_RE = re.compile(
    r"\n[ \t]*(?:"
    r"Note|Note bibliografiche|Note e riferimenti|"
    r"Bibliografia|"
    r"Voci correlate|Altri progetti|Collegamenti esterni"
    r")[ \t]*(?:\n|$)",
    re.IGNORECASE,
)
# Bare gallery/source headings that only get stripped when sitting at the very end.
TRAILING_BARE_HEADING_RE = re.compile(
    r"(?:\n[ \t]*(?:Galleria d'immagini|Galleria fotografica|Fonti|Riferimenti|Approfondimenti)[ \t]*)+\Z",
    re.IGNORECASE,
)
DISAMBIG_TITLE_RE = re.compile(r"\(disambigua\)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class WikiFilterConfig:
    min_chars_prefilter: int = 1200
    min_sp_tokens: int = 512
    max_sp_tokens: int = 32000
    min_alpha_ratio: float = 0.60
    max_repeated_line_ratio: float = 0.15
    max_repeated_ngram_ratio: float = 0.08
    ngram_size: int = 8
    strip_wiki_tails: bool = True
    drop_disambiguation: bool = True


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_parquet(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    if records:
        table = pa.Table.from_pylist(records)
    else:
        schema = pa.schema(
            [
                ("id", pa.string()),
                ("url", pa.string()),
                ("title", pa.string()),
                ("text", pa.string()),
                ("text_bytes", pa.int64()),
                ("sp_token_count", pa.int64()),
                ("alpha_ratio", pa.float64()),
                ("repeated_line_ratio", pa.float64()),
                ("repeated_ngram_ratio", pa.float64()),
                ("tail_stripped", pa.bool_()),
            ]
        )
        table = pa.Table.from_pylist([], schema=schema)
    pq.write_table(table, tmp, compression="zstd")
    pq.ParquetFile(tmp)
    tmp.replace(path)


def _shard_complete(parquet_path: Path, report_path: Path) -> bool:
    if not parquet_path.is_file() or not report_path.is_file():
        return False
    try:
        pq.ParquetFile(parquet_path)
        json.loads(report_path.read_text(encoding="utf-8"))
        return True
    except Exception:
        return False


def strip_wiki_trailing_sections(text: str) -> tuple[str, bool]:
    """Remove trailing Note/Bibliografia/link sections and bare end-of-article headings."""
    original = text
    match = TRAILING_SECTION_RE.search(text, int(len(text) * 0.4))
    if match is not None:
        candidate = text[: match.start()].rstrip()
        if candidate:
            text = candidate
    candidate = TRAILING_BARE_HEADING_RE.sub("", text).rstrip()
    if candidate:
        text = candidate
    return text, text != original


def alphabetic_ratio(text: str) -> float:
    non_space = sum(not ch.isspace() for ch in text)
    if non_space == 0:
        return 0.0
    alpha = sum(ch.isalpha() for ch in text)
    return alpha / non_space


def filter_one_shard(
    raw_path: Path,
    out_parquet: Path,
    out_report: Path,
    cfg: WikiFilterConfig,
    sp: Any,
    *,
    collect_samples: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Filter one raw Italian Wikipedia Parquet shard and write filtered Parquet + report."""
    t0 = time.perf_counter()
    pf = pq.ParquetFile(raw_path)

    total_rows = 0
    total_raw_bytes = 0
    tails_stripped = 0
    rejections: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []
    rejected_examples: dict[str, list[dict[str, Any]]] = {}

    for batch in pf.iter_batches(batch_size=2048, columns=["id", "url", "title", "text"]):
        for row in batch.to_pylist():
            total_rows += 1
            raw_text = row.get("text") or ""
            total_raw_bytes += len(raw_text.encode("utf-8"))
            title = str(row.get("title") or "")

            if cfg.drop_disambiguation and DISAMBIG_TITLE_RE.search(title):
                rejections["disambiguation"] += 1
                continue

            text = raw_text.replace("\u00a0", " ").strip()
            tail_stripped = False
            if cfg.strip_wiki_tails:
                text, tail_stripped = strip_wiki_trailing_sections(text)
                if tail_stripped:
                    tails_stripped += 1

            # Fast pre-filter before running regex/tokenization.
            if len(text) < cfg.min_chars_prefilter:
                rejections["too_short"] += 1
                continue

            alpha = alphabetic_ratio(text)
            if alpha < cfg.min_alpha_ratio:
                rejections["low_alpha_ratio"] += 1
                if collect_samples:
                    bucket = rejected_examples.setdefault("low_alpha_ratio", [])
                    if len(bucket) < 4:
                        bucket.append(
                            {
                                "title": title,
                                "url": str(row.get("url") or ""),
                                "alpha_ratio": round(alpha, 3),
                                "snippet": text[:500],
                            }
                        )
                continue

            rep_line = repeated_line_ratio(text)
            if rep_line > cfg.max_repeated_line_ratio:
                rejections["repeated_lines"] += 1
                if collect_samples:
                    bucket = rejected_examples.setdefault("repeated_lines", [])
                    if len(bucket) < 4:
                        bucket.append(
                            {
                                "title": title,
                                "url": str(row.get("url") or ""),
                                "rep_line": round(rep_line, 3),
                                "snippet": text[:500],
                            }
                        )
                continue

            rep_ngram = repeated_ngram_ratio(text, n=cfg.ngram_size)
            if rep_ngram > cfg.max_repeated_ngram_ratio:
                rejections["repeated_ngrams"] += 1
                if collect_samples:
                    bucket = rejected_examples.setdefault("repeated_ngrams", [])
                    if len(bucket) < 4:
                        bucket.append(
                            {
                                "title": title,
                                "url": str(row.get("url") or ""),
                                "rep_ngram": round(rep_ngram, 3),
                                "snippet": text[:500],
                            }
                        )
                continue

            sp_tokens = len(sp.encode(text, out_type=int)) + 2
            if sp_tokens < cfg.min_sp_tokens:
                rejections["too_short"] += 1
                continue
            if cfg.max_sp_tokens > 0 and sp_tokens > cfg.max_sp_tokens:
                rejections["too_long"] += 1
                if collect_samples:
                    bucket = rejected_examples.setdefault("too_long", [])
                    if len(bucket) < 4:
                        bucket.append(
                            {
                                "title": title,
                                "url": str(row.get("url") or ""),
                                "sp_tokens": sp_tokens,
                                "snippet": text[:500],
                            }
                        )
                continue

            accepted.append(
                {
                    "id": str(row.get("id") or ""),
                    "url": str(row.get("url") or ""),
                    "title": title,
                    "text": text,
                    "text_bytes": len(text.encode("utf-8")),
                    "sp_token_count": int(sp_tokens),
                    "alpha_ratio": round(alpha, 4),
                    "repeated_line_ratio": round(rep_line, 4),
                    "repeated_ngram_ratio": round(rep_ngram, 4),
                    "tail_stripped": tail_stripped,
                }
            )

    _atomic_write_parquet(out_parquet, accepted)
    elapsed = time.perf_counter() - t0

    sp_arr = np.array([r["sp_token_count"] for r in accepted], dtype=np.int64)
    byte_arr = np.array([r["text_bytes"] for r in accepted], dtype=np.int64)

    shard_report: dict[str, Any] = {
        "shard": raw_path.name,
        "raw_docs": total_rows,
        "raw_text_bytes": total_raw_bytes,
        "accepted_docs": len(accepted),
        "accepted_sp_tokens": int(sp_arr.sum()) if len(accepted) else 0,
        "accepted_text_bytes": int(byte_arr.sum()) if len(accepted) else 0,
        "output_parquet_bytes": out_parquet.stat().st_size,
        "ge_1024_docs": int((sp_arr >= 1024).sum()) if len(accepted) else 0,
        "ge_1024_tokens": int(sp_arr[sp_arr >= 1024].sum()) if len(accepted) else 0,
        "ge_2048_docs": int((sp_arr >= 2048).sum()) if len(accepted) else 0,
        "ge_2048_tokens": int(sp_arr[sp_arr >= 2048].sum()) if len(accepted) else 0,
        "ge_4096_docs": int((sp_arr >= 4096).sum()) if len(accepted) else 0,
        "ge_4096_tokens": int(sp_arr[sp_arr >= 4096].sum()) if len(accepted) else 0,
        "tails_stripped": tails_stripped,
        "rejections": dict(rejections),
        "filter_seconds": round(elapsed, 2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(out_report, json.dumps(shard_report, indent=2) + "\n")

    sample_picks: list[dict[str, Any]] = []
    if collect_samples and accepted:
        rng = random.Random(42)
        by_len = sorted(accepted, key=lambda r: r["sp_token_count"])
        sample_picks = [
            {"label": "Shortest accepted", **by_len[0]},
            {"label": "Median length accepted", **by_len[len(by_len) // 2]},
            {"label": "Longest accepted", **by_len[-1]},
        ]
        for i, rec in enumerate(rng.sample(accepted, min(5, len(accepted))), start=1):
            sample_picks.append({"label": f"Random accepted #{i}", **rec})

    return shard_report, sample_picks, rejected_examples


def write_samples_md(
    path: Path,
    accepted_picks: list[dict[str, Any]],
    rejected_examples: dict[str, list[dict[str, Any]]],
) -> None:
    lines = ["# Italian Wikipedia Filtering Samples", ""]
    if accepted_picks:
        lines += ["## Accepted Samples", ""]
        for rec in accepted_picks:
            text = rec["text"]
            head = text[:700].replace("\n", "\n> ")
            tail = text[-400:].replace("\n", "\n> ") if len(text) > 1100 else ""
            lines += [
                f"### {rec['label']}: {rec['title']}",
                f"- **URL:** `{rec['url']}`",
                f"- **Stats:** `sp_tokens={rec['sp_token_count']}`, `alpha={rec['alpha_ratio']}`, "
                f"`rep_line={rec['repeated_line_ratio']}`, `rep_8gram={rec['repeated_ngram_ratio']}`, "
                f"`tail_stripped={rec['tail_stripped']}`",
                "",
                "**Start:**",
                f"> {head}",
                "",
            ]
            if tail:
                lines += ["**End:**", f"> {tail}", ""]

    if rejected_examples:
        lines += ["## Sample Rejections", ""]
        for reason, items in rejected_examples.items():
            lines += [f"### Rejected: `{reason}`", ""]
            for i, item in enumerate(items[:3], start=1):
                snippet = item["snippet"].replace("\n", "\n> ")
                meta = {k: v for k, v in item.items() if k != "snippet"}
                lines += [f"#### {reason} #{i} (`{meta}`)", "", f"> {snippet}", ""]

    _atomic_write_text(path, "\n".join(lines) + "\n")


def write_summary(
    output_dir: Path,
    *,
    repo_id: str,
    subdir: str,
    pinned_sha: str,
    total_target_shards: int,
    cfg: WikiFilterConfig,
    tokenizer_path: Path,
    shard_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_docs = sum(r["raw_docs"] for r in shard_reports)
    raw_bytes = sum(r["raw_text_bytes"] for r in shard_reports)
    acc_docs = sum(r["accepted_docs"] for r in shard_reports)
    acc_sp_tokens = sum(r["accepted_sp_tokens"] for r in shard_reports)
    acc_bytes = sum(r["accepted_text_bytes"] for r in shard_reports)
    out_bytes = sum(r["output_parquet_bytes"] for r in shard_reports)
    ge1k_docs = sum(r["ge_1024_docs"] for r in shard_reports)
    ge1k_toks = sum(r["ge_1024_tokens"] for r in shard_reports)
    ge2k_docs = sum(r["ge_2048_docs"] for r in shard_reports)
    ge2k_toks = sum(r["ge_2048_tokens"] for r in shard_reports)
    ge4k_docs = sum(r["ge_4096_docs"] for r in shard_reports)
    ge4k_toks = sum(r["ge_4096_tokens"] for r in shard_reports)
    tails_stripped = sum(r["tails_stripped"] for r in shard_reports)

    rejections: Counter[str] = Counter()
    for r in shard_reports:
        rejections.update(r["rejections"])

    summary = {
        "repo_id": repo_id,
        "subdir": subdir,
        "pinned_sha": pinned_sha,
        "tokenizer": str(tokenizer_path),
        "config": asdict(cfg),
        "completed_shards": len(shard_reports),
        "total_target_shards": total_target_shards,
        "totals": {
            "raw_docs": raw_docs,
            "raw_text_bytes": raw_bytes,
            "accepted_docs": acc_docs,
            "doc_retention_pct": round(100.0 * acc_docs / raw_docs, 3) if raw_docs else 0.0,
            "text_byte_retention_pct": round(100.0 * acc_bytes / raw_bytes, 3) if raw_bytes else 0.0,
            "accepted_sp_tokens": acc_sp_tokens,
            "accepted_text_bytes": acc_bytes,
            "output_parquet_bytes": out_bytes,
            "bytes_per_sp_token": round(acc_bytes / acc_sp_tokens, 3) if acc_sp_tokens else 0.0,
            "tails_stripped": tails_stripped,
            "ge_1024_docs": ge1k_docs,
            "ge_1024_tokens": ge1k_toks,
            "ge_2048_docs": ge2k_docs,
            "ge_2048_tokens": ge2k_toks,
            "ge_4096_docs": ge4k_docs,
            "ge_4096_tokens": ge4k_toks,
        },
        "rejections": dict(rejections.most_common()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(output_dir / "summary.json", json.dumps(summary, indent=2) + "\n")

    t = summary["totals"]
    lines = [
        "# Italian Wikipedia (`20231101.it`) Filtered Subset Summary",
        "",
        f"- **Source:** `{repo_id}/{subdir}` @ `{pinned_sha[:12]}`",
        f"- **Progress:** {len(shard_reports)} / {total_target_shards} shards",
        f"- **Accepted docs:** {t['accepted_docs']:,} / {t['raw_docs']:,} ({t['doc_retention_pct']}%)",
        f"- **Accepted `production_16k` tokens:** **{t['accepted_sp_tokens']:,}** ({t['accepted_sp_tokens']/1e6:.2f}M)",
        f"- **Pure UTF-8 text:** {t['accepted_text_bytes']/1e9:.3f} GB / {t['raw_text_bytes']/1e9:.3f} GB ({t['text_byte_retention_pct']}%, {t['bytes_per_sp_token']} B/tok)",
        f"- **Filtered Parquet size:** {t['output_parquet_bytes']/1e6:.1f} MB",
        f"- **Long-doc tokens:** `>=1024`: **{ge1k_toks/1e6:.2f}M** ({ge1k_docs:,} docs) | "
        f"`>=2048`: **{ge2k_toks/1e6:.2f}M** ({ge2k_docs:,} docs) | "
        f"`>=4096`: **{ge4k_toks/1e6:.2f}M** ({ge4k_docs:,} docs)",
        "",
        "## Rejection Counts",
        "",
        "| Reason | Docs |",
        "|---|---:|",
    ]
    for reason, count in summary["rejections"].items():
        lines.append(f"| `{reason}` | {count:,} |")

    lines += [
        "",
        "## Per-Shard Breakdown",
        "",
        "| Shard | Raw Docs | Accepted Docs | `production_16k` Toks | `>=2048` Toks | Text MB | Filter Time |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(shard_reports, key=lambda x: x["shard"]):
        lines.append(
            f"| `{r['shard']}` | {r['raw_docs']:,} | {r['accepted_docs']:,} | "
            f"{r['accepted_sp_tokens']/1e6:.2f}M | {r['ge_2048_tokens']/1e6:.2f}M | "
            f"{r['accepted_text_bytes']/1e6:.1f} | {r['filter_seconds']:.1f}s |"
        )
    _atomic_write_text(output_dir / "summary.md", "\n".join(lines) + "\n")
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--subdir", default=DEFAULT_SUBDIR)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="optional comma-separated shard indices to process (default: all shards)",
    )
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--prefetch-shards", type=int, default=1)
    parser.add_argument("--force", action="store_true")

    parser.add_argument("--min-chars-prefilter", type=int, default=1200)
    parser.add_argument("--min-sp-tokens", type=int, default=512)
    parser.add_argument("--max-sp-tokens", type=int, default=32000)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.60)
    parser.add_argument("--max-repeated-line-ratio", type=float, default=0.15)
    parser.add_argument("--max-repeated-ngram-ratio", type=float, default=0.08)
    parser.add_argument("--ngram-size", type=int, default=8)
    parser.add_argument("--no-strip-wiki-tails", action="store_true")
    parser.add_argument("--keep-disambiguation", action="store_true")
    parser.add_argument(
        "--trim-existing",
        action="store_true",
        help="trim trailing sections on already-filtered local shards in-place (no downloads)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="parallel workers for --trim-existing (default: 4)",
    )
    return parser.parse_args(argv)


def _trim_existing_shard_worker(
    args_tuple: tuple[str, str, str, int, bool],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    shard_str, report_str, tok_str, min_sp_tokens, collect_samples = args_tuple
    import sentencepiece as spm

    shard_path = Path(shard_str)
    report_path = Path(report_str)
    sp = spm.SentencePieceProcessor(model_file=tok_str)
    t0 = time.perf_counter()

    old_report = json.loads(report_path.read_text(encoding="utf-8"))
    pf = pq.ParquetFile(shard_path)
    schema = pf.schema_arrow
    tmp_path = shard_path.with_suffix(".parquet.tmp")

    accepted_docs = 0
    accepted_sp_tokens = 0
    accepted_text_bytes = 0
    ge_1024_docs = ge_1024_tokens = 0
    ge_2048_docs = ge_2048_tokens = 0
    ge_4096_docs = ge_4096_tokens = 0
    newly_trimmed = 0
    dropped_short = 0

    shortest_rec: dict[str, Any] | None = None
    longest_rec: dict[str, Any] | None = None
    reservoir: list[dict[str, Any]] = []
    rng = random.Random(42)

    try:
        with pq.ParquetWriter(tmp_path, schema, compression="zstd") as writer:
            for batch in pf.iter_batches(batch_size=2048):
                out_rows: list[dict[str, Any]] = []
                for row in batch.to_pylist():
                    text = row["text"]
                    cleaned, changed = strip_wiki_trailing_sections(text)
                    if changed:
                        newly_trimmed += 1
                        sp_tokens = len(sp.encode(cleaned, out_type=int)) + 2
                        if sp_tokens < min_sp_tokens:
                            dropped_short += 1
                            continue
                        row["text"] = cleaned
                        row["text_bytes"] = len(cleaned.encode("utf-8"))
                        row["sp_token_count"] = int(sp_tokens)
                        row["tail_stripped"] = True

                    toks = int(row["sp_token_count"])
                    nbytes = int(row["text_bytes"])
                    accepted_docs += 1
                    accepted_sp_tokens += toks
                    accepted_text_bytes += nbytes
                    if toks >= 1024:
                        ge_1024_docs += 1
                        ge_1024_tokens += toks
                    if toks >= 2048:
                        ge_2048_docs += 1
                        ge_2048_tokens += toks
                    if toks >= 4096:
                        ge_4096_docs += 1
                        ge_4096_tokens += toks

                    if collect_samples:
                        if shortest_rec is None or toks < shortest_rec["sp_token_count"]:
                            shortest_rec = dict(row)
                        if longest_rec is None or toks > longest_rec["sp_token_count"]:
                            longest_rec = dict(row)
                        if len(reservoir) < 6:
                            reservoir.append(dict(row))
                        else:
                            j = rng.randrange(accepted_docs)
                            if j < 6:
                                reservoir[j] = dict(row)

                    out_rows.append(row)

                if out_rows:
                    writer.write_table(pa.Table.from_pylist(out_rows, schema=schema))

        pq.ParquetFile(tmp_path)
        tmp_path.replace(shard_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    elapsed = time.perf_counter() - t0
    rejections = Counter(old_report.get("rejections", {}))
    if dropped_short:
        rejections["too_short"] += dropped_short

    new_report = {
        **old_report,
        "accepted_docs": accepted_docs,
        "accepted_sp_tokens": accepted_sp_tokens,
        "accepted_text_bytes": accepted_text_bytes,
        "output_parquet_bytes": shard_path.stat().st_size,
        "ge_1024_docs": ge_1024_docs,
        "ge_1024_tokens": ge_1024_tokens,
        "ge_2048_docs": ge_2048_docs,
        "ge_2048_tokens": ge_2048_tokens,
        "ge_4096_docs": ge_4096_docs,
        "ge_4096_tokens": ge_4096_tokens,
        "tails_stripped": int(old_report.get("tails_stripped", 0)) + newly_trimmed,
        "newly_trimmed_pass2": newly_trimmed,
        "dropped_short_after_trim": dropped_short,
        "rejections": dict(rejections),
        "trim_pass_seconds": round(elapsed, 2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(report_path, json.dumps(new_report, indent=2) + "\n")

    sample_picks: list[dict[str, Any]] = []
    if collect_samples and accepted_docs:
        if shortest_rec is not None:
            sample_picks.append({"label": "Shortest accepted", **shortest_rec})
        if longest_rec is not None:
            sample_picks.append({"label": "Longest accepted", **longest_rec})
        for i, rec in enumerate(reservoir[:5], start=1):
            sample_picks.append({"label": f"Random accepted #{i}", **rec})

    return new_report, sample_picks


def run_trim_existing(output_dir: Path, tok_path: Path, cfg: WikiFilterConfig, workers: int) -> int:
    shards_out = output_dir / "shards"
    reports_out = output_dir / "reports"
    shard_files = sorted(p for p in shards_out.glob("*.parquet") if p.is_file())
    if not shard_files:
        raise FileNotFoundError(f"No filtered shards found in {shards_out}")

    old_summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    tasks = [
        (
            str(p),
            str(reports_out / f"{p.stem}.json"),
            str(tok_path),
            cfg.min_sp_tokens,
            idx == 0,
        )
        for idx, p in enumerate(shard_files)
    ]

    t0 = time.perf_counter()
    shard_reports: list[dict[str, Any]] = []
    sample_picks: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        for rep, picks in pool.map(_trim_existing_shard_worker, tasks):
            shard_reports.append(rep)
            if picks:
                sample_picks = picks
            print(
                f"[trim] {rep['shard']}: trimmed={rep['newly_trimmed_pass2']:,}, "
                f"dropped_short={rep['dropped_short_after_trim']:,}, "
                f"kept={rep['accepted_sp_tokens']/1e6:.2f}M toks ({rep['trim_pass_seconds']:.1f}s)",
                flush=True,
            )

    write_samples_md(output_dir / "samples.md", sample_picks, {})
    summary = write_summary(
        output_dir,
        repo_id=old_summary["repo_id"],
        subdir=old_summary["subdir"],
        pinned_sha=old_summary["pinned_sha"],
        total_target_shards=len(shard_reports),
        cfg=cfg,
        tokenizer_path=tok_path,
        shard_reports=shard_reports,
    )
    dt = time.perf_counter() - t0
    tot = summary["totals"]
    print(
        f"\nTrimmed {len(shard_reports)} shards in {dt:.1f}s -> "
        f"{tot['accepted_docs']:,} docs, {tot['accepted_sp_tokens']:,} sp tokens "
        f"({tot['accepted_text_bytes']/1e9:.3f} GB text, "
        f"{tot['output_parquet_bytes']/1e6:.1f} MB parquet)",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    shards_out = output_dir / "shards"
    reports_out = output_dir / "reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shards_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)

    cfg = WikiFilterConfig(
        min_chars_prefilter=args.min_chars_prefilter,
        min_sp_tokens=args.min_sp_tokens,
        max_sp_tokens=args.max_sp_tokens,
        min_alpha_ratio=args.min_alpha_ratio,
        max_repeated_line_ratio=args.max_repeated_line_ratio,
        max_repeated_ngram_ratio=args.max_repeated_ngram_ratio,
        ngram_size=args.ngram_size,
        strip_wiki_tails=not args.no_strip_wiki_tails,
        drop_disambiguation=not args.keep_disambiguation,
    )

    tok_path = args.tokenizer.expanduser().resolve()
    if not tok_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tok_path}")

    if args.trim_existing:
        return run_trim_existing(output_dir, tok_path, cfg, workers=args.workers)

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(tok_path))

    token = _load_hf_token()
    pinned_sha, all_shards = list_remote_shards(
        repo_id=args.repo_id,
        subdir=args.subdir,
        revision=args.revision,
        token=token,
    )
    if args.indices is not None:
        indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        target_shards = [all_shards[i] for i in indices]
    else:
        target_shards = list(all_shards)

    preexisting_raw = {p.name for p in raw_dir.glob("*.parquet") if p.is_file()}
    shard_reports: list[dict[str, Any]] = []
    pending_shards: list[dict[str, Any]] = []

    for shard in target_shards:
        fname = shard["filename"]
        out_pq = shards_out / fname
        out_rep = reports_out / f"{Path(fname).stem}.json"
        if not args.force and _shard_complete(out_pq, out_rep):
            shard_reports.append(json.loads(out_rep.read_text(encoding="utf-8")))
        else:
            pending_shards.append(shard)

    print(
        f"Wikipedia pipeline @ {pinned_sha[:12]}: {len(target_shards)} target shard(s), "
        f"{len(shard_reports)} already complete, {len(pending_shards)} remaining -> {output_dir}",
        flush=True,
    )
    if not pending_shards:
        summary = write_summary(
            output_dir,
            repo_id=args.repo_id,
            subdir=args.subdir,
            pinned_sha=pinned_sha,
            total_target_shards=len(target_shards),
            cfg=cfg,
            tokenizer_path=tok_path,
            shard_reports=shard_reports,
        )
        print(
            f"All shards already complete: {summary['totals']['accepted_sp_tokens']/1e6:.2f}M tokens",
            flush=True,
        )
        return 0

    work_q: queue.Queue[tuple[dict[str, Any], Path, bool] | Exception | None] = queue.Queue(
        maxsize=max(1, args.prefetch_shards)
    )
    stop_event = threading.Event()

    def producer() -> None:
        try:
            for shard in pending_shards:
                if stop_event.is_set():
                    break
                fname = shard["filename"]
                was_preexisting = fname in preexisting_raw
                t_dl = time.perf_counter()
                local_path = download_shard(
                    args.repo_id,
                    pinned_sha,
                    shard,
                    raw_dir,
                    token=token,
                    force=False,
                    show_progress=False,
                )
                dl_dt = time.perf_counter() - t_dl
                if not was_preexisting:
                    mb = (shard.get("size") or local_path.stat().st_size) / 1e6
                    rate = mb / dl_dt if dl_dt > 0 else 0.0
                    print(
                        f"[download] {fname}: {mb:.1f} MB in {dl_dt:.1f}s ({rate:.1f} MB/s)",
                        flush=True,
                    )
                else:
                    print(f"[download] {fname}: reused local raw shard", flush=True)
                work_q.put((shard, local_path, was_preexisting))
        except BaseException as exc:
            work_q.put(exc)
        finally:
            work_q.put(None)

    t_start = time.perf_counter()
    dl_thread = threading.Thread(target=producer, daemon=True)
    dl_thread.start()

    wrote_samples = False
    try:
        while True:
            item = work_q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            shard, local_path, was_preexisting = item
            fname = shard["filename"]
            out_pq = shards_out / fname
            out_rep = reports_out / f"{Path(fname).stem}.json"

            rep, sample_picks, rej_samples = filter_one_shard(
                local_path,
                out_pq,
                out_rep,
                cfg,
                sp,
                collect_samples=not wrote_samples,
            )
            if not wrote_samples:
                write_samples_md(output_dir / "samples.md", sample_picks, rej_samples)
                wrote_samples = True

            shard_reports.append(rep)
            summary = write_summary(
                output_dir,
                repo_id=args.repo_id,
                subdir=args.subdir,
                pinned_sha=pinned_sha,
                total_target_shards=len(target_shards),
                cfg=cfg,
                tokenizer_path=tok_path,
                shard_reports=shard_reports,
            )

            if (not args.keep_raw) and (not was_preexisting) and local_path.is_file():
                local_path.unlink()

            elapsed_min = (time.perf_counter() - t_start) / 60.0
            done = len(shard_reports)
            tot_m = summary["totals"]["accepted_sp_tokens"] / 1e6
            print(
                f"[filter {done:2d}/{len(target_shards)}] {fname}: "
                f"{rep['accepted_docs']:,}/{rep['raw_docs']:,} docs, "
                f"{rep['accepted_sp_tokens']/1e6:.2f}M toks in {rep['filter_seconds']:.1f}s | "
                f"cumulative: {tot_m:.2f}M toks ({elapsed_min:.1f}m elapsed)",
                flush=True,
            )
    except BaseException:
        stop_event.set()
        raise
    finally:
        dl_thread.join(timeout=10.0)

    tot = summary["totals"]
    print(
        f"\nDone! {tot['accepted_docs']:,}/{tot['raw_docs']:,} docs "
        f"({tot['doc_retention_pct']}%), {tot['accepted_sp_tokens']:,} sp tokens "
        f"({tot['accepted_text_bytes']/1e9:.3f} GB text, "
        f"{tot['output_parquet_bytes']/1e6:.1f} MB parquet)\n"
        f"Shards:  {shards_out}\nSummary: {output_dir / 'summary.md'}\n"
        f"Samples: {output_dir / 'samples.md'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
