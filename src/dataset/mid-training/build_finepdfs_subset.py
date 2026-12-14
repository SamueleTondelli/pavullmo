"""Pipelined, resumable downloader + filter for HuggingFaceFW/finepdfs-edu (ita_Latn).

Overlaps downloading shard i+1 with filtering shard i so filtering is hidden behind
network I/O. Saves one zstd-compressed Parquet + JSON report per shard under
artifacts/mid-training/finepdfs/filtered_docling_edu15/ (resumable if interrupted),
and deletes newly downloaded raw shards after each filtered shard is committed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from download_finepdfs_sample import (
    DEFAULT_OUTPUT_DIR as DEFAULT_RAW_DIR,
    DEFAULT_REPO_ID,
    DEFAULT_SUBDIR,
    _load_hf_token,
    download_shard,
    list_remote_shards,
)
from filter_finepdfs import (
    DEFAULT_TOKENIZER,
    FilterConfig,
    PROJECT_ROOT,
    check_metadata,
    measure_prose,
    normalize_pdf_text,
    repeated_line_ratio,
    repeated_ngram_ratio,
    strip_repeated_page_edges,
)

DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "artifacts" / "mid-training" / "finepdfs" / "filtered_docling_edu15"
)

READ_COLS = [
    "id",
    "url",
    "text",
    "token_count",
    "extractor",
    "is_truncated",
    "full_doc_lid",
    "full_doc_lid_score",
    "page_average_lid",
    "page_average_lid_score",
    "fw_edu_scores",
    "minhash_cluster_size",
    "duplicate_count",
    "page_ends",
]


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
                ("extractor", pa.string()),
                ("text", pa.string()),
                ("text_bytes", pa.int64()),
                ("source_token_count", pa.int64()),
                ("sp_token_count", pa.int64()),
                ("edu_mean", pa.float64()),
                ("edu_min", pa.float64()),
                ("full_doc_lid_score", pa.float64()),
                ("page_average_lid_score", pa.float64()),
                ("complete_prose_share", pa.float64()),
                ("table_character_share", pa.float64()),
                ("repeated_line_ratio", pa.float64()),
                ("repeated_ngram_ratio", pa.float64()),
                ("stripped_edge_lines", pa.int64()),
            ]
        )
        table = pa.Table.from_pylist([], schema=schema)
    pq.write_table(table, tmp, compression="zstd")
    pq.ParquetFile(tmp)  # Verify readable footer before publishing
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


def filter_one_shard(
    raw_path: Path,
    out_parquet: Path,
    out_report: Path,
    cfg: FilterConfig,
    sp: Any | None,
) -> dict[str, Any]:
    """Filter one raw FinePDFs shard and atomically publish filtered Parquet + report."""
    t0 = time.perf_counter()
    pf = pq.ParquetFile(raw_path)
    available = [c for c in READ_COLS if c in pf.schema_arrow.names]

    total_rows = 0
    total_raw_tokens = 0
    meta_passed_rows = 0
    prose_passed_rows = 0
    rejections: Counter[str] = Counter()
    prose_subreasons: Counter[str] = Counter()
    headers_stripped_docs = 0
    headers_stripped_lines = 0
    accepted: list[dict[str, Any]] = []

    for batch in pf.iter_batches(batch_size=1024, columns=available):
        for row in batch.to_pylist():
            total_rows += 1
            raw_tok = int(row.get("token_count") or 0)
            total_raw_tokens += raw_tok

            passed_meta, reason, edu_mean, edu_min = check_metadata(row, cfg)
            if not passed_meta:
                assert reason is not None
                rejections[f"meta:{reason}"] += 1
                continue
            meta_passed_rows += 1

            text = row.get("text") or ""
            stripped_lines = 0
            if cfg.strip_page_headers:
                text, stripped_lines = strip_repeated_page_edges(text, row.get("page_ends"))
                if stripped_lines:
                    headers_stripped_docs += 1
                    headers_stripped_lines += stripped_lines
            if cfg.normalize_pdf_text:
                text = normalize_pdf_text(text)

            prose_share = 1.0
            table_share = 0.0
            if cfg.use_prose_filter:
                prose = measure_prose(text)
                prose_share = float(prose["signals"]["complete_prose_share"])
                table_share = float(prose["signals"]["table_character_share"])
                if not prose["passes"]:
                    rejections["text:prose_quality"] += 1
                    for sub in prose["reasons"]:
                        prose_subreasons[sub] += 1
                    continue
            prose_passed_rows += 1

            rep_line = repeated_line_ratio(text)
            if rep_line > cfg.max_repeated_line_ratio:
                rejections["text:repeated_lines"] += 1
                continue

            rep_ngram = repeated_ngram_ratio(text, n=cfg.ngram_size)
            if rep_ngram > cfg.max_repeated_ngram_ratio:
                rejections["text:repeated_ngrams"] += 1
                continue

            sp_tokens = (len(sp.encode(text, out_type=int)) + 2) if sp is not None else raw_tok
            accepted.append(
                {
                    "id": str(row.get("id") or ""),
                    "url": str(row.get("url") or ""),
                    "extractor": str(row.get("extractor") or ""),
                    "text": text,
                    "text_bytes": len(text.encode("utf-8")),
                    "source_token_count": raw_tok,
                    "sp_token_count": int(sp_tokens),
                    "edu_mean": round(edu_mean, 4),
                    "edu_min": round(edu_min, 4),
                    "full_doc_lid_score": float(row.get("full_doc_lid_score") or 0.0),
                    "page_average_lid_score": float(row.get("page_average_lid_score") or 0.0),
                    "complete_prose_share": round(prose_share, 4),
                    "table_character_share": round(table_share, 4),
                    "repeated_line_ratio": round(rep_line, 4),
                    "repeated_ngram_ratio": round(rep_ngram, 4),
                    "stripped_edge_lines": int(stripped_lines),
                }
            )

    _atomic_write_parquet(out_parquet, accepted)
    elapsed = time.perf_counter() - t0

    sp_arr = np.array([r["sp_token_count"] for r in accepted], dtype=np.int64)
    byte_arr = np.array([r["text_bytes"] for r in accepted], dtype=np.int64)
    src_arr = np.array([r["source_token_count"] for r in accepted], dtype=np.int64)

    shard_report: dict[str, Any] = {
        "shard": raw_path.name,
        "raw_docs": total_rows,
        "raw_source_tokens": total_raw_tokens,
        "meta_passed_docs": meta_passed_rows,
        "prose_passed_docs": prose_passed_rows,
        "accepted_docs": len(accepted),
        "accepted_source_tokens": int(src_arr.sum()) if len(accepted) else 0,
        "accepted_sp_tokens": int(sp_arr.sum()) if len(accepted) else 0,
        "accepted_text_bytes": int(byte_arr.sum()) if len(accepted) else 0,
        "output_parquet_bytes": out_parquet.stat().st_size,
        "ge_1024_docs": int((sp_arr >= 1024).sum()) if len(accepted) else 0,
        "ge_1024_tokens": int(sp_arr[sp_arr >= 1024].sum()) if len(accepted) else 0,
        "ge_2048_docs": int((sp_arr >= 2048).sum()) if len(accepted) else 0,
        "ge_2048_tokens": int(sp_arr[sp_arr >= 2048].sum()) if len(accepted) else 0,
        "ge_4096_docs": int((sp_arr >= 4096).sum()) if len(accepted) else 0,
        "ge_4096_tokens": int(sp_arr[sp_arr >= 4096].sum()) if len(accepted) else 0,
        "headers_stripped_docs": headers_stripped_docs,
        "headers_stripped_lines": headers_stripped_lines,
        "rejections": dict(rejections),
        "prose_subreasons": dict(prose_subreasons),
        "filter_seconds": round(elapsed, 2),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(out_report, json.dumps(shard_report, indent=2) + "\n")
    return shard_report


def write_summary(
    output_dir: Path,
    *,
    repo_id: str,
    subdir: str,
    pinned_sha: str,
    total_target_shards: int,
    cfg: FilterConfig,
    tokenizer_path: Path | None,
    shard_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    raw_docs = sum(r["raw_docs"] for r in shard_reports)
    raw_src_tokens = sum(r["raw_source_tokens"] for r in shard_reports)
    acc_docs = sum(r["accepted_docs"] for r in shard_reports)
    acc_sp_tokens = sum(r["accepted_sp_tokens"] for r in shard_reports)
    acc_bytes = sum(r["accepted_text_bytes"] for r in shard_reports)
    out_bytes = sum(r["output_parquet_bytes"] for r in shard_reports)
    ge1k_toks = sum(r["ge_1024_tokens"] for r in shard_reports)
    ge2k_toks = sum(r["ge_2048_tokens"] for r in shard_reports)
    ge4k_toks = sum(r["ge_4096_tokens"] for r in shard_reports)

    rejections: Counter[str] = Counter()
    prose_sub: Counter[str] = Counter()
    for r in shard_reports:
        rejections.update(r["rejections"])
        prose_sub.update(r["prose_subreasons"])

    summary = {
        "repo_id": repo_id,
        "subdir": subdir,
        "pinned_sha": pinned_sha,
        "tokenizer": str(tokenizer_path) if tokenizer_path is not None else None,
        "config": asdict(cfg),
        "completed_shards": len(shard_reports),
        "total_target_shards": total_target_shards,
        "totals": {
            "raw_docs": raw_docs,
            "raw_source_tokens": raw_src_tokens,
            "accepted_docs": acc_docs,
            "doc_retention_pct": round(100.0 * acc_docs / raw_docs, 3) if raw_docs else 0.0,
            "accepted_sp_tokens": acc_sp_tokens,
            "accepted_text_bytes": acc_bytes,
            "output_parquet_bytes": out_bytes,
            "bytes_per_sp_token": round(acc_bytes / acc_sp_tokens, 3) if acc_sp_tokens else 0.0,
            "ge_1024_tokens": ge1k_toks,
            "ge_2048_tokens": ge2k_toks,
            "ge_4096_tokens": ge4k_toks,
        },
        "rejections": dict(rejections.most_common()),
        "prose_subreasons": dict(prose_sub.most_common()),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_write_text(output_dir / "summary.json", json.dumps(summary, indent=2) + "\n")

    t = summary["totals"]
    lines = [
        "# FinePDFs-Edu (`ita_Latn`) Filtered Subset Summary",
        "",
        f"- **Source:** `{repo_id}/{subdir}` @ `{pinned_sha[:12]}`",
        f"- **Progress:** {len(shard_reports)} / {total_target_shards} shards",
        f"- **Accepted docs:** {t['accepted_docs']:,} / {t['raw_docs']:,} ({t['doc_retention_pct']}%)",
        f"- **Accepted `production_16k` tokens:** **{t['accepted_sp_tokens']:,}** ({t['accepted_sp_tokens']/1e6:.2f}M)",
        f"- **Pure UTF-8 text:** {t['accepted_text_bytes']/1e6:.1f} MB ({t['bytes_per_sp_token']} B/tok)",
        f"- **Filtered Parquet size:** {t['output_parquet_bytes']/1e6:.1f} MB",
        f"- **Long-doc tokens:** `>=1024`: **{ge1k_toks/1e6:.2f}M** | `>=2048`: **{ge2k_toks/1e6:.2f}M** | `>=4096`: **{ge4k_toks/1e6:.2f}M**",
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
    parser.add_argument("--no-tokenizer", action="store_true")
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="optional comma-separated shard indices to process (default: all remote shards)",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="keep newly downloaded raw shards instead of deleting them after filtering",
    )
    parser.add_argument(
        "--delete-existing-raw",
        action="store_true",
        help="also delete raw shards that were already present before this run",
    )
    parser.add_argument(
        "--prefetch-shards",
        type=int,
        default=1,
        help="max downloaded raw shards queued ahead of the filter worker (default: 1)",
    )
    parser.add_argument("--force", action="store_true", help="re-filter already completed shards")

    # Filter hyperparameters (defaults = docling_edu15_1k_16k + PDF text normalization).
    parser.add_argument("--allow-truncated", action="store_true")
    parser.add_argument("--extractors", type=str, default="docling")
    parser.add_argument("--min-full-lid", type=float, default=0.95)
    parser.add_argument("--min-page-lid", type=float, default=0.90)
    parser.add_argument("--max-minhash-cluster", type=int, default=1)
    parser.add_argument("--min-edu-score", type=float, default=1.5)
    parser.add_argument("--min-edu-chunk-score", type=float, default=1.0)
    parser.add_argument("--min-tokens", type=int, default=1000)
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--no-normalize-pdf-text", action="store_true")
    parser.add_argument("--no-strip-page-headers", action="store_true")
    parser.add_argument("--no-prose-filter", action="store_true")
    parser.add_argument("--max-repeated-line-ratio", type=float, default=0.15)
    parser.add_argument("--max-repeated-ngram-ratio", type=float, default=0.08)
    parser.add_argument("--ngram-size", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    raw_dir = args.raw_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    shards_out = output_dir / "shards"
    reports_out = output_dir / "reports"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shards_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)

    extractors = (
        ()
        if args.extractors.strip().lower() == "all"
        else tuple(x.strip() for x in args.extractors.split(",") if x.strip())
    )
    cfg = FilterConfig(
        allow_truncated=args.allow_truncated,
        extractors=extractors,
        min_full_lid=args.min_full_lid,
        min_page_lid=args.min_page_lid,
        max_minhash_cluster=args.max_minhash_cluster,
        min_edu_score=args.min_edu_score,
        min_edu_chunk_score=args.min_edu_chunk_score,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        normalize_pdf_text=not args.no_normalize_pdf_text,
        strip_page_headers=not args.no_strip_page_headers,
        use_prose_filter=not args.no_prose_filter,
        max_repeated_line_ratio=args.max_repeated_line_ratio,
        max_repeated_ngram_ratio=args.max_repeated_ngram_ratio,
        ngram_size=args.ngram_size,
    )

    tok_path = None if args.no_tokenizer else args.tokenizer.expanduser().resolve()
    sp = None
    if tok_path is not None:
        if not tok_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {tok_path}")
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
        f"FinePDFs pipeline @ {pinned_sha[:12]}: {len(target_shards)} target shard(s), "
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

            rep = filter_one_shard(local_path, out_pq, out_rep, cfg, sp)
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

            should_delete = (not args.keep_raw) and (
                (not was_preexisting) or args.delete_existing_raw
            )
            if should_delete and local_path.is_file():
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
        f"({tot['accepted_text_bytes']/1e6:.1f} MB text, "
        f"{tot['output_parquet_bytes']/1e6:.1f} MB parquet)\n"
        f"Shards:  {shards_out}\nSummary: {output_dir / 'summary.md'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
