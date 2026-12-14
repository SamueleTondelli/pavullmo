"""Filter and audit local HuggingFaceFW/finepdfs-edu (ita_Latn) Parquet shards.

Applies fast precomputed metadata filters, optional page-boundary header/footer
stripping, prose quality heuristics (reusing src/dataset/prose_quality.py), and
line/n-gram repetition checks. Writes a filtered Parquet, detailed report.json /
report.md (with full-corpus projections), and samples.md for manual inspection.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "src" / "dataset"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))

from prose_quality import measure_prose  # noqa: E402

DEFAULT_INPUT_DIR = PROJECT_ROOT / "artifacts" / "mid-training" / "finepdfs" / "raw"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "mid-training" / "finepdfs" / "experiments"
DEFAULT_TOKENIZER = PROJECT_ROOT / "artifacts" / "tokenizers" / "production_16k" / "tokenizer.model"

# Exact HF metadata total rows for HuggingFaceFW/finepdfs-edu (ita_Latn, train).
FULL_CORPUS_ROWS = 1_868_040

WORD_RE = re.compile(r"\w+", re.UNICODE)
PAGE_NUM_RE = re.compile(r"^(?:pag(?:ina|\.)?\s*)?\d+(?:\s*/\s*\d+)?$", re.IGNORECASE)
SOFT_HYPHEN_RE = re.compile(r"\u00ad\s*")
LIGATURE_TRANS = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
    }
)


def normalize_pdf_text(text: str) -> str:
    """Fix common PDF extraction artifacts (soft-hyphen splits, ligatures, NBSP)."""
    text = SOFT_HYPHEN_RE.sub("", text)
    return text.translate(LIGATURE_TRANS)


@dataclass(frozen=True)
class FilterConfig:
    allow_truncated: bool = False
    extractors: tuple[str, ...] = ("docling",)
    min_full_lid: float = 0.95
    min_page_lid: float = 0.90
    max_minhash_cluster: int = 1
    min_edu_score: float = 2.0
    min_edu_chunk_score: float = 1.0
    min_tokens: int = 1000
    max_tokens: int = 16000
    normalize_pdf_text: bool = True
    strip_page_headers: bool = True
    use_prose_filter: bool = True
    max_repeated_line_ratio: float = 0.15
    max_repeated_ngram_ratio: float = 0.08
    ngram_size: int = 8


def _edu_score_stats(raw: Any) -> tuple[float, float] | None:
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val, val
    if isinstance(raw, list) and raw:
        vals = [float(x) for x in raw if x is not None]
        if vals:
            return sum(vals) / len(vals), min(vals)
    return None


def repeated_line_ratio(text: str) -> float:
    lines = [" ".join(line.casefold().split()) for line in text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return 0.0
    return (len(lines) - len(set(lines))) / len(lines)


def repeated_ngram_ratio(text: str, n: int = 8) -> float:
    words = WORD_RE.findall(text.casefold())
    if len(words) < n:
        return 0.0
    total = len(words) - n + 1
    ngrams = [tuple(words[i : i + n]) for i in range(total)]
    return (total - len(set(ngrams))) / total


def strip_repeated_page_edges(
    text: str,
    page_ends: list[int] | None,
    *,
    min_pages: int = 3,
    min_repeats: int = 3,
) -> tuple[str, int]:
    """Strip exact repeated header/footer lines across PDF pages using page_ends."""
    if not page_ends or len(page_ends) < min_pages:
        return text, 0

    pages: list[str] = []
    start = 0
    text_len = len(text)
    for end in page_ends:
        if not isinstance(end, int) or end <= start or end > text_len:
            return text, 0
        pages.append(text[start:end])
        start = end
    if start < text_len:
        pages.append(text[start:])
    if len(pages) < min_pages:
        return text, 0

    first_counts: Counter[str] = Counter()
    last_counts: Counter[str] = Counter()
    page_lines: list[list[str]] = []
    for page in pages:
        lines = page.splitlines()
        page_lines.append(lines)
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if non_empty:
            first_counts[non_empty[0]] += 1
            if len(non_empty) > 1:
                last_counts[non_empty[-1]] += 1

    repeated_first = {
        line for line, count in first_counts.items() if count >= min_repeats and len(line) <= 160
    }
    repeated_last = {
        line for line, count in last_counts.items() if count >= min_repeats and len(line) <= 160
    }

    removed = 0
    cleaned_pages: list[str] = []
    for lines in page_lines:
        # Find first and last non-empty line indices.
        non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
        drop: set[int] = set()
        if non_empty_idx:
            first_i = non_empty_idx[0]
            first_s = lines[first_i].strip()
            if first_s in repeated_first or PAGE_NUM_RE.match(first_s):
                drop.add(first_i)
            last_i = non_empty_idx[-1]
            last_s = lines[last_i].strip()
            if last_i != first_i and (last_s in repeated_last or PAGE_NUM_RE.match(last_s)):
                drop.add(last_i)
        if drop:
            removed += len(drop)
            kept = [ln for i, ln in enumerate(lines) if i not in drop]
            cleaned_pages.append("\n".join(kept))
        else:
            cleaned_pages.append("\n".join(lines))

    if removed == 0:
        return text, 0
    return "\n\n".join(p.strip() for p in cleaned_pages if p.strip()), removed


def check_metadata(row: dict[str, Any], cfg: FilterConfig) -> tuple[bool, str | None, float, float]:
    """Return (passed, rejection_reason, edu_mean, edu_min)."""
    edu = _edu_score_stats(row.get("fw_edu_scores"))
    edu_mean, edu_min = edu if edu is not None else (0.0, 0.0)

    if not cfg.allow_truncated and bool(row.get("is_truncated")):
        return False, "truncated", edu_mean, edu_min

    extractor = str(row.get("extractor") or "")
    if cfg.extractors and extractor not in cfg.extractors:
        return False, f"extractor:{extractor or 'unknown'}", edu_mean, edu_min

    if (
        row.get("full_doc_lid") != "ita_Latn"
        or float(row.get("full_doc_lid_score") or 0.0) < cfg.min_full_lid
    ):
        return False, "full_doc_lid", edu_mean, edu_min

    if (
        row.get("page_average_lid") != "ita_Latn"
        or float(row.get("page_average_lid_score") or 0.0) < cfg.min_page_lid
    ):
        return False, "page_average_lid", edu_mean, edu_min

    if cfg.max_minhash_cluster > 0:
        cluster = int(row.get("minhash_cluster_size") or 1)
        if cluster > cfg.max_minhash_cluster:
            return False, "minhash_duplicate", edu_mean, edu_min

    tok_count = int(row.get("token_count") or 0)
    if tok_count < cfg.min_tokens:
        return False, "too_short", edu_mean, edu_min
    if cfg.max_tokens > 0 and tok_count > cfg.max_tokens:
        return False, "too_long", edu_mean, edu_min

    if edu is None or edu_mean < cfg.min_edu_score:
        return False, "edu_mean_low", edu_mean, edu_min
    if cfg.min_edu_chunk_score > 0 and edu_min < cfg.min_edu_chunk_score:
        return False, "edu_min_chunk_low", edu_mean, edu_min

    return True, None, edu_mean, edu_min


def _token_bucket_summary(token_counts: np.ndarray, scale: float) -> list[dict[str, Any]]:
    edges = [0, 512, 1024, 2048, 4096, 8192, 16384, 10**9]
    labels = ["<512", "512-1024", "1024-2048", "2048-4096", "4096-8192", "8192-16384", ">16384"]
    total_toks = float(token_counts.sum()) or 1.0
    total_docs = len(token_counts) or 1
    result = []
    for lo, hi, label in zip(edges[:-1], edges[1:], labels):
        mask = (token_counts >= lo) & (token_counts < hi)
        toks = float(token_counts[mask].sum())
        result.append(
            {
                "bucket": label,
                "docs": int(mask.sum()),
                "doc_pct": round(100.0 * float(mask.sum()) / total_docs, 2),
                "tokens": int(toks),
                "token_pct": round(100.0 * toks / total_toks, 2),
                "projected_full_tokens_m": round(toks * scale / 1e6, 1),
            }
        )
    return result


def run_experiment(
    input_files: list[Path],
    output_dir: Path,
    cfg: FilterConfig,
    *,
    tokenizer_path: Path | None = None,
    max_rows: int | None = None,
    sample_seed: int = 42,
    write_parquet: bool = True,
) -> dict[str, Any]:
    sp = None
    if tokenizer_path is not None and tokenizer_path.is_file():
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    read_cols = [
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

    total_rows = 0
    total_raw_tokens = 0
    meta_passed_rows = 0
    meta_passed_tokens = 0
    prose_passed_rows = 0
    prose_passed_tokens = 0

    rejections: Counter[str] = Counter()
    prose_subreasons: Counter[str] = Counter()
    headers_stripped_docs = 0
    headers_stripped_lines = 0

    accepted_records: list[dict[str, Any]] = []
    rejected_examples: dict[str, list[dict[str, Any]]] = {}

    for shard_path in input_files:
        pf = pq.ParquetFile(shard_path)
        available = [c for c in read_cols if c in pf.schema_arrow.names]
        for batch in pf.iter_batches(batch_size=1024, columns=available):
            for row in batch.to_pylist():
                if max_rows is not None and total_rows >= max_rows:
                    break
                total_rows += 1
                raw_tok = int(row.get("token_count") or 0)
                total_raw_tokens += raw_tok

                passed_meta, reason, edu_mean, edu_min = check_metadata(row, cfg)
                if not passed_meta:
                    assert reason is not None
                    rejections[f"meta:{reason}"] += 1
                    continue

                meta_passed_rows += 1
                meta_passed_tokens += raw_tok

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
                        for r in prose["reasons"]:
                            prose_subreasons[r] += 1
                        bucket = rejected_examples.setdefault("prose_quality", [])
                        if len(bucket) < 5:
                            bucket.append(
                                {
                                    "id": row.get("id"),
                                    "url": row.get("url"),
                                    "edu_mean": round(edu_mean, 3),
                                    "reasons": prose["reasons"],
                                    "snippet": text[:600],
                                }
                            )
                        continue

                prose_passed_rows += 1
                prose_passed_tokens += raw_tok

                rep_line = repeated_line_ratio(text)
                if rep_line > cfg.max_repeated_line_ratio:
                    rejections["text:repeated_lines"] += 1
                    bucket = rejected_examples.setdefault("repeated_lines", [])
                    if len(bucket) < 5:
                        bucket.append(
                            {
                                "id": row.get("id"),
                                "url": row.get("url"),
                                "edu_mean": round(edu_mean, 3),
                                "rep_line": round(rep_line, 3),
                                "snippet": text[:600],
                            }
                        )
                    continue

                rep_ngram = repeated_ngram_ratio(text, n=cfg.ngram_size)
                if rep_ngram > cfg.max_repeated_ngram_ratio:
                    rejections["text:repeated_ngrams"] += 1
                    bucket = rejected_examples.setdefault("repeated_ngrams", [])
                    if len(bucket) < 5:
                        bucket.append(
                            {
                                "id": row.get("id"),
                                "url": row.get("url"),
                                "edu_mean": round(edu_mean, 3),
                                "rep_ngram": round(rep_ngram, 3),
                                "snippet": text[:600],
                            }
                        )
                    continue

                sp_tokens = (len(sp.encode(text, out_type=int)) + 2) if sp is not None else raw_tok
                accepted_records.append(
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
            if max_rows is not None and total_rows >= max_rows:
                break

    output_dir.mkdir(parents=True, exist_ok=True)
    if write_parquet and accepted_records:
        table = pa.Table.from_pylist(accepted_records)
        pq.write_table(table, output_dir / "filtered.parquet", compression="zstd")

    scale = FULL_CORPUS_ROWS / total_rows if total_rows else 0.0
    accepted_count = len(accepted_records)
    sp_arr = np.array([r["sp_token_count"] for r in accepted_records], dtype=np.int64)
    src_arr = np.array([r["source_token_count"] for r in accepted_records], dtype=np.int64)
    byte_arr = np.array([r["text_bytes"] for r in accepted_records], dtype=np.int64)
    edu_arr = np.array([r["edu_mean"] for r in accepted_records], dtype=np.float64)

    accepted_sp_tokens = int(sp_arr.sum()) if accepted_count else 0
    accepted_src_tokens = int(src_arr.sum()) if accepted_count else 0
    accepted_bytes = int(byte_arr.sum()) if accepted_count else 0

    report: dict[str, Any] = {
        "config": asdict(cfg),
        "inputs": [str(p) for p in input_files],
        "tokenizer": str(tokenizer_path) if sp is not None else None,
        "waterfall": {
            "raw_docs": total_rows,
            "raw_source_tokens": total_raw_tokens,
            "meta_passed_docs": meta_passed_rows,
            "meta_passed_source_tokens": meta_passed_tokens,
            "prose_passed_docs": prose_passed_rows,
            "prose_passed_source_tokens": prose_passed_tokens,
            "accepted_docs": accepted_count,
            "accepted_source_tokens": accepted_src_tokens,
            "accepted_sp_tokens": accepted_sp_tokens,
            "accepted_text_bytes": accepted_bytes,
            "doc_retention_pct": round(100.0 * accepted_count / total_rows, 3) if total_rows else 0.0,
            "token_retention_pct": (
                round(100.0 * accepted_src_tokens / total_raw_tokens, 3)
                if total_raw_tokens
                else 0.0
            ),
        },
        "full_corpus_projection": {
            "assumed_full_rows": FULL_CORPUS_ROWS,
            "scale_factor": round(scale, 3),
            "projected_accepted_docs": int(round(accepted_count * scale)),
            "projected_accepted_sp_tokens": int(round(accepted_sp_tokens * scale)),
            "projected_accepted_sp_tokens_m": round(accepted_sp_tokens * scale / 1e6, 1),
            "projected_accepted_text_gb": round(accepted_bytes * scale / 1e9, 3),
        },
        "header_stripping": {
            "docs_modified": headers_stripped_docs,
            "lines_removed": headers_stripped_lines,
        },
        "rejections": dict(rejections.most_common()),
        "prose_subreasons": dict(prose_subreasons.most_common()),
    }

    if accepted_count:
        pcts = [10, 25, 50, 75, 90, 95, 99]
        report["accepted_stats"] = {
            "bytes_per_sp_token": round(accepted_bytes / accepted_sp_tokens, 3),
            "sp_token_mean": round(float(sp_arr.mean()), 1),
            "sp_token_percentiles": {str(p): int(np.percentile(sp_arr, p)) for p in pcts},
            "edu_mean_percentiles": {str(p): round(float(np.percentile(edu_arr, p)), 3) for p in pcts},
            "sp_token_buckets": _token_bucket_summary(sp_arr, scale),
            "cumulative_ge_tokens": {
                str(thr): {
                    "docs": int((sp_arr >= thr).sum()),
                    "doc_pct": round(100.0 * float((sp_arr >= thr).mean()), 2),
                    "token_pct": round(100.0 * float(sp_arr[sp_arr >= thr].sum()) / accepted_sp_tokens, 2),
                    "projected_full_tokens_m": round(float(sp_arr[sp_arr >= thr].sum()) * scale / 1e6, 1),
                }
                for thr in (1024, 2048, 4096)
            },
        }

    (output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_markdown_report(output_dir / "report.md", report)
    _write_samples_md(
        output_dir / "samples.md",
        accepted_records,
        rejected_examples,
        seed=sample_seed,
    )
    return report


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    wf = report["waterfall"]
    proj = report["full_corpus_projection"]
    lines = [
        "# FinePDFs-Edu (`ita_Latn`) Filtering Experiment",
        "",
        "## Waterfall",
        "",
        "| Stage | Docs | Source Tokens |",
        "|---|---:|---:|",
        f"| Raw input | {wf['raw_docs']:,} | {wf['raw_source_tokens']:,} |",
        f"| After metadata filters | {wf['meta_passed_docs']:,} | {wf['meta_passed_source_tokens']:,} |",
        f"| After prose quality | {wf['prose_passed_docs']:,} | {wf['prose_passed_source_tokens']:,} |",
        f"| **Accepted (after repetition)** | **{wf['accepted_docs']:,}** | **{wf['accepted_source_tokens']:,}** |",
        "",
        f"- **Doc retention:** {wf['doc_retention_pct']}% | **Token retention:** {wf['token_retention_pct']}%",
        f"- **Accepted `production_16k` tokens (sample):** {wf['accepted_sp_tokens']:,} ({wf['accepted_text_bytes']/1e6:.1f} MB)",
        f"- **Projected full corpus (`1.87M` rows):** ~**{proj['projected_accepted_docs']:,} docs**, "
        f"~**{proj['projected_accepted_sp_tokens_m']:,.1f}M tokens** (~{proj['projected_accepted_text_gb']:.2f} GB text)",
        "",
        "## Rejection Counts",
        "",
        "| Reason | Docs |",
        "|---|---:|",
    ]
    for reason, count in report["rejections"].items():
        lines.append(f"| `{reason}` | {count:,} |")

    if report.get("prose_subreasons"):
        lines += ["", "### Prose filter sub-reasons", "", "| Sub-reason | Docs |", "|---|---:|"]
        for reason, count in report["prose_subreasons"].items():
            lines.append(f"| `{reason}` | {count:,} |")

    stats = report.get("accepted_stats")
    if stats:
        lines += [
            "",
            "## Accepted Token Distribution (`production_16k`)",
            "",
            f"- Mean: **{stats['sp_token_mean']}** toks | Bytes/tok: **{stats['bytes_per_sp_token']}**",
            f"- Percentiles: `{stats['sp_token_percentiles']}`",
            "",
            "| Bucket | Docs | Doc % | Token % | Projected Full Tokens |",
            "|---|---:|---:|---:|---:|",
        ]
        for b in stats["sp_token_buckets"]:
            lines.append(
                f"| `{b['bucket']}` | {b['docs']:,} | {b['doc_pct']}% | {b['token_pct']}% | ~{b['projected_full_tokens_m']:.1f}M |"
            )
        lines += ["", "### Cumulative `>=` threshold", ""]
        for thr, info in stats["cumulative_ge_tokens"].items():
            lines.append(
                f"- **`>= {thr}` toks:** {info['doc_pct']}% docs | {info['token_pct']}% tokens | ~**{info['projected_full_tokens_m']:.1f}M** full-corpus tokens"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_samples_md(
    path: Path,
    accepted: list[dict[str, Any]],
    rejected: dict[str, list[dict[str, Any]]],
    *,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    lines = ["# FinePDFs Filtering Samples for Manual Inspection", ""]

    if accepted:
        by_edu = sorted(accepted, key=lambda r: r["edu_mean"], reverse=True)
        picks: list[tuple[str, dict[str, Any]]] = []
        picks.append(("Highest edu_mean", by_edu[0]))
        picks.append(("Median edu_mean", by_edu[len(by_edu) // 2]))
        picks.append(("Lowest accepted edu_mean", by_edu[-1]))
        rand_pool = rng.sample(accepted, min(5, len(accepted)))
        for i, rec in enumerate(rand_pool, start=1):
            picks.append((f"Random accepted #{i}", rec))

        lines += ["## Accepted Samples", ""]
        for title, rec in picks:
            text = rec["text"]
            head = text[:800].replace("\n", "\n> ")
            tail = text[-400:].replace("\n", "\n> ") if len(text) > 1200 else ""
            lines += [
                f"### {title}",
                f"- **URL:** `{rec['url']}`",
                f"- **Stats:** `sp_tokens={rec['sp_token_count']}`, `edu_mean={rec['edu_mean']}`, "
                f"`edu_min={rec['edu_min']}`, `prose={rec['complete_prose_share']}`, "
                f"`rep_line={rec['repeated_line_ratio']}`, `rep_8gram={rec['repeated_ngram_ratio']}`, "
                f"`stripped_edge_lines={rec['stripped_edge_lines']}`",
                "",
                "**Start:**",
                f"> {head}",
                "",
            ]
            if tail:
                lines += ["**End:**", f"> {tail}", ""]

    if rejected:
        lines += ["## Sample Text-Stage Rejections", ""]
        for reason, items in rejected.items():
            lines += [f"### Rejected: `{reason}`", ""]
            for idx, item in enumerate(items[:3], start=1):
                snippet = item["snippet"].replace("\n", "\n> ")
                meta = {k: v for k, v in item.items() if k != "snippet"}
                lines += [f"#### {reason} #{idx} (`{meta}`)", "", f"> {snippet}", ""]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--no-tokenizer", action="store_true")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--no-parquet", action="store_true")

    parser.add_argument("--allow-truncated", action="store_true")
    parser.add_argument(
        "--extractors",
        type=str,
        default="docling",
        help="comma-separated allowed extractors, or 'all' (default: docling)",
    )
    parser.add_argument("--min-full-lid", type=float, default=0.95)
    parser.add_argument("--min-page-lid", type=float, default=0.90)
    parser.add_argument("--max-minhash-cluster", type=int, default=1)
    parser.add_argument("--min-edu-score", type=float, default=2.0)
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
    input_dir = args.input_dir.expanduser().resolve()
    input_files = sorted(p for p in input_dir.glob("*.parquet") if p.is_file())
    if not input_files:
        raise FileNotFoundError(f"No .parquet shards found in {input_dir}")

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

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else (DEFAULT_OUTPUT_ROOT / args.run_name).resolve()
    )
    tok_path = None if args.no_tokenizer else args.tokenizer.expanduser().resolve()
    report = run_experiment(
        input_files,
        output_dir,
        cfg,
        tokenizer_path=tok_path,
        max_rows=args.max_rows,
        write_parquet=not args.no_parquet,
    )
    wf = report["waterfall"]
    proj = report["full_corpus_projection"]
    print(
        f"[{args.run_name}] {wf['accepted_docs']:,}/{wf['raw_docs']:,} docs "
        f"({wf['doc_retention_pct']}%), {wf['accepted_sp_tokens']:,} sp tokens -> "
        f"projected full corpus: ~{proj['projected_accepted_sp_tokens_m']:.1f}M tokens "
        f"({proj['projected_accepted_docs']:,} docs)"
    )
    print(f"Report:  {output_dir / 'report.md'}")
    print(f"Samples: {output_dir / 'samples.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
