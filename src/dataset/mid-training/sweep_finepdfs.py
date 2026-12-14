"""Run a fast threshold sweep on local FinePDFs-Edu shards and compare projections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from filter_finepdfs import (
    DEFAULT_INPUT_DIR,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_TOKENIZER,
    FilterConfig,
    run_experiment,
)

PRESETS: dict[str, FilterConfig] = {
    "docling_edu20_1k_16k": FilterConfig(
        extractors=("docling",),
        min_edu_score=2.0,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
    "docling_edu25_1k_16k": FilterConfig(
        extractors=("docling",),
        min_edu_score=2.5,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
    "docling_edu20_2k_16k": FilterConfig(
        extractors=("docling",),
        min_edu_score=2.0,
        min_edu_chunk_score=1.0,
        min_tokens=2000,
        max_tokens=16000,
    ),
    "docling_edu15_1k_16k": FilterConfig(
        extractors=("docling",),
        min_edu_score=1.5,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
    "all_ext_edu20_1k_16k": FilterConfig(
        extractors=("docling", "rolmOCR"),
        min_edu_score=2.0,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
    "all_ext_edu25_1k_16k": FilterConfig(
        extractors=("docling", "rolmOCR"),
        min_edu_score=2.5,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
    "docling_edu20_no_prose": FilterConfig(
        extractors=("docling",),
        min_edu_score=2.0,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
        use_prose_filter=False,
    ),
    "docling_edu20_allow_trunc": FilterConfig(
        allow_truncated=True,
        extractors=("docling",),
        min_edu_score=2.0,
        min_edu_chunk_score=1.0,
        min_tokens=1000,
        max_tokens=16000,
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT / "sweep")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--max-rows", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_dir = args.input_dir.expanduser().resolve()
    input_files = sorted(p for p in input_dir.glob("*.parquet") if p.is_file())
    if not input_files:
        raise FileNotFoundError(f"No .parquet shards found in {input_dir}")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.tokenizer.expanduser().resolve()

    summary: list[dict[str, Any]] = []
    for name, cfg in PRESETS.items():
        report = run_experiment(
            input_files,
            output_dir / name,
            cfg,
            tokenizer_path=tok_path,
            max_rows=args.max_rows,
            write_parquet=False,
        )
        wf = report["waterfall"]
        proj = report["full_corpus_projection"]
        cum = report.get("accepted_stats", {}).get("cumulative_ge_tokens", {})
        row = {
            "preset": name,
            "accepted_docs": wf["accepted_docs"],
            "doc_pct": wf["doc_retention_pct"],
            "proj_docs": proj["projected_accepted_docs"],
            "proj_tokens_m": proj["projected_accepted_sp_tokens_m"],
            "proj_ge2048_m": cum.get("2048", {}).get("projected_full_tokens_m", 0.0),
            "proj_ge4096_m": cum.get("4096", {}).get("projected_full_tokens_m", 0.0),
            "mean_sp_tokens": report.get("accepted_stats", {}).get("sp_token_mean", 0.0),
        }
        summary.append(row)
        print(
            f"{name:28s} | docs={row['accepted_docs']:5d} ({row['doc_pct']:4.2f}%) "
            f"| proj={row['proj_tokens_m']:6.1f}M toks "
            f"(>=2k: {row['proj_ge2048_m']:5.1f}M, >=4k: {row['proj_ge4096_m']:5.1f}M)"
        )

    (output_dir / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# FinePDFs-Edu (`ita_Latn`) Filter Sweep",
        "",
        "| Preset | Sample Accepted Docs | Doc % | Mean Toks | Proj. Full Tokens | Proj. `>=2048` Toks | Proj. `>=4096` Toks |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary:
        lines.append(
            f"| `{r['preset']}` | {r['accepted_docs']:,} | {r['doc_pct']}% | "
            f"{r['mean_sp_tokens']:.0f} | ~{r['proj_tokens_m']:.1f}M | "
            f"~{r['proj_ge2048_m']:.1f}M | ~{r['proj_ge4096_m']:.1f}M |"
        )
    (output_dir / "sweep_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSweep summary -> {output_dir / 'sweep_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
