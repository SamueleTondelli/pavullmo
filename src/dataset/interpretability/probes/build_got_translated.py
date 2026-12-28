"""Build dataset/interpretability/probes/got_translated_it.csv from reviewed Italian translations.

The 500 English source statements were deterministically sampled (seed=42, 250 true /
250 false, 250 each from common_claim_true_false.csv and counterfact_true_false.csv)
from the Geometry of Truth repository (saprmarks/geometry-of-truth, Marks & Tegmark 2024).

Usage:
    .venv/bin/python src/dataset/interpretability/probes/build_got_translated.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from typing import Any
import urllib.request

try:
    from .build_programmatic_probes import DEFAULT_OUTPUT_DIR, update_manifest, validate_rows
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_programmatic_probes import DEFAULT_OUTPUT_DIR, update_manifest, validate_rows

DEFAULT_TRANSLATIONS_JSON = Path(__file__).resolve().parent / "got_translations_it.json"
UPSTREAM_GOT_BASE = "https://raw.githubusercontent.com/saprmarks/geometry-of-truth/main/datasets"


def sample_got_english_sources(
    work_dir: Path,
    *,
    per_class_per_dataset: int = 125,
    seed: int = 42,
    max_chars: int = 160,
) -> list[dict[str, Any]]:
    """Download and deterministically sample balanced English statements from Geometry of Truth."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    seen: set[str] = set()
    sampled: list[dict[str, Any]] = []

    for stem in ("common_claim_true_false", "counterfact_true_false"):
        local_csv = work_dir / f"{stem}.csv"
        if not local_csv.is_file():
            urllib.request.urlretrieve(f"{UPSTREAM_GOT_BASE}/{stem}.csv", local_csv)
        with local_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        pos: list[str] = []
        neg: list[str] = []
        for row in rows:
            stmt = (row.get("statement") or "").strip()
            raw_lbl = str(row.get("label", "")).strip()
            if raw_lbl not in ("0", "1", "0.0", "1.0"):
                continue
            if not stmt or len(stmt) > max_chars or not stmt.endswith(".") or "\n" in stmt or stmt in seen:
                continue
            seen.add(stmt)
            (pos if int(float(raw_lbl)) == 1 else neg).append(stmt)
        rng.shuffle(pos)
        rng.shuffle(neg)
        if len(pos) < per_class_per_dataset or len(neg) < per_class_per_dataset:
            raise RuntimeError(
                f"{stem}: insufficient clean rows (pos={len(pos)}, neg={len(neg)}, "
                f"needed={per_class_per_dataset})"
            )
        for stmt in pos[:per_class_per_dataset]:
            sampled.append({"source_dataset": stem, "english_statement": stmt, "label": 1})
        for stmt in neg[:per_class_per_dataset]:
            sampled.append({"source_dataset": stem, "english_statement": stmt, "label": 0})

    for idx, item in enumerate(sampled):
        item["id"] = idx
    return sampled


def build_got_translated_csv(
    translations_json: Path = DEFAULT_TRANSLATIONS_JSON,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    expected_count: int = 500,
) -> dict[str, Any]:
    """Validate got_translations_it.json, write got_translated_it.csv, and update manifest.json."""
    translations_json = Path(translations_json)
    if not translations_json.is_file():
        raise FileNotFoundError(f"translations JSON not found: {translations_json}")

    records = json.loads(translations_json.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError(f"expected a JSON list in {translations_json}")

    rows: list[dict[str, Any]] = []
    seen_en: set[str] = set()
    for idx, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"record {idx} must be a JSON object")
        it_stmt = str(item.get("statement", "")).strip()
        en_stmt = str(item.get("english_statement", "")).strip()
        source = str(item.get("source_dataset", "")).strip()
        label = int(item["label"])
        if not en_stmt:
            raise ValueError(f"record {idx} is missing english_statement")
        if not source:
            raise ValueError(f"record {idx} is missing source_dataset")
        if en_stmt in seen_en:
            raise ValueError(f"record {idx} has duplicate english_statement: {en_stmt!r}")
        seen_en.add(en_stmt)
        if it_stmt == en_stmt:
            raise ValueError(f"record {idx} appears untranslated: {it_stmt!r}")
        rows.append(
            {
                "statement": it_stmt,
                "label": label,
                "source_dataset": source,
                "english_statement": en_stmt,
            }
        )

    validate_rows("got_translated_it", rows, expected_count=expected_count)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "got_translated_it.csv"
    fieldnames = ["statement", "label", "source_dataset", "english_statement"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    n_true = sum(1 for r in rows if int(r["label"]) == 1)
    n_false = sum(1 for r in rows if int(r["label"]) == 0)
    entry = {
        "file": csv_path.name,
        "count": len(rows),
        "n_true": n_true,
        "n_false": n_false,
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "columns": fieldnames,
        "source": "saprmarks/geometry-of-truth (Marks & Tegmark, COLM 2024)",
        "usage_note": "Strictly for read-only linear probing / interpretability evaluation, not training.",
    }
    update_manifest(output_dir, {"got_translated_it": entry})
    return entry


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--translations-json",
        type=Path,
        default=DEFAULT_TRANSLATIONS_JSON,
        help=f"Input JSON with reviewed Italian translations (default: {DEFAULT_TRANSLATIONS_JSON})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=500,
        help="Expected total statement count (default: 500)",
    )
    parser.add_argument(
        "--sample-from-hf",
        type=Path,
        default=None,
        help="Optional directory to download and write sampled_500_en.json from Geometry of Truth.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.sample_from_hf is not None:
        sampled = sample_got_english_sources(args.sample_from_hf)
        out_json = args.sample_from_hf / "sampled_500_en.json"
        out_json.write_text(json.dumps(sampled, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Sampled {len(sampled)} English statements to {out_json}")
        return
    entry = build_got_translated_csv(
        args.translations_json,
        args.output_dir,
        expected_count=args.expected_count,
    )
    print(
        f"Built got_translated_it: {entry['count']} rows "
        f"({entry['n_true']} true, {entry['n_false']} false) -> "
        f"{Path(args.output_dir) / entry['file']}"
    )


if __name__ == "__main__":
    main()
