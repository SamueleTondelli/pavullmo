"""Regression tests for dataset/tokenizer CLI fixes and artifact profiling."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.dataset import build_dataset, clean_dataset, explore_dataset, production_pipeline
from src.dataset.tokenizer import train_tokenizer

ROOT = Path(__file__).resolve().parents[1]


class DatasetCliFixTests(unittest.TestCase):
    def test_utf8_chunking_handles_multibyte_characters_under_small_limit(self):
        chunks = list(train_tokenizer.chunk_text_by_utf8_bytes("éèà🚀", max_bytes=2))
        self.assertGreater(len(chunks), 0)
        self.assertEqual("".join(chunks), "éèà🚀")
        for chunk in chunks:
            self.assertIsInstance(chunk, str)

        with self.assertRaisesRegex(ValueError, "max_bytes"):
            list(train_tokenizer.chunk_text_by_utf8_bytes("ciao", max_bytes=0))

        with patch("sys.argv", [
            "train_tokenizer.py",
            "--vocab-size", "100",
            "--byte-budget", "1000",
            "--model-prefix", "unused",
            "--max-sentence-length", "2",
        ]):
            with self.assertRaisesRegex(ValueError, "at least 4"):
                train_tokenizer.main()

    def test_zero_weight_allocations_keep_zero_targets(self):
        self.assertEqual(
            train_tokenizer.byte_allocations(100, {"a": 1.0, "b": 0.0}),
            {"a": 100, "b": 0},
        )
        for fn in (clean_dataset.token_allocations, production_pipeline.token_allocations):
            with self.subTest(fn=fn.__module__):
                alloc = fn(100, {"a": 1.0 / 3.0, "b": 2.0 / 3.0, "c": 0.0})
                self.assertEqual(alloc["c"], 0)
                self.assertEqual(alloc["a"] + alloc["b"], 100)
                with self.assertRaises(ValueError):
                    fn(100, {"a": -0.5, "b": 1.5})

    def test_build_dataset_dispatch_recognizes_subcommands_and_source_equals(self):
        with patch("sys.argv", ["build_dataset.py", "supplement-documents", "--source", "web"]):
            with patch.object(clean_dataset, "main") as clean_main:
                build_dataset.main()
            clean_main.assert_called_once_with()

        with patch("sys.argv", ["build_dataset.py", "--source=clean_mc4_it", "--sample-only", "--sample-documents", "0"]):
            with patch.object(clean_dataset, "main") as clean_main:
                with self.assertRaisesRegex(ValueError, "--sample-documents"):
                    build_dataset.main()
            clean_main.assert_not_called()

    def test_explore_handles_zero_rows_and_text_only_schema(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            empty_parquet = root / "empty.parquet"
            pq.write_table(
                pa.table({"text": pa.array([], type=pa.string())}),
                empty_parquet,
            )
            empty_out = root / "empty_out"
            explore_dataset.explore(empty_parquet, empty_out, overwrite=False)
            self.assertEqual(
                json.loads((empty_out / "summary.json").read_text(encoding="utf-8"))["documents"],
                0,
            )
            self.assertTrue((empty_out / "document_lengths.png").is_file())
            self.assertTrue((empty_out / "longest_documents.csv").is_file())

            text_only_parquet = root / "text_only.parquet"
            pq.write_table(
                pa.table({"text": ["Ciao mondo italiano.", "Secondo testo breve"]}),
                text_only_parquet,
            )
            text_out = root / "text_out"
            explore_dataset.explore(text_only_parquet, text_out, overwrite=False)
            summary = json.loads((text_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["documents"], 2)
            self.assertIsNone(summary["mean_language_score"])
            self.assertTrue((text_out / "warning_rates.csv").is_file())

    def test_prose_quality_script_runs_and_legacy_script_archived(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "src/dataset/prose_quality.py"), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--language-report", result.stdout)
        self.assertFalse((ROOT / "scripts/train_icl_maxxing_pair.sh").exists())
        self.assertTrue((ROOT / "notes/train_icl_maxxing_pair.sh").is_file())


if __name__ == "__main__":
    unittest.main()
