"""Tests for programmatic and translated Italian linear probing datasets."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.dataset.interpretability.probes.build_got_translated import (
    DEFAULT_TRANSLATIONS_JSON,
    build_got_translated_csv,
)
from src.dataset.interpretability.probes.build_programmatic_probes import (
    generate_programmatic_probes,
    italian_number_word,
)
from src.interpretability.linear_probe import _load_statement_csv


class ProbeDatasetTests(unittest.TestCase):
    def test_italian_number_word_edge_cases(self) -> None:
        expected = {
            50: "cinquanta",
            51: "cinquantuno",
            53: "cinquantatré",
            58: "cinquantotto",
            61: "sessantuno",
            63: "sessantatré",
            68: "sessantotto",
            71: "settantuno",
            73: "settantatré",
            78: "settantotto",
            81: "ottantuno",
            83: "ottantatré",
            88: "ottantotto",
            91: "novantuno",
            93: "novantatré",
            98: "novantotto",
            99: "novantanove",
        }
        for num, word in expected.items():
            with self.subTest(num=num):
                self.assertEqual(italian_number_word(num), word)

        with self.assertRaises(ValueError):
            italian_number_word(49)
        with self.assertRaises(ValueError):
            italian_number_word(100)

    def test_programmatic_probes_generation_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            entries = generate_programmatic_probes(out, seed=42)
            self.assertEqual(len(entries), 5)
            total = sum(meta["count"] for meta in entries.values())
            self.assertGreaterEqual(total, 1500)
            self.assertLessEqual(total, 2000)
            self.assertEqual(total, 1860)

            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_statements"], 1860)

            for name, meta in entries.items():
                csv_path = out / meta["file"]
                self.assertTrue(csv_path.is_file())
                stmts, labels = _load_statement_csv(
                    csv_path,
                    statement_col="statement",
                    label_col="label",
                )
                self.assertEqual(len(stmts), meta["count"])
                self.assertEqual(len(stmts), len(set(stmts)))
                self.assertEqual(int((labels == 1).sum().item()), meta["n_true"])
                self.assertEqual(int((labels == 0).sum().item()), meta["n_false"])
                self.assertEqual(meta["n_true"], meta["n_false"])
                for stmt in stmts:
                    self.assertTrue(stmt.endswith("."), f"{name}: missing period on {stmt!r}")

    def test_got_translated_generation_and_schema(self) -> None:
        self.assertTrue(DEFAULT_TRANSLATIONS_JSON.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            entry = build_got_translated_csv(DEFAULT_TRANSLATIONS_JSON, out, expected_count=500)
            self.assertEqual(entry["count"], 500)
            self.assertEqual(entry["n_true"], 250)
            self.assertEqual(entry["n_false"], 250)

            csv_path = out / "got_translated_it.csv"
            stmts, labels = _load_statement_csv(
                csv_path,
                statement_col="statement",
                label_col="label",
            )
            self.assertEqual(len(stmts), 500)
            self.assertEqual(len(stmts), len(set(stmts)))
            self.assertEqual(int((labels == 1).sum().item()), 250)
            self.assertEqual(int((labels == 0).sum().item()), 250)

            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 500)
            for row in rows:
                self.assertTrue(row["statement"].endswith("."))
                self.assertTrue(row["english_statement"].strip())
                self.assertNotEqual(row["statement"].strip(), row["english_statement"].strip())


if __name__ == "__main__":
    unittest.main()
