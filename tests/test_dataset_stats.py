"""Tests for multi-stage dataset statistics profiling and reporting."""

from __future__ import annotations

from array import array
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from config import DatasetEntryConfig, DatasetStatsConfig
from evaluation.dataset_stats import run_dataset_stats
from test_pavullmo_lm import _train_tiny_tokenizer


def _create_token_stream(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    # Two documents: [BOS, 10, 11, EOS] (len 4) and [BOS, 12, 13, 14, 15, EOS] (len 6)
    tokens = np.array([1, 10, 11, 2, 1, 12, 13, 14, 15, 2], dtype="<u2")
    (path / "tokens-00000.bin").write_bytes(tokens.tobytes())
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "storage": {
                    "dtype": "uint16",
                    "endianness": "little",
                    "layout": "flat_token_stream",
                },
                "token_count": int(tokens.size),
                "documents_written": 2,
                "shards": [{"file": "tokens-00000.bin", "tokens": int(tokens.size)}],
                "tokenizer": {
                    "vocab_size": 128,
                    "special_token_ids": {"bos": 1, "eos": 2, "pad": 3, "unk": 0},
                },
                "sources": {
                    "fineweb2_it": {"tokens": 7},
                    "wikipedia_it": {"tokens": 3},
                },
            }
        ),
        encoding="utf-8",
    )


def _create_sft_stream(path: Path, jsonl_path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    jsonl_rows = [
        {
            "source": "alpaca_it",
            "domain": "general",
            "messages": [
                {"role": "system", "content": "Sei utile."},
                {"role": "user", "content": "Ciao"},
                {"role": "assistant", "content": "Ciao!"},
            ],
        },
        {
            "source": "math_it",
            "domain": "math",
            "messages": [
                {"role": "user", "content": "2+2?"},
                {"role": "assistant", "content": "4"},
            ],
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8"
    )

    # Example 0: length 6, assistant target mask sum = 3
    # Example 1: length 4, assistant target mask sum = 1
    toks = np.array([1, 5, 10, 6, 11, 2, 1, 5, 6, 2], dtype="<u2")
    masks = np.array([0, 0, 0, 1, 1, 1, 0, 0, 0, 1], dtype=np.uint8)
    offsets = array("Q", [0, 6, 10])
    (path / "tokens-00000.bin").write_bytes(toks.tobytes())
    (path / "masks-00000.bin").write_bytes(masks.tobytes())
    (path / "offsets.bin").write_bytes(offsets.tobytes())
    (path / "metadata.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "dataset_kind": "sft",
                "storage": {
                    "dtype": "uint16",
                    "mask_dtype": "uint8",
                    "offsets_dtype": "uint64",
                    "layout": "indexed_sft_stream",
                },
                "token_count": int(toks.size),
                "example_count": 2,
                "assistant_target_count": 4,
                "shards": [{"file": "tokens-00000.bin", "tokens": int(toks.size)}],
                "mask_shards": [{"file": "masks-00000.bin", "tokens": int(masks.size)}],
                "offsets": {"file": "offsets.bin", "count": 3},
                "source": {"file": str(jsonl_path)},
            }
        ),
        encoding="utf-8",
    )


def _create_parquet(path: Path) -> None:
    table = pa.table(
        {
            "text": [
                "Roma è una città storica italiana.",
                "La fisica quantistica studia la materia su scala atomica.",
                "Ricetta della pasta alla carbonara tradizionale.",
            ],
            "source": ["wiki", "edu_pdf", "web"],
            "domain": ["encyclopedia", "science", "lifestyle"],
        }
    )
    pq.write_table(table, path)


class DatasetStatsTests(unittest.TestCase):
    def test_profile_all_stages_and_formats(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)

            pt_dir = root / "datasets" / "pretrain_it"
            _create_token_stream(pt_dir)

            mid_parquet = root / "datasets" / "midtrain.parquet"
            _create_parquet(mid_parquet)

            sft_jsonl = root / "datasets" / "sft_raw.jsonl"
            sft_dir = root / "datasets" / "sft_tokenized"
            _create_sft_stream(sft_dir, sft_jsonl)

            cfg = DatasetStatsConfig(
                name="all_stages",
                dataset_dir=str(root / "datasets"),
                output_dir=str(root / "stats_out"),
                generate_plots=True,
                datasets=[
                    DatasetEntryConfig(
                        name="pretrain_it",
                        stage="pretraining",
                        path="pretrain_it",
                        context_lengths=[4, 8],
                    ),
                    DatasetEntryConfig(
                        name="midtrain_parquet",
                        stage="midtraining",
                        path="midtrain.parquet",
                        tokenizer=str(tok_path),
                        context_lengths=[8],
                    ),
                    DatasetEntryConfig(
                        name="sft_stream",
                        stage="sft",
                        path="sft_tokenized",
                        context_lengths=[5],
                    ),
                    DatasetEntryConfig(
                        name="sft_raw",
                        stage="sft",
                        path="sft_raw.jsonl",
                    ),
                ],
            )
            result = run_dataset_stats(cfg)
            self.assertEqual(len(result["datasets"]), 4)

            by_name = {d["name"]: d for d in result["datasets"]}
            pt = by_name["pretrain_it"]
            self.assertEqual(pt["format"], "token_stream")
            self.assertEqual(pt["total_tokens"], 10)
            self.assertEqual(pt["document_count"], 2)
            self.assertEqual(pt["length_distribution"]["min"], 4)
            self.assertEqual(pt["length_distribution"]["max"], 6)
            self.assertAlmostEqual(
                pt["length_distribution"]["truncation_rates"]["4"], 0.5
            )

            mid = by_name["midtrain_parquet"]
            self.assertEqual(mid["format"], "parquet")
            self.assertEqual(mid["document_count"], 3)
            self.assertEqual(set(mid["sources"].keys()), {"wiki", "edu_pdf", "web"})
            self.assertEqual(
                set(mid["domains"].keys()), {"encyclopedia", "science", "lifestyle"}
            )

            sft_st = by_name["sft_stream"]
            self.assertEqual(sft_st["format"], "sft_stream")
            self.assertEqual(sft_st["document_count"], 2)
            self.assertEqual(sft_st["sft"]["assistant_target_count"], 4)
            self.assertEqual(sft_st["sft"]["system_prompt_examples"], 1)

            sft_jl = by_name["sft_raw"]
            self.assertEqual(sft_jl["format"], "jsonl")
            self.assertEqual(sft_jl["document_count"], 2)
            self.assertEqual(sft_jl["sft"]["system_prompt_examples"], 1)

            out_dir = Path(result["output_dir"])
            self.assertTrue((out_dir / "dataset_stats.json").is_file())
            self.assertTrue((out_dir / "dataset_stats.csv").is_file())
            self.assertTrue((out_dir / "dataset_stats.md").is_file())
            self.assertTrue((out_dir / "length_distributions.png").is_file())
            self.assertTrue((out_dir / "stage_composition.png").is_file())


if __name__ == "__main__":
    unittest.main()
