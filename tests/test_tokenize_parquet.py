"""Unit tests for raw-Parquet SentencePiece training and uint16 tokenization."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm
import torch

from components.data import TokenBlockDataset, TrainDataLoader, ValidationDataLoader
from components.pretraining_trainer import PretrainingTrainer
from config import PretrainingConfig
from src.dataset import build_dataset, tokenize_parquet
from src.dataset.tokenizer import train_tokenizer


def _write_synthetic_parquet_corpus(directory: Path, *, num_shards: int = 2, docs_per_shard: int = 90) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    vocab_words = [
        "casa", "libro", "sole", "mare", "città", "albero", "strada", "tempo",
        "giorno", "notte", "parola", "storia", "scuola", "lavoro", "pietra",
        "vento", "fuoco", "acqua", "terra", "monte", "valle", "fiume",
    ]
    all_docs: list[str] = []
    idx = 0
    for shard_idx in range(num_shards):
        rows = []
        for _ in range(docs_per_shard):
            w0 = vocab_words[idx % len(vocab_words)]
            w1 = vocab_words[(idx * 3 + 1) % len(vocab_words)]
            w2 = vocab_words[(idx * 7 + 2) % len(vocab_words)]
            if idx % 5 == 0:
                # Exceed 128 UTF-8 bytes with multi-byte accents to test chunking.
                text = (
                    f"Documento numero {idx}: Nel mezzo della città di {w0}, "
                    f"il {w1} e l'{w2} raccontano una lunga storia così più bella.\n"
                    f"Seconda riga per {w0} con parole diverse {idx * 11}: "
                    f"perché ogni giorno porta nuove idee per tutti noi."
                )
            else:
                text = (
                    f"Testo italiano {idx} su {w0}, {w1} e {w2}. "
                    f"Più qualità nella lettura quotidiana numero {idx}."
                )
            rows.append({"id": f"doc-{idx}", "text": text})
            all_docs.append(text)
            idx += 1
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, directory / f"shard-{shard_idx:05d}.parquet")
    return all_docs


class TokenizeParquetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.parquet_dir = self.root / "raw" / "fw2-hq-filtered" / "data"
        self.docs = _write_synthetic_parquet_corpus(self.parquet_dir)
        self.addCleanup(self.tmpdir.cleanup)

    def _train_test_tokenizer(self, model_prefix: Path, *, byte_budget: int = 18_000) -> Path:
        train_tokenizer.main(
            [
                "--parquet-dir",
                str(self.parquet_dir),
                "--vocab-size",
                "400",
                "--byte-budget",
                str(byte_budget),
                "--model-prefix",
                str(model_prefix),
                "--val-holdout-permille",
                "200",
                "--max-sentence-length",
                "128",
                "--num-threads",
                "2",
            ]
        )
        return model_prefix / "tokenizer.model"

    def test_split_determinism_and_validation_bounds(self) -> None:
        doc_a = "Ciao   mondo\n italiano!"
        doc_b = "Ciao mondo italiano!"
        self.assertEqual(
            tokenize_parquet.normalized_text_hash(doc_a),
            tokenize_parquet.normalized_text_hash(doc_b),
        )
        self.assertEqual(
            tokenize_parquet.split_bucket(doc_a),
            tokenize_parquet.split_bucket(doc_b),
        )
        self.assertFalse(tokenize_parquet.is_validation_document(doc_a, 0))
        with self.assertRaises(ValueError):
            tokenize_parquet.is_validation_document(doc_a, -1)
        with self.assertRaises(ValueError):
            tokenize_parquet.is_validation_document(doc_a, 1000)

    def test_train_tokenizer_from_parquet_excludes_validation_holdout(self) -> None:
        tok_dir = self.root / "tok"
        model_path = self._train_test_tokenizer(tok_dir)
        self.assertTrue(model_path.is_file())
        self.assertTrue((tok_dir / "tokenizer.vocab").is_file())

        sp = spm.SentencePieceProcessor(model_file=str(model_path))
        build_dataset.validate_tokenizer(sp)
        self.assertEqual(sp.vocab_size(), 400)
        self.assertEqual(sp.piece_to_id("<system>"), 4)
        self.assertEqual(sp.piece_to_id("<user>"), 5)
        self.assertEqual(sp.piece_to_id("<assistant>"), 6)

        metadata = json.loads((tok_dir / "training_metadata.json").read_text(encoding="utf-8"))
        stats = metadata["statistics"]
        self.assertGreater(stats["documents_skipped_val"], 0)
        self.assertGreater(stats["chunks"], stats["documents"])
        self.assertEqual(stats["val_holdout_permille"], 200)
        self.assertEqual(
            stats["parquet_files"],
            ["shard-00000.parquet", "shard-00001.parquet"],
        )

        with self.assertRaisesRegex(ValueError, "at most one"):
            train_tokenizer.main(
                [
                    "--documents-dir",
                    str(self.root),
                    "--parquet-dir",
                    str(self.parquet_dir),
                    "--vocab-size",
                    "400",
                    "--byte-budget",
                    "1000",
                    "--model-prefix",
                    str(self.root / "bad_tok"),
                ]
            )

    def test_tokenize_parquet_worker_parity_metadata_and_trainer_load(self) -> None:
        tok_model = self._train_test_tokenizer(self.root / "tok")
        sp = spm.SentencePieceProcessor(model_file=str(tok_model))

        out_w1 = self.root / "tokens_w1"
        out_w2 = self.root / "tokens_w2"
        summary_w1 = tokenize_parquet.tokenize_parquet(
            input_dir=self.parquet_dir,
            tokenizer_path=tok_model,
            output_dir=out_w1,
            train_name="smoke_train",
            val_name="smoke_val",
            train_tokens=2000,
            val_tokens=400,
            val_holdout_permille=200,
            shard_tokens=1200,
            workers=1,
            doc_batch_size=16,
        )
        summary_w2 = tokenize_parquet.tokenize_parquet(
            input_dir=self.parquet_dir,
            tokenizer_path=tok_model,
            output_dir=out_w2,
            train_name="smoke_train",
            val_name="smoke_val",
            train_tokens=2000,
            val_tokens=400,
            val_holdout_permille=200,
            shard_tokens=1200,
            workers=2,
            doc_batch_size=16,
        )

        self.assertEqual(summary_w1["train"]["tokens"], 2000)
        self.assertEqual(summary_w1["validation"]["tokens"], 400)
        self.assertEqual(summary_w1["train"]["shards"], 2)
        self.assertEqual(summary_w1["train"], {**summary_w2["train"], "dir": summary_w1["train"]["dir"]})
        self.assertEqual(
            summary_w1["validation"],
            {**summary_w2["validation"], "dir": summary_w1["validation"]["dir"]},
        )

        for split_name in ("smoke_train", "smoke_val"):
            meta_1 = json.loads((out_w1 / split_name / "metadata.json").read_text(encoding="utf-8"))
            meta_2 = json.loads((out_w2 / split_name / "metadata.json").read_text(encoding="utf-8"))
            self.assertNotIn("fixed_evaluation_sample", meta_1)
            self.assertEqual(meta_1["shards"], meta_2["shards"])
            self.assertEqual(meta_1["documents_written"], meta_2["documents_written"])
            self.assertGreater(meta_1["source_text_byte_count"], 0)
            self.assertEqual(meta_1["source_text_byte_count"], meta_2["source_text_byte_count"])
            for shard in meta_1["shards"]:
                self.assertEqual(
                    (out_w1 / split_name / shard["file"]).read_bytes(),
                    (out_w2 / split_name / shard["file"]).read_bytes(),
                )

        # Verify BOS/EOS framing on the first tokenized training document.
        train_ds = TokenBlockDataset(out_w1 / "smoke_train", 32)
        first_inputs, _ = train_ds[0]
        self.assertEqual(int(first_inputs[0].item()), sp.bos_id())
        self.assertIn(sp.eos_id(), first_inputs.tolist())

        # Verify TrainDataLoader, ValidationDataLoader, and PretrainingTrainer accept the artifacts.
        cfg = PretrainingConfig.from_dict(
            {
                "name": "parquet-smoke-test",
                "train_dataset": {"path": "smoke_train"},
                "validation_dataset": {"path": "smoke_val"},
                "model": {
                    "vocab_size": 400,
                    "n_blocks": 1,
                    "embed_dim": 16,
                    "attn_heads": 4,
                    "ffn_dim": 32,
                    "seq_len": 32,
                },
                "optimizer": {
                    "kind": "adamw",
                    "adamw": {"fused": False},
                    "schedule": {"kind": "cosine", "warmup_steps": 1},
                },
                "training": {
                    "batch_size": 2,
                    "grad_accum_steps": 1,
                    "max_steps": 2,
                },
                "evaluation": {"interval_steps": 2, "steps": 4},
                "runtime": {
                    "dataset_dir": str(out_w1),
                    "output_dir": str(self.root / "runs"),
                    "runs_csv": str(self.root / "results.csv"),
                    "num_workers": 0,
                    "pin_memory": False,
                    "compile_model": False,
                },
                "logging": {"console": False},
            }
        )
        train_loader = TrainDataLoader(out_w1 / "smoke_train", cfg)
        val_loader = ValidationDataLoader(out_w1 / "smoke_val", cfg)
        self.assertGreater(len(train_loader), 0)
        self.assertGreater(len(val_loader), 0)

        with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
            with PretrainingTrainer(cfg) as trainer:
                trainer.train()
                self.assertEqual(trainer.global_step, 2)
                self.assertIsNotNone(trainer.validation_loss)

    def test_tokenize_parquet_rejects_short_budget_and_cleans_temp(self) -> None:
        tok_model = self._train_test_tokenizer(self.root / "tok")
        out_dir = self.root / "short_tokens"
        with self.assertRaisesRegex(RuntimeError, "exhausted"):
            tokenize_parquet.tokenize_parquet(
                input_dir=self.parquet_dir,
                tokenizer_path=tok_model,
                output_dir=out_dir,
                train_tokens=10_000_000,
                val_tokens=100,
                val_holdout_permille=200,
                workers=1,
            )
        self.assertEqual(list(out_dir.iterdir()), [])

    def test_train_tokenizer_clean_flags_preserve_whitespace_and_split_digits(self) -> None:
        tok_dir = self.root / "tok_clean"
        train_tokenizer.main(
            [
                "--parquet-dir",
                str(self.parquet_dir),
                "--model-prefix",
                str(tok_dir),
                "--vocab-size",
                "320",
                "--byte-budget",
                "100000",
                "--val-holdout-permille",
                "200",
                "--num-threads",
                "1",
                "--character-coverage",
                "0.9995",
                "--split-digits",
                "--preserve-whitespace",
            ]
        )
        metadata = json.loads((tok_dir / "training_metadata.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(metadata["character_coverage"], 0.9995)
        self.assertTrue(metadata["split_digits"])
        self.assertTrue(metadata["preserve_whitespace"])

        sp = spm.SentencePieceProcessor(model_file=str(tok_dir / "tokenizer.model"))
        sample = "Lista:\n- 2026\n- 123456\n\nFine  qui."
        self.assertEqual(sp.decode(sp.encode(sample, out_type=int)), sample)
        digit_pieces = [p.replace("▁", "") for p in sp.encode("2026", out_type=str) if p.replace("▁", "")]
        self.assertEqual(digit_pieces, ["2", "0", "2", "6"])

        with self.assertRaises(ValueError):
            train_tokenizer.main(
                [
                    "--parquet-dir",
                    str(self.parquet_dir),
                    "--model-prefix",
                    str(self.root / "tok_bad_cc"),
                    "--vocab-size",
                    "320",
                    "--byte-budget",
                    "1000",
                    "--character-coverage",
                    "1.5",
                ]
            )


if __name__ == "__main__":
    unittest.main()
