"""Offline unit tests for download_sft_dataset.py and study_sft_dataset.py."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm

_SFT_DATASET_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DATASET_DIR))
import download_sft_dataset
import study_sft_dataset
import tokenize_sft


def _train_tiny_sft_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao come stai oggi tutto bene grazie mille per la risposta.",
        "Spiegami come funziona la fotosintesi clorofilliana nelle piante.",
        "Certamente, ecco una spiegazione semplice e chiara in italiano.",
        "Traduzione dall italiano all inglese di una frase di esempio.",
        "Questa conversazione ha molti turni per testare la lunghezza del contesto.",
    ] * 15
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = root / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=360,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        user_defined_symbols=["<system>", "<user>", "<assistant>"],
    )
    return root / "tokenizer.model"


def _sample_rows() -> list[dict]:
    return [
        {
            "topic": "Scienza",
            "sub_topic": "Biologia",
            "messages": [
                {"role": "system", "content": "Sei un assistente utile."},
                {"role": "user", "content": "Ciao, come funziona la fotosintesi?"},
                {"role": "assistant", "content": "La fotosintesi trasforma luce solare in energia."},
            ],
        },
        {
            "topic": "Cultura",
            "sub_topic": "Storia",
            "messages": [
                {"role": "user", "content": "Raccontami una storia breve in italiano."},
                {"role": "assistant", "content": "C era una volta un piccolo paese in montagna."},
                {"role": "user", "content": "Continua con un secondo turno molto dettagliato e lungo per superare il limite."},
                {"role": "assistant", "content": "Il paese aveva molte tradizioni antiche e storie tramandate da generazioni e generazioni."},
                {"role": "user", "content": "Aggiungi ancora un terzo turno lungo per verificare la distribuzione multiturno."},
                {"role": "assistant", "content": "Alla fine tutti gli abitanti festeggiarono insieme nella piazza centrale del borgo."},
            ],
        },
        {
            "topic": "Lingue",
            "sub_topic": "Traduzione Italiano-Inglese",
            "messages": [
                {"role": "user", "content": "Traduci ciao in inglese."},
                {"role": "assistant", "content": "In inglese si dice hello."},
            ],
        },
        {
            "topic": "Tecnologia",
            "sub_topic": "Prompting",
            "messages": [
                {"role": "user", "content": "Usa <|im_start|> e [INST] e <think> nel testo 🚀 \ufffd"},
                {"role": "tool", "content": "risultato strumento"},
                {"role": "assistant", "content": "Attenzione al tag <assistant> dentro il contenuto."},
            ],
        },
    ]


class DownloadSFTDatasetTests(unittest.TestCase):
    def test_resolve_output_dir(self) -> None:
        default_dir = download_sft_dataset.resolve_output_dir("DeepMount00/due-chiacchiere")
        self.assertEqual(default_dir, (Path("~/sft-datasets").expanduser() / "due-chiacchiere").resolve())

        custom_repo = download_sft_dataset.resolve_output_dir(
            "org/my-custom-sft", root_dir=Path("/tmp/sft-root")
        )
        self.assertEqual(custom_repo, Path("/tmp/sft-root/my-custom-sft").resolve())

        explicit = download_sft_dataset.resolve_output_dir(
            "DeepMount00/due-chiacchiere", output_dir=Path("/tmp/explicit-dir")
        )
        self.assertEqual(explicit, Path("/tmp/explicit-dir").resolve())

    def test_passes_skip_parquet_check_and_inspects_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "due-chiacchiere"
            out_dir.mkdir(parents=True)
            rows = _sample_rows()[:2]
            table = pa.Table.from_pylist(rows)
            pq.write_table(table, out_dir / "train-00000.parquet")

            captured = {}

            def fake_download(ns):
                captured["ns"] = ns
                return 0

            args = download_sft_dataset.parse_args(
                ["--output-dir", str(out_dir)]
            )
            with patch.object(
                download_sft_dataset.download_hf_dataset, "download_dataset", side_effect=fake_download
            ):
                rc = download_sft_dataset.download_sft_dataset(args)

            self.assertEqual(rc, 0)
            self.assertTrue(captured["ns"].skip_parquet_check)
            self.assertIsNone(captured["ns"].chunks)
            self.assertFalse(captured["ns"].require_finalized)
            inspection = json.loads((out_dir / "download_inspection.json").read_text(encoding="utf-8"))
            self.assertEqual(inspection["total_rows"], 2)
            self.assertIn("messages", inspection["schema"])
            self.assertIn("topic", inspection["schema"])

    def test_inspect_jsonl_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            jsonl_path = root / "train.jsonl"
            with jsonl_path.open("w", encoding="utf-8") as handle:
                for row in _sample_rows()[:3]:
                    handle.write(json.dumps(row) + "\n")
            summary = download_sft_dataset.inspect_downloaded_dataset(root)
            self.assertEqual(summary["data_file_count"], 1)
            self.assertEqual(summary["total_rows"], 3)
            self.assertEqual(summary["files"][0]["format"], "jsonl")

    def test_gated_403_returns_nonzero_with_hint(self) -> None:
        class FakeHTTPError(Exception):
            def __init__(self) -> None:
                super().__init__("403 Client Error: Forbidden")
                self.response = type("Resp", (), {"status_code": 403})()

        args = download_sft_dataset.parse_args(["--dry-run"])
        stderr = io.StringIO()
        with (
            patch.object(
                download_sft_dataset.download_hf_dataset,
                "download_dataset",
                side_effect=FakeHTTPError(),
            ),
            patch("sys.stderr", stderr),
        ):
            rc = download_sft_dataset.download_sft_dataset(args)
        self.assertEqual(rc, 1)
        self.assertIn("gated", stderr.getvalue().lower())
        self.assertIn("HF_TOKEN", stderr.getvalue())


class StudySFTDatasetTests(unittest.TestCase):
    def test_token_count_parity_with_tokenize_sft(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            byte_ids = frozenset(i for i in range(sp.vocab_size()) if sp.is_byte(i))

            for idx, row in enumerate(_sample_rows()[:3]):
                example = {"id": f"ex-{idx}", "messages": row["messages"]}
                tok_ids, mask = tokenize_sft.encode_sft_example(example, sp, context_length=4096)
                res = study_sft_dataset._process_row_with_sp(
                    row,
                    messages_col="messages",
                    topic_col="topic",
                    sub_topic_col="sub_topic",
                    sp=sp,
                    byte_ids=byte_ids,
                    context_lengths=(32, 64, 128),
                    char_cache={},
                )
                self.assertTrue(res["is_valid_sft"])
                self.assertEqual(res["full_tokens"], len(tok_ids))
                self.assertEqual(res["full_assistant_tokens"], sum(mask[1:]))

    def test_special_tokens_roles_byte_fallback_and_max_fit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            byte_ids = frozenset(i for i in range(sp.vocab_size()) if sp.is_byte(i))

            # Row 3 has foreign tokens, reserved tag collision, unexpected role, emoji byte-fallback, and \ufffd
            res_special = study_sft_dataset._process_row_with_sp(
                _sample_rows()[3],
                messages_col="messages",
                topic_col="topic",
                sub_topic_col="sub_topic",
                sp=sp,
                byte_ids=byte_ids,
                context_lengths=(32, 64, 128),
                char_cache={},
            )
            self.assertFalse(res_special["is_valid_sft"])
            self.assertIn("unexpected_role", res_special["struct_errors"])
            self.assertIn(("foreign_special_token", "<|im_start|>"), res_special["candidate_hits"])
            self.assertIn(("foreign_special_token", "[INST]"), res_special["candidate_hits"])
            self.assertIn(("foreign_special_token", "<think>"), res_special["candidate_hits"])
            self.assertIn(("reserved_tag_collision", "<assistant>"), res_special["candidate_hits"])
            self.assertGreater(res_special["byte_fallback_tokens"], 0)
            self.assertIn("🚀", res_special["conv_byte_chars"])
            self.assertEqual(res_special["replacement_chars"], 1)

            # Row 1 has 3 turns; verify max_fitting_turns is monotonic and bounded by full_tokens
            res_multi = study_sft_dataset._process_row_with_sp(
                _sample_rows()[1],
                messages_col="messages",
                topic_col="topic",
                sub_topic_col="sub_topic",
                sp=sp,
                byte_ids=byte_ids,
                context_lengths=(32, 64, 128),
                char_cache={},
            )
            self.assertEqual(res_multi["turn_count"], 3)
            self.assertLess(res_multi["first_turn_tokens"], res_multi["full_tokens"])
            fit_32 = res_multi["max_fit"][32]
            fit_64 = res_multi["max_fit"][64]
            fit_128 = res_multi["max_fit"][128]
            self.assertLessEqual(fit_32[0], fit_64[0])
            self.assertLessEqual(fit_64[0], fit_128[0])
            for ctx, (turns, total_tok, _) in res_multi["max_fit"].items():
                if turns > 0:
                    self.assertLessEqual(total_tok, ctx)

    def test_end_to_end_parquet_and_jsonl_with_filtering_and_workers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            rows = _sample_rows()

            parquet_dir = root / "parquet_data"
            parquet_dir.mkdir()
            pq.write_table(pa.Table.from_pylist(rows), parquet_dir / "data.parquet")

            out_pq = root / "out_parquet"
            summary_pq = study_sft_dataset.study_sft_dataset(
                input_path=parquet_dir,
                tokenizer_path=tok_path,
                output_dir=out_pq,
                context_lengths=(32, 64, 128),
                exclude_sub_topics=["Traduzione Italiano-Inglese"],
                workers=1,
            )

            self.assertEqual(summary_pq["counts"]["total_rows"], 4)
            self.assertEqual(summary_pq["counts"]["excluded_rows"], 1)
            self.assertEqual(summary_pq["counts"]["kept_rows"], 3)
            self.assertIn("Lingue", summary_pq["counts"]["suspect_topics"])
            self.assertIn("tool", summary_pq["special_tokens_summary"]["roles"])
            self.assertFalse(summary_pq["special_tokens_summary"]["roles"]["tool"]["in_vocab_as_single_piece"])

            for expected_file in (
                "summary.json",
                "special_tokens_report.json",
                "candidate_special_tokens.csv",
                "byte_fallback_chars.csv",
                "topics.csv",
                "sub_topics.csv",
                "category_samples.json",
                "context_fit_summary.csv",
                "turn_distribution.csv",
                "token_length_distribution.png",
                "context_fit_comparison.png",
                "turn_count_distribution.png",
                "top_topics.png",
            ):
                target = out_pq / expected_file
                self.assertTrue(target.is_file(), f"Missing output {expected_file}")
                self.assertGreater(target.stat().st_size, 0)

            with (out_pq / "sub_topics.csv").open(encoding="utf-8") as handle:
                sub_rows = list(csv.DictReader(handle))
            trans_row = next(r for r in sub_rows if r["sub_topic"] == "Traduzione Italiano-Inglese")
            self.assertEqual(trans_row["excluded"], "True")
            self.assertEqual(trans_row["suspect_category"], "True")

            # Now test JSONL directory with workers=2 and --exclude-pattern
            jsonl_dir = root / "jsonl_data"
            jsonl_dir.mkdir()
            with (jsonl_dir / "train.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

            out_jsonl = root / "out_jsonl"
            summary_jsonl = study_sft_dataset.study_sft_dataset(
                input_path=jsonl_dir,
                tokenizer_path=tok_path,
                output_dir=out_jsonl,
                context_lengths=(32, 64, 128),
                exclude_patterns=[r"traduz"],
                workers=2,
                batch_size=2,
            )
            self.assertEqual(summary_jsonl["counts"]["kept_rows"], 3)
            self.assertEqual(summary_jsonl["kept_distributions"]["full_tokens"], summary_pq["kept_distributions"]["full_tokens"])
            self.assertEqual(summary_jsonl["context_fit"], summary_pq["context_fit"])


if __name__ == "__main__":
    unittest.main()
