"""Offline unit tests for mix_sft_datasets.py and end-to-end 4096-context tokenization."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import sentencepiece as spm

from components import SFTDataset

_SFT_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))

import mix_sft_datasets  # noqa: E402
import tokenize_sft  # noqa: E402


def _train_tiny_sft_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao come stai oggi tutto bene grazie mille per la risposta in italiano.",
        "Spiegami la storia di Roma antica e le tradizioni culturali italiane.",
        "Sei un assistente AI utile, accurato e naturale nelle conversazioni.",
        "Questa conversazione contiene diversi turni di prova per il contesto lungo.",
    ] * 20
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


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _msg_pair(u: str, a: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": u}, {"role": "assistant", "content": a}]


class MixSFTDatasetsTests(unittest.TestCase):
    def test_mix_dedup_cross_split_leak_upsample_cap_and_tokenize(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)

            due_dir = root / "due"
            drom_dir = root / "drom"
            nem_dir = root / "nem"

            # Source 1: due_chiacchiere (uses val.jsonl instead of validation.jsonl)
            due_train = [
                {
                    "id": f"dc_{i}",
                    "topic": "Cultura",
                    "sub_topic": "Storia",
                    "messages": _msg_pair(f"Domanda storica {i}?", f"Risposta storica {i}."),
                }
                for i in range(15)
            ]
            # Cross-split leak: identical conversation to nem/test[0] -> must be dropped from train!
            due_train.append(
                {
                    "id": "dc_leak",
                    "topic": "Cultura",
                    "sub_topic": "Storia",
                    "messages": _msg_pair("Domanda di test condivisa?", "Risposta di test condivisa."),
                }
            )
            _write_jsonl(due_dir / "train.jsonl", due_train)
            _write_jsonl(
                due_dir / "val.jsonl",
                [{"id": "dc_v0", "messages": _msg_pair("Val dc?", "Risposta val dc.")}],
            )
            _write_jsonl(
                due_dir / "test.jsonl",
                [{"id": "dc_t0", "messages": _msg_pair("Test dc?", "Risposta test dc.")}],
            )

            # Source 2: dromedario (includes Logic domain & duplicate of dc_0)
            drom_train = [
                {
                    "id": f"dr_{i}",
                    "domain": "History",
                    "task": "Question Answering",
                    "messages": _msg_pair(f"Dromedario {i}?", f"Risposta dromedario {i}."),
                }
                for i in range(6)
            ]
            drom_train.append(
                {
                    "id": "dr_dup_of_dc0",
                    "domain": "History",
                    "task": "QA",
                    "messages": _msg_pair("Domanda storica 0?", "Risposta storica 0."),
                }
            )
            drom_train.append(
                {
                    "id": "dr_logic",
                    "domain": "Logic",
                    "task": "Textual Entailment",
                    "messages": _msg_pair("Premessa logica?", "Implicazione."),
                }
            )
            _write_jsonl(drom_dir / "train.jsonl", drom_train)
            _write_jsonl(
                drom_dir / "validation.jsonl",
                [{"id": "dr_v0", "domain": "History", "messages": _msg_pair("Val dr?", "Ok val dr.")}],
            )
            _write_jsonl(
                drom_dir / "test.jsonl",
                [{"id": "dr_t0", "domain": "History", "messages": _msg_pair("Test dr?", "Ok test dr.")}],
            )

            # Source 3: nemotron (test.jsonl has the shared row that leaked into due/train)
            nem_train = [
                {
                    "id": f"nm_{i}",
                    "generator": "DeepSeek-R1",
                    "messages": _msg_pair(f"Nemotron {i}?", f"Risposta nemotron {i}."),
                }
                for i in range(4)
            ]
            _write_jsonl(nem_dir / "train.jsonl", nem_train)
            _write_jsonl(
                nem_dir / "validation.jsonl",
                [{"id": "nm_v0", "messages": _msg_pair("Val nm?", "Ok val nm.")}],
            )
            _write_jsonl(
                nem_dir / "test.jsonl",
                [
                    {
                        "id": "nm_t0",
                        "messages": _msg_pair("Domanda di test condivisa?", "Risposta di test condivisa."),
                    }
                ],
            )

            out_a = root / "mixed_a"
            out_b = root / "mixed_b"

            argv = [
                "--source", f"due_chiacchiere={due_dir}",
                "--source", f"dromedario={drom_dir}",
                "--source", f"nemotron={nem_dir}",
                "--output-dir", str(out_a),
                "--exclude-domain", "dromedario=^Logic$",
                "--upsample", "nemotron=2.5",
                "--max-train-examples", "due_chiacchiere=10",
                "--seed", "42",
            ]
            mix_sft_datasets.main(argv)

            meta_a = json.loads((out_a / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_a["counts"]["excluded_by_domain"], 1)
            self.assertEqual(meta_a["counts"]["duplicates_removed"], 1)
            self.assertEqual(meta_a["counts"]["cross_split_leaks_removed"], 1)

            # Train counts: due capped at 10, drom=6, nem=4*2.5=10 -> total 26
            train_info = meta_a["splits"]["train"]
            self.assertEqual(train_info["examples"], 26)
            self.assertEqual(train_info["by_source"]["due_chiacchiere"]["examples"], 10)
            self.assertEqual(train_info["by_source"]["dromedario"]["examples"], 6)
            self.assertEqual(train_info["by_source"]["nemotron"]["examples"], 10)
            # Val/Test untouched by upsample/cap: 3 each
            self.assertEqual(meta_a["splits"]["validation"]["examples"], 3)
            self.assertEqual(meta_a["splits"]["test"]["examples"], 3)

            # Verify all train IDs are unique (upsampled copies get __repK)
            train_lines = [
                json.loads(line)
                for line in (out_a / "train.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            train_ids = [r["id"] for r in train_lines]
            self.assertEqual(len(train_ids), len(set(train_ids)))
            self.assertTrue(any(tid.endswith("__rep1") for tid in train_ids))
            self.assertTrue(any(tid.endswith("__rep2") for tid in train_ids))

            # Deterministic reproducibility with same seed
            argv_b = list(argv)
            argv_b[argv_b.index(str(out_a))] = str(out_b)
            mix_sft_datasets.main(argv_b)
            meta_b = json.loads((out_b / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta_a["splits"], meta_b["splits"])

            # End-to-end tokenize at context_length=4096 and load via SFTDataset
            tok_out = root / "tok_4096"
            tokenize_sft.main(
                [
                    "--dataset-dir", str(out_a),
                    "--output-dir", str(tok_out),
                    "--tokenizer", str(tok_path),
                    "--context-length", "4096",
                    "--fit-turns",
                    "--skip-overlong",
                ]
            )
            tok_meta = json.loads((tok_out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(tok_meta["context_length"], 4096)
            self.assertEqual(tok_meta["splits"]["train"]["examples"], 26)

            ds_train = SFTDataset(tok_out / "train", sequence_length=4096)
            self.assertEqual(len(ds_train), 26)

    def test_4096_context_filtering_skips_overlong_and_fits_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            src_dir = root / "src"
            mixed_dir = root / "mixed"

            # Add one normal, one multi-turn exceeding tight ctx, and one huge single-turn
            _write_jsonl(
                src_dir / "train.jsonl",
                [
                    {
                        "id": "ok_1",
                        "messages": _msg_pair("Ciao!", "Tutto bene grazie."),
                    },
                    {
                        "id": "multi_long",
                        "messages": [
                            {"role": "user", "content": "Turno uno breve."},
                            {"role": "assistant", "content": "Risposta uno breve."},
                            {"role": "user", "content": " ".join(["Turno due molto lungo"] * 25)},
                            {"role": "assistant", "content": " ".join(["Risposta due molto lunga"] * 25)},
                        ],
                    },
                    {
                        "id": "huge_single",
                        "messages": _msg_pair(
                            " ".join(["Domanda lunghissima"] * 60),
                            " ".join(["Risposta lunghissima"] * 60),
                        ),
                    },
                ],
            )
            _write_jsonl(src_dir / "validation.jsonl", [{"id": "v1", "messages": _msg_pair("V?", "V.")}])
            _write_jsonl(src_dir / "test.jsonl", [{"id": "t1", "messages": _msg_pair("T?", "T.")}])

            mix_sft_datasets.main(
                ["--source", f"s={src_dir}", "--output-dir", str(mixed_dir), "--no-filter-repetition"]
            )

            tok_out = root / "tok_fit"
            tokenize_sft.main(
                [
                    "--dataset-dir", str(mixed_dir),
                    "--output-dir", str(tok_out),
                    "--tokenizer", str(tok_path),
                    "--context-length", "96",
                    "--fit-turns",
                    "--skip-overlong",
                ]
            )
            train_meta = json.loads((tok_out / "train" / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(train_meta["example_count"], 2)
            self.assertEqual(train_meta["truncated_to_fit_turns"], 1)
            self.assertEqual(train_meta["skipped_overlong"], 1)

            ds = SFTDataset(tok_out / "train", sequence_length=96)
            self.assertEqual(len(ds), 2)


if __name__ == "__main__":
    unittest.main()
