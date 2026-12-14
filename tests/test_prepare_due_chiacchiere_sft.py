"""Offline unit tests for prepare_due_chiacchiere_sft.py and tokenize_sft.py --fit-turns."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import sentencepiece as spm

from components import SFTDataset

_SFT_DATASET_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DATASET_DIR))
import prepare_due_chiacchiere_sft
import tokenize_sft


def _train_tiny_sft_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao come stai oggi tutto bene grazie mille per la risposta.",
        "Spiegami come funziona la fotosintesi clorofilliana nelle piante.",
        "Certamente, ecco una spiegazione semplice e chiara in italiano.",
        "Sei un assistente AI utile, accurato e naturale.",
        "Questa conversazione ha diversi turni di prova in italiano.",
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


def _make_conversation(idx: int, *, with_system: bool = True, turns: int = 2) -> list[dict[str, str]]:
    msgs: list[dict[str, str]] = []
    if with_system:
        msgs.append({"role": "system", "content": "Sei un assistente AI utile."})
    for t in range(turns):
        msgs.append({"role": "user", "content": f"Domanda numero {idx} turno {t} in italiano?"})
        msgs.append({"role": "assistant", "content": f"Risposta chiara numero {idx} turno {t} in italiano."})
    return msgs


class PrepareDueChiacchiereSFTTests(unittest.TestCase):
    def test_filters_dedups_drops_system_prompts_deterministically_and_tokenizes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            raw_dir = root / "raw"
            raw_dir.mkdir()

            rows = []
            # 120 valid kept conversations across non-excluded topics
            for i in range(120):
                topic = "Cucina e Tradizioni Gastronomiche" if i % 2 == 0 else "Storia e Civiltà"
                rows.append(
                    {
                        "topic": topic,
                        "sub_topic": "Generale",
                        "messages": _make_conversation(i, with_system=True, turns=2),
                    }
                )
            # Duplicate of row 0 (should be deduplicated)
            rows.append(
                {
                    "topic": "Cucina e Tradizioni Gastronomiche",
                    "sub_topic": "Generale",
                    "messages": _make_conversation(0, with_system=True, turns=2),
                }
            )
            # All 4 default excluded topics
            for excluded_topic in prepare_due_chiacchiere_sft.DEFAULT_EXCLUDED_TOPICS:
                rows.append(
                    {
                        "topic": excluded_topic,
                        "sub_topic": "Sub",
                        "messages": _make_conversation(9000, with_system=True, turns=1),
                    }
                )
            # Reserved tag collision (<system>)
            rows.append(
                {
                    "topic": "Cultura",
                    "sub_topic": "XML",
                    "messages": [
                        {"role": "user", "content": "Mostra <system>xml</system>."},
                        {"role": "assistant", "content": "Ecco il tag."},
                    ],
                }
            )
            # Unicode replacement character
            rows.append(
                {
                    "topic": "Cultura",
                    "sub_topic": "Test",
                    "messages": [
                        {"role": "user", "content": "Testo rotto \ufffd qui."},
                        {"role": "assistant", "content": "Ok."},
                    ],
                }
            )

            with (raw_dir / "part_000.jsonl").open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

            out_a = root / "prepared_a"
            meta_a = prepare_due_chiacchiere_sft.prepare_due_chiacchiere_sft(
                input_path=raw_dir,
                output_dir=out_a,
                val_fraction=0.1,
                test_fraction=0.1,
                drop_system_prob=0.25,
                seed=42,
            )
            out_b = root / "prepared_b"
            meta_b = prepare_due_chiacchiere_sft.prepare_due_chiacchiere_sft(
                input_path=raw_dir,
                output_dir=out_b,
                val_fraction=0.1,
                test_fraction=0.1,
                drop_system_prob=0.25,
                seed=42,
            )

            self.assertEqual(meta_a["counts"]["excluded_by_topic"], 4)
            self.assertEqual(meta_a["counts"]["dropped_reserved_tag_collisions"], 1)
            self.assertEqual(meta_a["counts"]["dropped_replacement_chars"], 1)
            self.assertEqual(meta_a["counts"]["duplicates_removed"], 1)
            self.assertEqual(meta_a["counts"]["kept"], 120)
            self.assertGreater(meta_a["counts"]["system_prompts_dropped"], 10)
            self.assertLess(meta_a["counts"]["system_prompts_dropped"], 50)
            self.assertEqual(meta_a["splits"], meta_b["splits"])

            # Check drop_system_prob=0.0 and 1.0 edge cases
            out_zero = root / "prepared_zero"
            meta_zero = prepare_due_chiacchiere_sft.prepare_due_chiacchiere_sft(
                input_path=raw_dir,
                output_dir=out_zero,
                val_fraction=0.1,
                test_fraction=0.1,
                drop_system_prob=0.0,
            )
            self.assertEqual(meta_zero["counts"]["system_prompts_dropped"], 0)

            out_all = root / "prepared_all"
            meta_all = prepare_due_chiacchiere_sft.prepare_due_chiacchiere_sft(
                input_path=raw_dir,
                output_dir=out_all,
                val_fraction=0.1,
                test_fraction=0.1,
                drop_system_prob=1.0,
            )
            self.assertEqual(meta_all["counts"]["system_prompts_dropped"], 120)

            # Tokenize prepared_a splits directly via tokenize_sft.main
            tok_out = root / "tokenized"
            tokenize_sft.main(
                [
                    "--dataset-dir",
                    str(out_a),
                    "--output-dir",
                    str(tok_out),
                    "--tokenizer",
                    str(tok_path),
                    "--context-length",
                    "512",
                ]
            )
            top_meta = json.loads((tok_out / "metadata.json").read_text(encoding="utf-8"))
            total_tokenized = sum(s["examples"] for s in top_meta["splits"].values())
            self.assertEqual(total_tokenized, 120)


class TokenizeSFTFitTurnsTests(unittest.TestCase):
    def test_encode_fit_turns_behavior_and_dataset_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_sft_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))

            short_ex = {"id": "short", "messages": _make_conversation(1, with_system=True, turns=1)}
            full_toks, full_mask, trunc_short = tokenize_sft._encode_sft_example_with_info(
                short_ex, sp, context_length=512, fit_turns=True
            )
            self.assertFalse(trunc_short)
            legacy_toks, legacy_mask = tokenize_sft.encode_sft_example(short_ex, sp, context_length=512)
            self.assertEqual((full_toks, full_mask), (legacy_toks, legacy_mask))

            multi_ex = {"id": "multi", "messages": _make_conversation(2, with_system=True, turns=4)}
            one_turn_only = {"id": "multi", "messages": multi_ex["messages"][:3]}
            full_multi_toks, _ = tokenize_sft.encode_sft_example(multi_ex, sp, context_length=512)
            one_turn_toks, one_turn_mask = tokenize_sft.encode_sft_example(one_turn_only, sp, context_length=512)
            two_turn_only = {"id": "multi", "messages": multi_ex["messages"][:5]}
            two_turn_toks, _ = tokenize_sft.encode_sft_example(two_turn_only, sp, context_length=512)

            # Pick a context length that fits 1 turn cleanly but not 2 turns
            ctx_mid = len(one_turn_toks) + 2
            self.assertLess(ctx_mid, len(two_turn_toks))
            self.assertLess(ctx_mid, len(full_multi_toks))

            with self.assertRaises(tokenize_sft._ContextLengthExceededError):
                tokenize_sft.encode_sft_example(multi_ex, sp, context_length=ctx_mid, fit_turns=False)

            fit_toks, fit_mask, was_truncated = tokenize_sft._encode_sft_example_with_info(
                multi_ex, sp, context_length=ctx_mid, fit_turns=True
            )
            self.assertTrue(was_truncated)
            self.assertEqual(fit_toks, one_turn_toks)
            self.assertEqual(fit_mask, one_turn_mask)
            self.assertEqual(fit_toks[-1], sp.eos_id())
            self.assertEqual(fit_mask[0], 0)
            self.assertEqual(fit_mask[-1], 1)

            # First turn alone exceeding context_length still raises unless skip_overlong=True
            huge_ex = {
                "id": "huge",
                "messages": [
                    {"role": "user", "content": " ".join(["Ciao"] * 40)},
                    {"role": "assistant", "content": " ".join(["risposta"] * 40)},
                ],
            }
            with self.assertRaises(tokenize_sft._ContextLengthExceededError):
                tokenize_sft.encode_sft_example(huge_ex, sp, context_length=ctx_mid, fit_turns=True)

            # End-to-end tokenize_sft.main with --fit-turns --skip-overlong
            splits_dir = root / "splits"
            splits_dir.mkdir()
            for split_name in ("train", "validation", "test"):
                with (splits_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as handle:
                    handle.write(json.dumps(short_ex) + "\n")
                    handle.write(json.dumps(multi_ex) + "\n")
                    handle.write(json.dumps(huge_ex) + "\n")

            tok_out = root / "tok_fit"
            tokenize_sft.main(
                [
                    "--dataset-dir",
                    str(splits_dir),
                    "--output-dir",
                    str(tok_out),
                    "--tokenizer",
                    str(tok_path),
                    "--context-length",
                    str(ctx_mid),
                    "--fit-turns",
                    "--skip-overlong",
                ]
            )
            train_meta = json.loads((tok_out / "train" / "metadata.json").read_text(encoding="utf-8"))
            self.assertTrue(train_meta["fit_turns"])
            self.assertEqual(train_meta["example_count"], 2)
            self.assertEqual(train_meta["truncated_to_fit_turns"], 1)
            self.assertEqual(train_meta["skipped_overlong"], 1)

            dataset = SFTDataset(tok_out / "train", sequence_length=ctx_mid)
            self.assertEqual(len(dataset), 2)


if __name__ == "__main__":
    unittest.main()
