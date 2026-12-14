"""Offline unit tests for src/pavullmo/chat.py."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import sentencepiece as spm
import torch

from components.checkpoint import CheckpointManager
from config import CheckpointConfig, ConfigSFT, ModelConfig
from model import DecoderTransformer
from pavullmo import chat

_SFT_DATASET_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DATASET_DIR))
import tokenize_sft


def _train_tiny_chat_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao come stai oggi tutto bene grazie mille per la risposta.",
        "Spiegami come funziona la fotosintesi clorofilliana nelle piante.",
        "Sei un assistente AI utile, accurato e naturale in italiano.",
        "Questa conversazione ha diversi turni di prova in italiano.",
    ] * 15
    corpus.write_text("\n".join(lines) + "\n", encoding="utf-8")
    prefix = root / "tokenizer"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=320,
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


class _StubModel(torch.nn.Module):
    """Minimal autoregressive stub returning predetermined logits per step."""

    def __init__(self, vocab_size: int, step_tokens: list[int]) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.step_tokens = list(step_tokens)
        self.calls = 0

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch, seq_len = input_ids.shape
        logits = torch.full((batch, seq_len, self.vocab_size), -50.0, dtype=torch.float32)
        target_id = self.step_tokens[min(self.calls, len(self.step_tokens) - 1)]
        logits[:, -1, target_id] = 50.0
        self.calls += 1
        return logits


class ChatUnitTests(unittest.TestCase):
    def test_prompt_ids_match_tokenize_sft_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_chat_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            special_ids = chat.validate_chat_tokenizer(sp, sp.vocab_size())

            for system_prompt in (None, "Sei un assistente utile."):
                with self.subTest(system_prompt=system_prompt):
                    history = [
                        {"role": "user", "content": "Ciao come stai?"},
                        {"role": "assistant", "content": "Tutto bene grazie."},
                        {"role": "user", "content": "Spiegami la fotosintesi."},
                    ]
                    full_messages = []
                    if system_prompt:
                        full_messages.append({"role": "system", "content": system_prompt})
                    full_messages.extend(history)
                    full_messages.append({"role": "assistant", "content": "Ecco."})

                    full_ids, _ = tokenize_sft.encode_sft_example(
                        {"id": "t1", "messages": full_messages}, sp, context_length=512
                    )
                    prompt_ids = chat.build_chat_prompt_ids(
                        sp, special_ids, history, system_prompt=system_prompt
                    )
                    # Prompt must end with <assistant> and equal the exact prefix before assistant reply tokens
                    self.assertEqual(prompt_ids[-1], special_ids["assistant"])
                    self.assertEqual(full_ids[: len(prompt_ids)], prompt_ids)

    def test_trim_history_drops_oldest_turns_and_rejects_overlong_current_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_chat_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            special_ids = chat.validate_chat_tokenizer(sp, sp.vocab_size())

            history = [
                {"role": "user", "content": "Primo turno domanda abbastanza lunga in italiano."},
                {"role": "assistant", "content": "Primo turno risposta abbastanza lunga in italiano."},
                {"role": "user", "content": "Secondo turno domanda breve."},
                {"role": "assistant", "content": "Secondo turno risposta breve."},
                {"role": "user", "content": "Terza domanda."},
            ]
            last_only = chat.build_chat_prompt_ids(sp, special_ids, history[-1:])
            two_turns = chat.build_chat_prompt_ids(sp, special_ids, history[2:])
            full_len = len(chat.build_chat_prompt_ids(sp, special_ids, history))
            seq_len = len(two_turns) + 2
            self.assertLess(seq_len, full_len)

            trimmed, prompt_ids, dropped = chat.trim_history_to_fit(
                sp, special_ids, history, sequence_length=seq_len
            )
            self.assertEqual(dropped, 1)
            self.assertEqual(trimmed, history[2:])
            self.assertLess(len(prompt_ids), seq_len)

            with self.assertRaises(ValueError):
                chat.trim_history_to_fit(
                    sp, special_ids, history[-1:], sequence_length=len(last_only)
                )

    def test_sampling_controls_and_blocking(self) -> None:
        logits = torch.tensor([1.0, 5.0, 4.0, -2.0, 0.5], dtype=torch.float32)

        # Greedy picks argmax excluding blocked IDs
        tok = chat.sample_next_token(
            logits,
            blocked_ids={1},
            generated_ids=[],
            temperature=0.0,
            top_k=50,
            top_p=0.9,
            repetition_penalty=1.0,
        )
        self.assertEqual(tok, 2)

        # Repetition penalty reduces logit of token 2 (4.0 / 2.5 = 1.6 < 2.0? Use logits with closer gap)
        logits_rep = torch.tensor([0.0, 3.0, 2.5, -2.0], dtype=torch.float32)
        tok_rep = chat.sample_next_token(
            logits_rep,
            blocked_ids=set(),
            generated_ids=[1],
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=2.0,
        )
        self.assertEqual(tok_rep, 2)

        # Top-k=1 + top-p=0.5 still returns valid non-blocked token deterministically
        gen = torch.Generator().manual_seed(0)
        tok_sampled = chat.sample_next_token(
            logits,
            blocked_ids={1},
            generated_ids=[],
            temperature=0.7,
            top_k=1,
            top_p=0.5,
            repetition_penalty=1.0,
            generator=gen,
        )
        self.assertEqual(tok_sampled, 2)

    def test_generate_reply_stops_on_eos_and_user_and_never_emits_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_chat_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            special_ids = chat.validate_chat_tokenizer(sp, sp.vocab_size())
            hello_ids = sp.encode("Ciao", out_type=int)
            self.assertTrue(hello_ids)

            for stop_key in ("eos", "user"):
                with self.subTest(stop_key=stop_key):
                    stub = _StubModel(
                        sp.vocab_size(), [*hello_ids, special_ids[stop_key], *hello_ids]
                    )
                    reply, _, dropped = chat.generate_reply(
                        stub,  # type: ignore[arg-type]
                        sp,
                        special_ids,
                        [{"role": "user", "content": "Ciao"}],
                        torch.device("cpu"),
                        sequence_length=64,
                        max_new_tokens=16,
                        temperature=0.0,
                    )
                    self.assertEqual(dropped, 0)
                    self.assertEqual(reply, "Ciao")
                    self.assertEqual(stub.calls, len(hello_ids) + 1)

            # Even if model prefers <assistant>, blocking prevents emitting it and picks next token
            logits = torch.full((sp.vocab_size(),), -10.0, dtype=torch.float32)
            logits[special_ids["assistant"]] = 100.0
            logits[special_ids["system"]] = 90.0
            logits[hello_ids[0]] = 10.0
            chosen = chat.sample_next_token(
                logits,
                blocked_ids={
                    special_ids["unk"],
                    special_ids["bos"],
                    special_ids["pad"],
                    special_ids["system"],
                    special_ids["assistant"],
                },
                generated_ids=[],
                temperature=0.0,
                top_k=50,
                top_p=0.9,
                repetition_penalty=1.0,
            )
            self.assertEqual(chosen, hello_ids[0])

    def test_resolve_paths_and_cli_single_prompt_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_chat_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))

            model_cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=1,
                embed_dim=16,
                attn_heads=4,
                ffn_dim=32,
                seq_len=128,
                dropout=0.0,
            )
            model = DecoderTransformer(model_cfg).eval()
            sft_cfg = ConfigSFT(name="chat_test", model=model_cfg)
            run_dir = root / "runs" / "chat_test"
            sft_cfg.save(run_dir / "config.toml")
            trainer = SimpleNamespace(
                config=sft_cfg,
                global_step=4,
                source_checkpoint="",
                state_dict=lambda: {"model": model.state_dict()},
            )
            ckpt_path = CheckpointManager(
                CheckpointConfig(save_training_state=False), run_dir / "checkpoints"
            ).save(trainer)

            self.assertEqual(chat.resolve_model_and_checkpoint(run_dir, None), (run_dir, None))
            self.assertEqual(
                chat.resolve_model_and_checkpoint(ckpt_path, None), (ckpt_path.parent, ckpt_path)
            )
            with self.assertRaises(ValueError):
                chat.resolve_model_and_checkpoint(ckpt_path, ckpt_path)

            # Test CLI via run directory and via direct .pt checkpoint path
            for target in (run_dir, ckpt_path):
                stdout = io.StringIO()
                with patch("sys.stdout", stdout):
                    rc = chat.main(
                        [
                            str(target),
                            str(tok_path),
                            "--default-system",
                            "--prompt",
                            "Ciao come stai?",
                            "--temperature",
                            "0",
                            "--max-new-tokens",
                            "6",
                            "--device",
                            "cpu",
                        ]
                    )
                self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
