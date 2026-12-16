"""Tests for PavuLLMo's lm-evaluation-harness adapter (PavullmoLM)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lm_eval.api.instance import Instance
import sentencepiece as spm
import torch
import torch.nn.functional as F

from config import ModelConfig, RoPEScalingConfig
from config.serialization import dump_toml
from evaluation.models.pavullmo_lm import (
    PavullmoLM,
    encode_pair,
    encode_with_chat_roles,
    format_chat_prompt,
)
from model import DecoderTransformer
from model.model import RoPE


def _train_tiny_tokenizer(directory: Path) -> Path:
    corpus = directory / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "Roma è la capitale d'Italia e Milano è una grande città.",
                "Il gatto dorme sul tappeto verde della cucina.",
                "Oggi splende il sole sopra le colline emiliane.",
                "Uno due tre quattro cinque sei sette otto nove dieci.",
                "Domani andremo al mare con gli amici di scuola.",
            ]
            * 10
        ),
        encoding="utf-8",
    )
    prefix = directory / "tok"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        vocab_size=320,
        hard_vocab_limit=False,
        model_type="bpe",
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        user_defined_symbols=["<system>", "<user>", "<assistant>"],
    )
    return prefix.with_suffix(".model")


def _save_tiny_checkpoint(run_dir: Path, config: ModelConfig) -> DecoderTransformer:
    torch.manual_seed(7)
    model = DecoderTransformer(config).eval()
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "full_state": False,
            "config_toml": dump_toml({"model": config.to_dict()}),
            "trainer_state": {"model": model.state_dict()},
        },
        run_dir / "checkpoints" / "step_00000010.pt",
    )
    return model


class PavullmoLMTests(unittest.TestCase):
    def test_encode_pair_whitespace_and_chat_template(self):
        with tempfile.TemporaryDirectory() as folder:
            tok_path = _train_tiny_tokenizer(Path(folder))
            tok = spm.SentencePieceProcessor(model_file=str(tok_path))

            ctx_ids, cont_ids = encode_pair(tok, "Roma è ", "la capitale")
            self.assertEqual(ctx_ids[0], tok.bos_id())
            self.assertGreater(len(cont_ids), 0)
            self.assertEqual(
                ctx_ids + cont_ids,
                [tok.bos_id(), *tok.encode("Roma è la capitale", out_type=int)],
            )

            empty_ctx, empty_cont = encode_pair(tok, "", "Milano")
            self.assertEqual(empty_ctx, [tok.bos_id()])
            self.assertEqual(empty_cont, tok.encode("Milano", out_type=int))

            formatted = format_chat_prompt(
                [
                    {"role": "system", "content": "Sei utile."},
                    {"role": "user", "content": "Ciao"},
                ]
            )
            self.assertEqual(formatted, "<system>\nSei utile.\n<user>\nCiao\n<assistant>\n")
            self.assertEqual(
                format_chat_prompt(
                    [
                        {"role": "system", "content": "   "},
                        {"role": "user", "content": "  Ciao  "},
                    ]
                ),
                "<user>\nCiao\n<assistant>\n",
            )

            expected_chatpy_ids = [
                tok.bos_id(),
                tok.piece_to_id("<system>"),
                *tok.encode("\nSei utile.\n", out_type=int),
                tok.piece_to_id("<user>"),
                *tok.encode("\nCiao\n", out_type=int),
                tok.piece_to_id("<assistant>"),
                *tok.encode("\n", out_type=int),
            ]
            self.assertEqual(encode_with_chat_roles(tok, formatted), expected_chatpy_ids)

            chat_ctx, chat_cont = encode_pair(tok, formatted, "Roma")
            self.assertEqual(chat_ctx, expected_chatpy_ids)
            self.assertEqual(
                chat_ctx + chat_cont,
                encode_with_chat_roles(tok, formatted + "Roma"),
            )

    def test_loglikelihood_and_rolling_match_reference_forward_pass(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)
            tok = spm.SentencePieceProcessor(model_file=str(tok_path))

            cfg = ModelConfig(
                vocab_size=tok.vocab_size(),
                n_blocks=2,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=24,
                dropout=0.0,
                qk_norm=True,
                split_qkv_projections=True,
            )
            ref_model = _save_tiny_checkpoint(root / "run", cfg)

            lm = PavullmoLM(
                pretrained=root / "run",
                tokenizer=tok_path,
                device="cpu",
                dtype="float32",
                batch_size=2,
                logits_cache=True,
            )

            pairs = [
                ("Roma è la ", "capitale"),
                ("", "Milano"),
                ("Il gatto dorme sul ", "tappeto verde"),
                ("Roma è la ", "città"),
                ("Domani ", "A"),
                ("Domani ", "B"),
                ("Domani ", "C"),
            ]
            instances = [
                Instance(
                    request_type="loglikelihood",
                    doc={},
                    arguments=pair,
                    idx=i,
                )
                for i, pair in enumerate(pairs)
            ]
            actual = lm.loglikelihood(instances, disable_tqdm=True)
            self.assertEqual(len(actual), len(pairs))

            for (ctx, cont), (actual_lp, actual_greedy) in zip(pairs, actual):
                ctx_ids, cont_ids = encode_pair(tok, ctx, cont)
                combined = (ctx_ids + cont_ids)[-(cfg.seq_len + 1) :]
                inp = torch.tensor(combined[:-1], dtype=torch.long)[None, :]
                with torch.no_grad():
                    logits = ref_model(inp)
                    lps = F.log_softmax(logits.float(), dim=-1)
                slice_lp = lps[0, inp.size(1) - len(cont_ids) : inp.size(1), :]
                target = torch.tensor(cont_ids, dtype=torch.long)
                expected_lp = float(
                    slice_lp.gather(dim=-1, index=target.unsqueeze(-1)).sum().item()
                )
                expected_greedy = bool(torch.equal(slice_lp.argmax(dim=-1), target))
                self.assertAlmostEqual(actual_lp, expected_lp, places=4)
                self.assertEqual(actual_greedy, expected_greedy)

            # Long text exceeding seq_len must stay within RoPE limits during rolling eval.
            long_text = "Roma è la capitale d'Italia e Milano è una grande città. " * 6
            rolling_inst = Instance(
                request_type="loglikelihood_rolling",
                doc={},
                arguments=(long_text,),
                idx=0,
            )
            rolling_scores = lm.loglikelihood_rolling([rolling_inst], disable_tqdm=True)
            self.assertEqual(len(rolling_scores), 1)
            self.assertLess(rolling_scores[0], 0.0)

    def test_generate_until_respects_stop_sequences_and_max_length(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)
            tok = spm.SentencePieceProcessor(model_file=str(tok_path))

            cfg = ModelConfig(
                vocab_size=tok.vocab_size(),
                n_blocks=1,
                embed_dim=16,
                attn_heads=2,
                ffn_dim=32,
                seq_len=16,
                dropout=0.0,
            )
            _save_tiny_checkpoint(root / "run", cfg)

            lm = PavullmoLM(
                pretrained=root / "run",
                tokenizer=tok_path,
                device="cpu",
                dtype="float32",
                batch_size=1,
                max_gen_toks=6,
            )
            # Trigger stop sequence on any generated space or newline if produced,
            # and verify truncation does not raise even on long prompts.
            long_prompt = "Roma è la capitale d'Italia " * 10
            requests = [
                Instance(
                    request_type="generate_until",
                    doc={},
                    arguments=("Roma", {"until": ["\n", " "], "max_gen_toks": 4}),
                    idx=0,
                ),
                Instance(
                    request_type="generate_until",
                    doc={},
                    arguments=(long_prompt, {"until": [], "max_gen_toks": 4}),
                    idx=1,
                ),
            ]
            outputs = lm.generate_until(requests, disable_tqdm=True)
            self.assertEqual(len(outputs), 2)
            self.assertNotIn(" ", outputs[0])
            self.assertNotIn("\n", outputs[0])
            self.assertIsInstance(outputs[1], str)

    def test_rope_none_and_yarn_scaling_forward_and_norm(self):
        import math

        base_cfg = ModelConfig(
            vocab_size=320,
            n_blocks=1,
            embed_dim=128,
            attn_heads=2,
            ffn_dim=256,
            seq_len=4096,
        )
        base_rope = RoPE(base_cfg)
        base_norm_sq = base_rope.rope_cos.pow(2) + base_rope.rope_sin.pow(2)
        self.assertTrue(torch.allclose(base_norm_sq, torch.ones_like(base_norm_sq), atol=1e-5))

        yarn_cfg = ModelConfig(
            vocab_size=320,
            n_blocks=1,
            embed_dim=128,
            attn_heads=2,
            ffn_dim=256,
            seq_len=4096,
            rope_scaling=RoPEScalingConfig(
                kind="yarn",
                original_seq_len=1024,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_factor="auto",
            ),
        )
        yarn_rope = RoPE(yarn_cfg)
        expected_mscale = 0.1 * math.log(4096 / 1024) + 1.0
        yarn_norm_sq = yarn_rope.rope_cos.pow(2) + yarn_rope.rope_sin.pow(2)
        self.assertTrue(
            torch.allclose(
                yarn_norm_sq,
                torch.full_like(yarn_norm_sq, expected_mscale**2),
                atol=1e-5,
            )
        )
        sample = torch.randn(1, 2, 4096, 64)
        rotated = yarn_rope(sample)
        self.assertEqual(rotated.shape, sample.shape)
        self.assertFalse(torch.allclose(rotated, base_rope(sample)))

    def test_kv_cache_matches_unpadded_forward_logits(self):
        torch.manual_seed(11)
        cfg = ModelConfig(
            vocab_size=64,
            n_blocks=2,
            embed_dim=32,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=64,
            seq_len=32,
            dropout=0.0,
            qk_norm=True,
            peri_ln=True,
            peri_ln_init="gpt_scaled",
            split_qkv_projections=True,
            ffn_bias=False,
        )
        model = DecoderTransformer(cfg).eval()

        seq_short = torch.tensor([1, 5, 9, 12], dtype=torch.long)
        seq_long = torch.tensor([1, 7, 13, 19, 23, 29, 31], dtype=torch.long)
        with torch.no_grad():
            ref_short = model(seq_short.unsqueeze(0))[0]
            ref_long = model(seq_long.unsqueeze(0))[0]

            # 1) Single-stream prefill + incremental decode must match full forward logits.
            prefill_logits, kv = model.forward_with_cache(seq_long[:-2].unsqueeze(0))
            torch.testing.assert_close(
                prefill_logits[0], ref_long[:-2], rtol=1e-4, atol=1e-4
            )
            pos = seq_long.numel() - 2
            for idx in (-2, -1):
                step_logits, kv = model.forward_with_cache(
                    seq_long[idx].view(1, 1),
                    past_key_values=kv,
                    position_offset=pos,
                )
                torch.testing.assert_close(
                    step_logits[0, 0], ref_long[idx], rtol=1e-4, atol=1e-4
                )
                pos += 1

            # 2) Left-padded batched prefill + masked step decode must match each row.
            pad_id = 3
            prompt_short = seq_short[:-1]
            prompt_long = seq_long[:-1]
            max_len = prompt_long.numel()
            pad_short = max_len - prompt_short.numel()
            batch_ids = torch.full((2, max_len), pad_id, dtype=torch.long)
            batch_ids[0, pad_short:] = prompt_short
            batch_ids[1] = prompt_long
            valid_mask = torch.tensor(
                [
                    [False] * pad_short + [True] * prompt_short.numel(),
                    [True] * max_len,
                ],
                dtype=torch.bool,
            )
            pos_ids = torch.tensor(
                [
                    [0] * pad_short + list(range(prompt_short.numel())),
                    list(range(max_len)),
                ],
                dtype=torch.long,
            )
            causal = torch.tril(torch.ones((max_len, max_len), dtype=torch.bool))
            eye = torch.eye(max_len, dtype=torch.bool)
            prefill_mask = (
                (causal.unsqueeze(0) & valid_mask.unsqueeze(1))
                | (~valid_mask.unsqueeze(2) & eye.unsqueeze(0))
            ).unsqueeze(1)
            b_logits, b_kv = model.forward_with_cache(
                batch_ids, position_ids=pos_ids, attention_mask=prefill_mask
            )
            torch.testing.assert_close(
                b_logits[0, -1], ref_short[-2], rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                b_logits[1, -1], ref_long[-2], rtol=1e-4, atol=1e-4
            )

            next_tokens = torch.tensor([[seq_short[-1]], [seq_long[-1]]], dtype=torch.long)
            step_pos = torch.tensor(
                [[prompt_short.numel()], [prompt_long.numel()]], dtype=torch.long
            )
            decode_mask = torch.cat(
                (valid_mask, torch.ones((2, 1), dtype=torch.bool)), dim=1
            )[:, None, None, :]
            step_logits, _ = model.forward_with_cache(
                next_tokens,
                past_key_values=b_kv,
                position_ids=step_pos,
                attention_mask=decode_mask,
            )
            torch.testing.assert_close(
                step_logits[0, 0], ref_short[-1], rtol=1e-4, atol=1e-4
            )
            torch.testing.assert_close(
                step_logits[1, 0], ref_long[-1], rtol=1e-4, atol=1e-4
            )

    def test_batched_generate_until_chat_strips_and_stops_on_roles(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)
            tok = spm.SentencePieceProcessor(model_file=str(tok_path))

            cfg = ModelConfig(
                vocab_size=tok.vocab_size(),
                n_blocks=1,
                embed_dim=16,
                attn_heads=2,
                ffn_dim=32,
                seq_len=32,
                dropout=0.0,
            )
            _save_tiny_checkpoint(root / "run", cfg)

            lm = PavullmoLM(
                pretrained=root / "run",
                tokenizer=tok_path,
                device="cpu",
                dtype="float32",
                batch_size=4,
                max_gen_toks=6,
            )
            chat_prompt = format_chat_prompt([{"role": "user", "content": "Ciao"}])
            # Also verify batched different-length chat prompts don't crash and strip whitespace.
            outputs = lm.generate_until(
                [
                    Instance(
                        request_type="generate_until",
                        doc={},
                        arguments=(chat_prompt, {"until": [], "max_gen_toks": 4}),
                        idx=0,
                    ),
                    Instance(
                        request_type="generate_until",
                        doc={},
                        arguments=(
                            format_chat_prompt(
                                [
                                    {"role": "system", "content": "Sei utile."},
                                    {"role": "user", "content": "Roma è bella?"},
                                ]
                            ),
                            {"until": [], "max_gen_toks": 4},
                        ),
                        idx=1,
                    ),
                ],
                disable_tqdm=True,
            )
            self.assertEqual(len(outputs), 2)
            for out in outputs:
                self.assertEqual(out, out.strip())

            # Role tokens must stop decoding immediately in _generate_batch_with_cache.
            user_role_id = tok.piece_to_id("<user>")
            pad_id = tok.pad_id()
            lm.model.forward_with_cache = lambda x, **kwargs: (
                torch.nn.functional.one_hot(
                    torch.full((x.size(0), x.size(1)), user_role_id, dtype=torch.long),
                    num_classes=tok.vocab_size(),
                ).float(),
                [],
            )
            stopped = lm._generate_batch_with_cache(
                [(0, chat_prompt, lm.tok_encode(chat_prompt))],
                max_gen=4,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                stop_sequences=[],
                stop_token_ids={tok.eos_id(), user_role_id},
            )
            self.assertEqual(stopped, [""])
            self.assertEqual(lm._pad_id, pad_id)

            # Active-row compaction: row 0 hits EOS at step 1 while row 1 keeps generating;
            # row 1's output must match running row 1 alone in a single-row batch.
            lm_real = PavullmoLM(
                pretrained=root / "run",
                tokenizer=tok_path,
                device="cpu",
                dtype="float32",
                batch_size=4,
                max_gen_toks=6,
            )
            p0 = "Roma è"
            p1 = "Il gatto dorme sul tappeto"
            solo_out = lm_real.generate_until(
                [Instance(request_type="generate_until", doc={}, arguments=(p1, {"until": [], "max_gen_toks": 4}), idx=0)],
                disable_tqdm=True,
            )[0]

            orig_fwd = lm_real.model.forward_with_cache
            eos_id = tok.eos_id()
            compacted = lm_real._generate_batch_with_cache(
                [
                    (0, p0, lm_real.tok_encode(p0)),
                    (1, p1, lm_real.tok_encode(p1)),
                ],
                max_gen=4,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                stop_sequences=[],
                stop_token_ids={eos_id},
            )
            self.assertEqual(compacted[1], solo_out)

            # Force slot 0 (p0) to emit EOS at step 0, compacting active batch to [p1],
            # and verify p1's decoded suffix from step 1..3 matches solo after step 0.
            calls = {"k": 0}
            seen_batch_sizes: list[int] = []

            def compact_spy(x, **kwargs):
                seen_batch_sizes.append(x.size(0))
                logits, kv = orig_fwd(x, **kwargs)
                if calls["k"] == 0:
                    logits = logits.clone()
                    logits[0, -1, :] = -1e4
                    logits[0, -1, eos_id] = 1e4
                calls["k"] += 1
                return logits, kv

            lm_real.model.forward_with_cache = compact_spy
            compacted_spy = lm_real._generate_batch_with_cache(
                [
                    (0, p0, lm_real.tok_encode(p0)),
                    (1, p1, lm_real.tok_encode(p1)),
                ],
                max_gen=4,
                do_sample=False,
                temperature=0.0,
                top_k=0,
                stop_sequences=[],
                stop_token_ids={eos_id},
            )
            self.assertEqual(compacted_spy[0], "")
            self.assertEqual(compacted_spy[1], solo_out)
            self.assertEqual(seen_batch_sizes, [2, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
