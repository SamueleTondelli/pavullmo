"""Unit and integration tests for StaticKVCache, ChatEngine, and chat_ui."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import sentencepiece as spm
import torch

from components.checkpoint import CheckpointManager
from config import CheckpointConfig, ConfigSFT, ModelConfig, RoPEScalingConfig
from model import DecoderTransformer, StaticKVCache
from pavullmo import chat, chat_ui
from pavullmo.inference import ChatEngine


def _train_italian_test_tokenizer(root: Path) -> Path:
    corpus = root / "corpus.txt"
    lines = [
        "Ciao! Perché oggi fa così caldo in città? È più bello così, già!",
        "Spiegami come funziona la fotosintesi clorofilliana nelle piante verdi.",
        "Sei un assistente AI utile, accurato e naturale. Rispondi in italiano.",
        "L'università di Bologna è una delle più antiche d'Europa.",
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


class StaticKVCacheAndChatUITests(unittest.TestCase):
    def _configs(self) -> list[tuple[str, ModelConfig]]:
        return [
            (
                "baseline",
                ModelConfig(
                    vocab_size=64,
                    n_blocks=2,
                    embed_dim=32,
                    attn_heads=4,
                    num_kv_heads=0,
                    ffn_dim=64,
                    seq_len=24,
                    qk_norm=False,
                    peri_ln=False,
                    split_qkv_projections=False,
                    ffn_bias=True,
                ),
            ),
            (
                "flagship_periln_yarn_gqa",
                ModelConfig(
                    vocab_size=64,
                    n_blocks=3,
                    embed_dim=32,
                    attn_heads=4,
                    num_kv_heads=2,
                    ffn_dim=64,
                    seq_len=32,
                    rope_scaling=RoPEScalingConfig(kind="yarn", original_seq_len=16),
                    initialization="gpt_scaled",
                    qk_norm=True,
                    peri_ln=True,
                    peri_ln_init="gpt_scaled",
                    split_qkv_projections=True,
                    ffn_bias=False,
                ),
            ),
        ]

    def test_kv_cache_exact_parity_cpu(self) -> None:
        torch.manual_seed(123)
        for label, cfg in self._configs():
            with self.subTest(config=label):
                model = DecoderTransformer(cfg).eval()
                tokens = torch.randint(0, cfg.vocab_size, (1, 20), dtype=torch.long)
                with torch.no_grad():
                    ref_logits = model(tokens)

                    # 1. Fresh prefill (0..8) + token-by-token decode (8..20)
                    cache = StaticKVCache.for_model(model, batch_size=1, device=torch.device("cpu"))
                    prefill_len = 8
                    prefill_pos = torch.arange(prefill_len, dtype=torch.long)
                    prefill_logits = model(
                        tokens[:, :prefill_len],
                        kv_cache=cache,
                        cache_pos=prefill_pos,
                    )
                    self.assertTrue(
                        torch.allclose(prefill_logits, ref_logits[:, :prefill_len], atol=1e-5, rtol=1e-4)
                    )

                    last_only = model(
                        tokens[:, :prefill_len],
                        kv_cache=StaticKVCache.for_model(model, batch_size=1, device=torch.device("cpu")),
                        cache_pos=prefill_pos,
                        last_token_only=True,
                    )
                    self.assertEqual(tuple(last_only.shape), (1, 1, cfg.vocab_size))
                    self.assertTrue(
                        torch.allclose(last_only[:, 0], ref_logits[:, prefill_len - 1], atol=1e-5, rtol=1e-4)
                    )

                    for pos in range(prefill_len, tokens.size(1)):
                        step_logits = model(
                            tokens[:, pos : pos + 1],
                            kv_cache=cache,
                            cache_pos=torch.tensor([pos], dtype=torch.long),
                        )
                        self.assertTrue(
                            torch.allclose(step_logits[:, 0], ref_logits[:, pos], atol=1e-5, rtol=1e-4),
                            msg=f"{label}: mismatch at decode pos={pos}",
                        )

                    # 2. Continuation prefill (0..6, then 6..12, then decode 12..20)
                    cache.reset()
                    model(
                        tokens[:, :6],
                        kv_cache=cache,
                        cache_pos=torch.arange(0, 6, dtype=torch.long),
                    )
                    cont_logits = model(
                        tokens[:, 6:12],
                        kv_cache=cache,
                        cache_pos=torch.arange(6, 12, dtype=torch.long),
                    )
                    self.assertTrue(
                        torch.allclose(cont_logits, ref_logits[:, 6:12], atol=1e-5, rtol=1e-4)
                    )
                    for pos in range(12, tokens.size(1)):
                        step_logits = model(
                            tokens[:, pos : pos + 1],
                            kv_cache=cache,
                            cache_pos=torch.tensor([pos], dtype=torch.long),
                        )
                        self.assertTrue(
                            torch.allclose(step_logits[:, 0], ref_logits[:, pos], atol=1e-5, rtol=1e-4),
                            msg=f"{label}: continuation mismatch at pos={pos}",
                        )

                    # 3. Bounds validation
                    with self.assertRaises(ValueError):
                        model(
                            tokens[:, :4],
                            kv_cache=cache,
                            cache_pos=torch.arange(cfg.seq_len - 2, cfg.seq_len + 2, dtype=torch.long),
                        )

    def test_chat_engine_streaming_prefix_reuse_and_cancel(self) -> None:
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_italian_test_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=2,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=128,
                qk_norm=True,
                peri_ln=True,
                peri_ln_init="gpt_scaled",
                split_qkv_projections=True,
                ffn_bias=False,
            )
            model = DecoderTransformer(cfg).eval()
            engine = ChatEngine(model, sp, torch.device("cpu"), compile_decode=False)

            history = [{"role": "user", "content": "Ciao! Perché oggi fa così caldo in città?"}]
            chunks = list(
                engine.stream_reply(
                    history,
                    system_prompt="Sei un assistente utile.",
                    max_new_tokens=10,
                    temperature=0.0,
                )
            )
            self.assertTrue(chunks[-1].done)
            streamed_text = "".join(c.delta for c in chunks).strip()
            sync_text, _, dropped = engine.generate_reply(
                history,
                system_prompt="Sei un assistente utile.",
                max_new_tokens=10,
                temperature=0.0,
            )
            self.assertEqual(dropped, 0)
            self.assertEqual(streamed_text, sync_text)

            # Verify multi-byte UTF-8 byte-fallback characters (e.g. '€', '—') do not emit U+FFFD
            italian_utf8 = "Perché così è più bello — 10€!"
            scripted_ids = [*sp.encode(italian_utf8, out_type=int), sp.eos_id()]
            scripted_iter = iter(scripted_ids)
            with patch(
                "pavullmo.inference.sample_next_token",
                side_effect=lambda *args, **kwargs: next(scripted_iter),
            ):
                utf8_chunks = list(
                    engine.stream_reply(
                        history,
                        system_prompt="Sei un assistente utile.",
                        max_new_tokens=len(scripted_ids) + 2,
                        temperature=0.0,
                    )
                )
            for chunk in utf8_chunks:
                self.assertNotIn("\ufffd", chunk.delta)
            self.assertEqual("".join(c.delta for c in utf8_chunks).strip(), italian_utf8)
            self.assertEqual(utf8_chunks[-1].finish_reason, "stop")

            # Turn 2 triggers prefix reuse; compare against fresh reset cache
            turn2 = [
                *history,
                {"role": "assistant", "content": sync_text},
                {"role": "user", "content": "Spiegami ancora."},
            ]
            reused_reply, _, _ = engine.generate_reply(
                turn2,
                system_prompt="Sei un assistente utile.",
                max_new_tokens=8,
                temperature=0.0,
            )
            engine.reset_cache()
            fresh_reply, _, _ = engine.generate_reply(
                turn2,
                system_prompt="Sei un assistente utile.",
                max_new_tokens=8,
                temperature=0.0,
            )
            self.assertEqual(reused_reply, fresh_reply)

            # Cancellation stops cleanly and preserves cache/prefix invariant
            cancel_event = threading.Event()
            seen_deltas: list[str] = []
            last_chunk = None
            cancel_ids = sp.encode("uno due tre quattro cinque sei sette otto", out_type=int)
            cancel_iter = iter([*cancel_ids, sp.eos_id()])
            with patch(
                "pavullmo.inference.sample_next_token",
                side_effect=lambda *args, **kwargs: next(cancel_iter),
            ):
                for chunk in engine.stream_reply(
                    history,
                    system_prompt="Sei un assistente utile.",
                    max_new_tokens=20,
                    temperature=0.0,
                    cancel_event=cancel_event,
                ):
                    if chunk.delta:
                        seen_deltas.append(chunk.delta)
                    last_chunk = chunk
                    if chunk.generated_tokens >= 2 and not chunk.done:
                        cancel_event.set()
            assert last_chunk is not None
            self.assertTrue(last_chunk.done)
            self.assertEqual(last_chunk.finish_reason, "cancelled")
            self.assertLessEqual(last_chunk.generated_tokens, 3)

    def test_stream_reply_preserves_autocast_across_yield(self) -> None:
        torch.manual_seed(13)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_italian_test_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=2,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=128,
                qk_norm=True,
                peri_ln=True,
                peri_ln_init="gpt_scaled",
                split_qkv_projections=True,
                ffn_bias=False,
            )
            model = DecoderTransformer(cfg).eval()
            engine = ChatEngine(model, sp, torch.device("cpu"), compile_decode=False)
            engine.kv_cache = StaticKVCache.for_model(
                model,
                batch_size=1,
                device=torch.device("cpu"),
                dtype=torch.bfloat16,
            )

            autocast_states: list[bool] = []
            hook = model.register_forward_pre_hook(
                lambda _mod, _inputs: autocast_states.append(torch.is_autocast_enabled("cpu"))
            )
            try:
                expected = "Ecco le principali attrazioni di Bologna!"
                scripted_ids = [*sp.encode(expected, out_type=int), sp.eos_id()]
                scripted_iter = iter(scripted_ids)
                history = [{"role": "user", "content": "Quali sono le attrazioni di Bologna?"}]
                with (
                    patch.object(
                        engine,
                        "_autocast_context",
                        side_effect=lambda: torch.autocast(device_type="cpu", dtype=torch.bfloat16),
                    ),
                    patch(
                        "pavullmo.inference.sample_next_token",
                        side_effect=lambda *args, **kwargs: next(scripted_iter),
                    ),
                ):
                    chunks = list(
                        engine.stream_reply(
                            history,
                            system_prompt="Sei un assistente utile.",
                            max_new_tokens=len(scripted_ids) + 2,
                            temperature=0.0,
                        )
                    )
            finally:
                hook.remove()

            self.assertTrue(chunks[-1].done)
            self.assertEqual(chunks[-1].finish_reason, "stop")
            self.assertEqual("".join(c.delta for c in chunks).strip(), expected)
            self.assertGreaterEqual(len(autocast_states), 4)
            self.assertTrue(all(autocast_states), f"autocast dropped across yield: {autocast_states}")

    def test_stream_reply_does_not_duplicate_first_char_after_leading_newline(self) -> None:
        torch.manual_seed(17)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_italian_test_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            nl_id = sp.piece_to_id("<0x0A>")
            self.assertGreaterEqual(nl_id, 0)
            word_ids = sp.encode("Bologna!", out_type=int)
            self.assertGreaterEqual(len(word_ids), 2)

            cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=1,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=64,
            )
            model = DecoderTransformer(cfg).eval()
            engine = ChatEngine(model, sp, torch.device("cpu"), compile_decode=False)

            scripted_ids = [nl_id, *word_ids, sp.eos_id()]
            scripted_iter = iter(scripted_ids)
            with patch(
                "pavullmo.inference.sample_next_token",
                side_effect=lambda *args, **kwargs: next(scripted_iter),
            ):
                chunks = list(
                    engine.stream_reply(
                        [{"role": "user", "content": "Dove si trova?"}],
                        system_prompt="Sei un assistente utile.",
                        max_new_tokens=len(scripted_ids) + 2,
                        temperature=0.0,
                    )
                )

            expected = sp.decode(scripted_ids[:-1]).strip()
            streamed = "".join(chunk.delta for chunk in chunks)
            self.assertEqual(streamed, expected)
            self.assertFalse(streamed.startswith("BB"))

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "CUDA with BF16 support required for compiled CUDA graph test",
    )
    def test_cuda_compiled_kv_cache_parity(self) -> None:
        torch.manual_seed(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_italian_test_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=2,
                embed_dim=64,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=128,
                seq_len=128,
                rope_scaling=RoPEScalingConfig(kind="yarn", original_seq_len=64),
                qk_norm=True,
                peri_ln=True,
                peri_ln_init="gpt_scaled",
                split_qkv_projections=True,
                ffn_bias=False,
            )
            device = torch.device("cuda")
            model = DecoderTransformer(cfg).to(device).eval()

            compiled_engine = ChatEngine(
                model,
                sp,
                device,
                compile_decode=True,
                compile_mode="reduce-overhead",
            )
            self.assertTrue(compiled_engine.compiled)

            eager_engine = ChatEngine(model, sp, device, compile_decode=False)

            turn1 = [{"role": "user", "content": "Ciao come stai?"}]
            reply1_compiled, _, _ = compiled_engine.generate_reply(
                turn1, max_new_tokens=12, temperature=0.0
            )
            reply1_eager, _, _ = eager_engine.generate_reply(
                turn1, max_new_tokens=12, temperature=0.0
            )
            self.assertEqual(reply1_compiled, reply1_eager)

            # Second turn exercises prefix reuse + CUDA graph replay
            turn2 = [
                *turn1,
                {"role": "assistant", "content": reply1_compiled},
                {"role": "user", "content": "Dimmi di più."},
            ]
            reply2_compiled, _, _ = compiled_engine.generate_reply(
                turn2, max_new_tokens=12, temperature=0.0
            )
            reply2_eager, _, _ = eager_engine.generate_reply(
                turn2, max_new_tokens=12, temperature=0.0
            )
            self.assertEqual(reply2_compiled, reply2_eager)

            # Explicit multi-yield streaming check under BF16 autocast + StaticKVCache
            streamed_text = "Ecco le principali attrazioni di Bologna!"
            stream_ids = [*sp.encode(streamed_text, out_type=int), sp.eos_id()]
            turn_stream = [{"role": "user", "content": "Consigliami Bologna."}]
            compiled_engine.reset_cache()
            eager_engine.reset_cache()
            with patch(
                "pavullmo.inference.sample_next_token",
                side_effect=lambda *args, **kwargs: next(compiled_iter),
            ):
                compiled_iter = iter(stream_ids)
                compiled_chunks = list(
                    compiled_engine.stream_reply(
                        turn_stream,
                        max_new_tokens=len(stream_ids) + 2,
                        temperature=0.0,
                    )
                )
            with patch(
                "pavullmo.inference.sample_next_token",
                side_effect=lambda *args, **kwargs: next(eager_iter),
            ):
                eager_iter = iter(stream_ids)
                eager_chunks = list(
                    eager_engine.stream_reply(
                        turn_stream,
                        max_new_tokens=len(stream_ids) + 2,
                        temperature=0.0,
                    )
                )
            self.assertEqual("".join(c.delta for c in compiled_chunks).strip(), streamed_text)
            self.assertEqual("".join(c.delta for c in eager_chunks).strip(), streamed_text)
            self.assertGreaterEqual(len(eager_chunks), 4)

    def test_chat_ui_http_endpoints(self) -> None:
        torch.manual_seed(19)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_italian_test_tokenizer(root)
            sp = spm.SentencePieceProcessor(model_file=str(tok_path))
            cfg = ModelConfig(
                vocab_size=sp.vocab_size(),
                n_blocks=2,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=128,
                qk_norm=True,
                peri_ln=True,
                split_qkv_projections=True,
                ffn_bias=False,
            )
            model = DecoderTransformer(cfg).eval()
            sft_cfg = ConfigSFT(name="ui_smoke", model=cfg)
            run_dir = root / "runs" / "ui_smoke"
            sft_cfg.save(run_dir / "config.toml")
            trainer = SimpleNamespace(
                config=sft_cfg,
                global_step=10,
                source_checkpoint="",
                state_dict=lambda: {"model": model.state_dict()},
            )
            CheckpointManager(
                CheckpointConfig(save_training_state=False), run_dir / "checkpoints"
            ).save(trainer)

            engine = ChatEngine.from_paths(
                run_dir, tok_path, device=torch.device("cpu"), compile_decode=False
            )
            server = chat_ui.create_server(
                engine, host="127.0.0.1", port=0, title="Test UI"
            )
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base_url = f"http://127.0.0.1:{port}"

            try:
                with urllib.request.urlopen(f"{base_url}/") as resp:
                    self.assertEqual(resp.status, 200)
                    html = resp.read().decode("utf-8")
                    self.assertIn("Test UI", html)

                with urllib.request.urlopen(f"{base_url}/health") as resp:
                    self.assertEqual(json.loads(resp.read().decode("utf-8")), {"status": "ok"})

                with urllib.request.urlopen(f"{base_url}/api/info") as resp:
                    info = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(info["model_name"], "ui_smoke")
                    self.assertEqual(info["seq_len"], 128)
                    self.assertFalse(info["compiled"])

                with urllib.request.urlopen(f"{base_url}/v1/models") as resp:
                    models = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(models["data"][0]["id"], "ui_smoke")

                # /api/chat SSE stream
                req = urllib.request.Request(
                    f"{base_url}/api/chat",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps(
                        {
                            "messages": [{"role": "user", "content": "Ciao!"}],
                            "temperature": 0.0,
                            "max_new_tokens": 6,
                        }
                    ).encode("utf-8"),
                )
                with urllib.request.urlopen(req) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_sse = resp.read().decode("utf-8")
                frames = [
                    json.loads(line[5:].strip())
                    for line in raw_sse.splitlines()
                    if line.startswith("data:")
                ]
                self.assertTrue(frames)
                self.assertTrue(frames[-1]["done"])
                self.assertIn(frames[-1]["finish_reason"], {"stop", "length"})

                # /v1/chat/completions non-streaming
                req_oai = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps(
                        {
                            "model": "ui_smoke",
                            "messages": [
                                {"role": "system", "content": "Sei utile."},
                                {"role": "user", "content": "Ciao!"},
                            ],
                            "temperature": 0.0,
                            "max_tokens": 6,
                            "stream": False,
                        }
                    ).encode("utf-8"),
                )
                with urllib.request.urlopen(req_oai) as resp:
                    oai_payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(oai_payload["object"], "chat.completion")
                self.assertEqual(oai_payload["choices"][0]["message"]["role"], "assistant")

                # /v1/chat/completions streaming
                req_oai_stream = urllib.request.Request(
                    f"{base_url}/v1/chat/completions",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps(
                        {
                            "model": "ui_smoke",
                            "messages": [{"role": "user", "content": "Ciao!"}],
                            "temperature": 0.0,
                            "max_tokens": 5,
                            "stream": True,
                        }
                    ).encode("utf-8"),
                )
                with urllib.request.urlopen(req_oai_stream) as resp:
                    oai_sse = resp.read().decode("utf-8")
                self.assertIn("data: [DONE]", oai_sse)

                # Invalid payload returns 400
                bad_req = urllib.request.Request(
                    f"{base_url}/api/chat",
                    method="POST",
                    headers={"Content-Type": "application/json"},
                    data=json.dumps({"messages": []}).encode("utf-8"),
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
