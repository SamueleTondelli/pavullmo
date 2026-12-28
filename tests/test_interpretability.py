"""Unit and end-to-end tests for src/interpretability/."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import sentencepiece as spm
import torch

from config import ModelConfig, PretrainingConfig
from model import DecoderTransformer
from src.interpretability import (
    ActivationCache,
    BatchTokenizer,
    LRProbe,
    MMProbe,
    ProbingModel,
    causal_intervention,
    compute_direction_cosine_matrix,
    compute_generalization_matrix,
    eval_model,
    get_act_name,
    get_pca_components,
    layer_sweep_accuracy,
    linear_probe,
    split_and_center,
)


def _train_tiny_tokenizer(root: Path, vocab_size: int = 320) -> Path:
    corpus = root / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "Roma e la capitale d Italia.",
                "Parigi e la capitale della Francia.",
                "Milano e in Lombardia.",
                "Berlino e in Germania.",
                "Due e maggiore di uno.",
                "Cinque e minore di tre.",
                "La terra e un pianeta.",
                "Il sole e una stella.",
            ]
            * 10
        )
        + "\n",
        encoding="utf-8",
    )
    prefix = root / "tok"
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(prefix),
        model_type="bpe",
        vocab_size=vocab_size,
        character_coverage=1.0,
        byte_fallback=True,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
    )
    return prefix.with_suffix(".model")


def _assert_no_hooks_attached(tc: unittest.TestCase, model: torch.nn.Module) -> None:
    for name, module in model.named_modules():
        tc.assertEqual(len(module._forward_hooks), 0, f"leaked forward hook on {name}")
        tc.assertEqual(len(module._forward_pre_hooks), 0, f"leaked pre hook on {name}")


class InterpretabilityAdapterTests(unittest.TestCase):
    def _make_models(self) -> list[tuple[str, DecoderTransformer]]:
        standard = ModelConfig(
            vocab_size=320,
            n_blocks=3,
            embed_dim=16,
            attn_heads=4,
            ffn_dim=32,
            seq_len=32,
            dropout=0.0,
        )
        modern = ModelConfig(
            vocab_size=320,
            n_blocks=3,
            embed_dim=16,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=32,
            seq_len=32,
            dropout=0.0,
            qk_norm=True,
            peri_ln=True,
            peri_ln_init="gpt_scaled",
            split_qkv_projections=True,
            ffn_bias=False,
        )
        torch.manual_seed(0)
        return [
            ("standard_pre_ln", DecoderTransformer(standard)),
            ("peri_ln_qk_norm_gqa", DecoderTransformer(modern)),
        ]

    def test_get_act_name(self) -> None:
        self.assertEqual(get_act_name("embed"), "hook_embed")
        self.assertEqual(get_act_name("ln_final"), "hook_ln_final")
        self.assertEqual(get_act_name("resid_post", 2), "blocks.2.hook_resid_post")
        self.assertEqual(get_act_name("resid_mid", 0), "blocks.0.hook_resid_mid")
        self.assertEqual(get_act_name("blocks.1.hook_attn_out"), "blocks.1.hook_attn_out")
        with self.assertRaises(ValueError):
            get_act_name("resid_post")
        with self.assertRaises(ValueError):
            get_act_name("unknown_hook", 0)

    def test_batch_tokenizer_padding_and_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = _train_tiny_tokenizer(Path(tmp))
            tok = BatchTokenizer.from_file(tok_path)
            ids, mask = tok.encode_batch(
                ["Roma.", "Parigi e la capitale della Francia."],
                max_length=32,
                add_bos=True,
            )
            self.assertEqual(ids.shape, mask.shape)
            self.assertEqual(ids.size(0), 2)
            self.assertTrue((ids[:, 0] == tok.bos_id).all())
            # Shorter first row must be right-padded with pad_id and masked with 0.
            short_len = int(mask[0].sum().item())
            self.assertLess(short_len, ids.size(1))
            self.assertTrue((ids[0, short_len:] == tok.pad_id).all())
            self.assertTrue((mask[0, short_len:] == 0).all())
            self.assertTrue((mask[0, :short_len] == 1).all())

            truncated, trunc_mask = tok.encode_batch(
                ["Parigi e la capitale della Francia."],
                max_length=4,
                truncate=True,
            )
            self.assertEqual(truncated.shape, (1, 4))
            self.assertEqual(trunc_mask.shape, (1, 4))
            with self.assertRaises(ValueError):
                tok.encode_batch(
                    ["Parigi e la capitale della Francia."],
                    max_length=4,
                    truncate=False,
                )

    def test_run_with_cache_matches_manual_forward_and_supports_tuple_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = _train_tiny_tokenizer(Path(tmp))
            tok = BatchTokenizer.from_file(tok_path)
            input_ids = torch.tensor([[1, 5, 7, 9, 11]], dtype=torch.long)

            for label, model in self._make_models():
                with self.subTest(arch=label):
                    prober = ProbingModel(model, tok, torch.device("cpu"))
                    names = [
                        "embed",
                        "ln_final",
                        *[get_act_name(p, i) for i in range(3) for p in ("resid_pre", "resid_mid", "resid_post", "attn_out", "mlp_out")],
                    ]
                    logits, cache = prober.run_with_cache(input_ids, names_filter=names, use_bf16=False)
                    self.assertIsInstance(cache, ActivationCache)
                    self.assertIsNotNone(logits)
                    _assert_no_hooks_attached(self, model)

                    # Manual forward verification.
                    with torch.inference_mode():
                        x = model.embeddings(input_ids)
                        self.assertTrue(torch.allclose(cache["hook_embed"], x, atol=1e-5))
                        for i, layer in enumerate(model.layers):
                            self.assertTrue(torch.allclose(cache["resid_pre", i], x, atol=1e-5))
                            attn_out = layer.attn_residual(x, layer_idx=i)
                            self.assertTrue(torch.allclose(cache["attn_out", i], attn_out, atol=1e-5))
                            x = x + attn_out
                            self.assertTrue(torch.allclose(cache["resid_mid", i], x, atol=1e-5))
                            mlp_out = layer.ffn_residual(x)
                            self.assertTrue(torch.allclose(cache["mlp_out", i], mlp_out, atol=1e-5))
                            x = x + mlp_out
                            self.assertTrue(torch.allclose(cache["resid_post", i], x, atol=1e-5))
                            self.assertTrue(torch.allclose(cache[f"blocks.{i}.hook_resid_post"], x, atol=1e-5))
                        x = model.norm(x)
                        self.assertTrue(torch.allclose(cache["hook_ln_final"], x, atol=1e-5))
                        expected_logits = torch.nn.functional.linear(x, model.embeddings.weight, bias=None)
                        self.assertTrue(torch.allclose(logits, expected_logits, atol=1e-5))

    def test_stop_at_layer_skips_later_layers_and_cleans_up_on_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = _train_tiny_tokenizer(Path(tmp))
            tok = BatchTokenizer.from_file(tok_path)
            _, model = self._make_models()[0]
            prober = ProbingModel(model, tok, torch.device("cpu"))
            input_ids = torch.tensor([[1, 5, 7, 9]], dtype=torch.long)

            called_layer_1 = False

            def _sentinel(_mod, _args, _out):
                nonlocal called_layer_1
                called_layer_1 = True

            handle = model.layers[1].register_forward_hook(_sentinel)
            try:
                logits, cache = prober.run_with_cache(
                    input_ids,
                    names_filter=[get_act_name("resid_post", 0)],
                    stop_at_layer=1,
                    use_bf16=False,
                )
            finally:
                handle.remove()

            self.assertIsNone(logits)
            self.assertFalse(called_layer_1)
            self.assertIn(("resid_post", 0), cache)
            _assert_no_hooks_attached(self, model)

            def _boom(_act: torch.Tensor, _name: str) -> torch.Tensor:
                raise RuntimeError("boom")

            with self.assertRaisesRegex(RuntimeError, "boom"):
                prober.run_with_hooks(
                    input_ids,
                    fwd_hooks=[(get_act_name("resid_post", 0), _boom)],
                    use_bf16=False,
                )
            _assert_no_hooks_attached(self, model)

    def test_run_with_hooks_modifies_logits_temporarily(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = _train_tiny_tokenizer(Path(tmp))
            tok = BatchTokenizer.from_file(tok_path)
            _, model = self._make_models()[1]
            prober = ProbingModel(model, tok, torch.device("cpu"))
            input_ids = torch.tensor([[1, 5, 7, 9]], dtype=torch.long)

            baseline = prober.run_with_hooks(input_ids, fwd_hooks=(), use_bf16=False)
            steered = prober.run_with_hooks(
                input_ids,
                fwd_hooks=[(get_act_name("resid_post", 1), lambda act, _name: act + 2.5)],
                use_bf16=False,
            )
            after = prober.run_with_hooks(input_ids, fwd_hooks=(), use_bf16=False)
            self.assertIsNotNone(baseline)
            self.assertIsNotNone(steered)
            self.assertIsNotNone(after)
            self.assertFalse(torch.allclose(baseline, steered))
            self.assertTrue(torch.allclose(baseline, after, atol=1e-6))
            _assert_no_hooks_attached(self, model)

    def test_extract_activations_matches_unpadded_single_forward(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_path = _train_tiny_tokenizer(Path(tmp))
            tok = BatchTokenizer.from_file(tok_path)
            statements = ["Roma.", "Parigi e la capitale della Francia.", "Milano e in Lombardia."]
            for label, model in self._make_models():
                with self.subTest(arch=label):
                    prober = ProbingModel(model, tok, torch.device("cpu"))
                    batched = prober.extract_activations(
                        statements,
                        layers=[0, 2],
                        batch_size=3,
                        use_bf16=False,
                    )
                    self.assertEqual(batched[0].shape, (3, 16))
                    self.assertEqual(batched[0].dtype, torch.float32)
                    self.assertEqual(batched[0].device.type, "cpu")
                    for idx, stmt in enumerate(statements):
                        single = prober.extract_activations(
                            [stmt],
                            layers=[0, 2],
                            batch_size=1,
                            use_bf16=False,
                        )
                        self.assertTrue(torch.allclose(batched[0][idx], single[0][0], atol=1e-5))
                        self.assertTrue(torch.allclose(batched[2][idx], single[2][0], atol=1e-5))
                    _assert_no_hooks_attached(self, model)


class InterpretabilityProbesTests(unittest.TestCase):
    def _synthetic_clusters(self, n: int = 160, d: int = 12, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        labels = torch.cat([torch.zeros(n // 2), torch.ones(n // 2)])
        direction = torch.zeros(d)
        direction[0] = 3.0
        direction[1] = 2.0
        noise = torch.randn((n, d), generator=gen) * 0.6
        acts = noise + (labels.unsqueeze(1) - 0.5) * direction.unsqueeze(0)
        return acts, labels

    def test_pca_components_orthonormal_and_recover_signal(self) -> None:
        gen = torch.Generator().manual_seed(123)
        x = torch.randn((200, 6), generator=gen)
        x[:, 0] *= 10.0
        x[:, 1] *= 5.0
        pcs, pct = get_pca_components(x, k=2, device="cpu")
        self.assertEqual(pcs.shape, (6, 2))
        self.assertEqual(len(pct), 2)
        self.assertLessEqual(sum(pct), 100.0 + 1e-4)
        self.assertTrue(torch.allclose(pcs.t() @ pcs, torch.eye(2), atol=1e-5))
        self.assertGreater(abs(float(pcs[0, 0].item())), 0.95)
        self.assertGreater(pct[0], pct[1])

    def test_mm_probe_fit_iid_and_validation(self) -> None:
        acts, labels = self._synthetic_clusters()
        tr_a, te_a, tr_l, te_l = split_and_center(acts, labels, train_frac=0.8, seed=42)
        probe = MMProbe.from_data(tr_a, tr_l, compute_device="cpu")
        acc = (probe.pred(te_a) == te_l).float().mean().item()
        acc_iid = (probe.pred(te_a, iid=True, compute_device="cpu") == te_l).float().mean().item()
        self.assertGreater(acc, 0.95)
        self.assertGreater(acc_iid, 0.95)
        self.assertEqual(probe.direction.device, tr_a.device)

        with self.assertRaises(ValueError):
            MMProbe.from_data(tr_a, torch.ones_like(tr_l), compute_device="cpu")

    def test_lr_probe_fit_constant_column_and_state_dict(self) -> None:
        acts, labels = self._synthetic_clusters()
        acts[:, -1] = 42.0  # Constant feature column must not cause NaN.
        tr_a, te_a, tr_l, te_l = split_and_center(acts, labels, train_frac=0.8, seed=42, center=False)
        probe = LRProbe.from_data(tr_a, tr_l, C=0.1, seed=42)
        acc = (probe.pred(te_a) == te_l).float().mean().item()
        self.assertGreater(acc, 0.95)
        self.assertTrue(torch.isfinite(probe.direction).all())

        reloaded = LRProbe(
            acts.size(1),
            scaler_mean=torch.zeros(acts.size(1)),
            scaler_scale=torch.ones(acts.size(1)),
        )
        reloaded.load_state_dict(probe.state_dict())
        self.assertTrue(torch.allclose(probe(te_a), reloaded(te_a), atol=1e-6))

    def test_sweep_generalization_and_cosine_matrices(self) -> None:
        acts_a, labels_a = self._synthetic_clusters(seed=1)
        acts_b, labels_b = self._synthetic_clusters(seed=2)
        noisy = torch.randn_like(acts_a)

        sweep = layer_sweep_accuracy({0: noisy, 1: acts_a}, labels_a, seed=42, probe_kind="mm")
        self.assertEqual(sweep["layers"], [0, 1])
        self.assertGreater(sweep["test_acc"][1], sweep["test_acc"][0])

        tr_a, te_a, tr_la, te_la = split_and_center(acts_a, labels_a, seed=10)
        tr_b, te_b, tr_lb, te_lb = split_and_center(acts_b, labels_b, seed=10)
        mat, probes = compute_generalization_matrix(
            {"a": tr_a, "b": tr_b},
            {"a": tr_la, "b": tr_lb},
            {"a": te_a, "b": te_b},
            {"a": te_la, "b": te_lb},
            ["a", "b"],
            lambda x, y: MMProbe.from_data(x, y, compute_device="cpu"),
        )
        self.assertEqual(mat.shape, (2, 2))
        self.assertTrue((mat > 0.9).all())

        cos_mat = compute_direction_cosine_matrix(probes, ["a", "b"])
        self.assertEqual(cos_mat.shape, (2, 2))
        self.assertTrue(torch.allclose(cos_mat.diag(), torch.ones(2), atol=1e-5))
        self.assertGreater(float(cos_mat[0, 1].item()), 0.8)


class InterpretabilityCLITests(unittest.TestCase):
    def test_end_to_end_cli_with_config_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_tokenizer(root)

            # Save a tiny current-format checkpoint with embedded config_toml and trainer_state.
            cfg = PretrainingConfig(
                name="probe_test",
                model=ModelConfig(
                    vocab_size=320,
                    n_blocks=2,
                    embed_dim=16,
                    attn_heads=4,
                    num_kv_heads=2,
                    ffn_dim=32,
                    seq_len=32,
                    qk_norm=True,
                    peri_ln=True,
                    split_qkv_projections=True,
                ),
            )
            torch.manual_seed(0)
            model = DecoderTransformer(cfg.model)
            run_dir = root / "run"
            ckpt_dir = run_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "step_00000001.pt"
            torch.save(
                {
                    "format_version": 1,
                    "config_toml": cfg.to_toml(),
                    "trainer_state": {"model": model.state_dict(), "global_step": 1},
                },
                ckpt_path,
            )

            def _write_csv(path: Path, rows: list[tuple[str, int]]) -> None:
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["statement", "label"])
                    writer.writerows(rows)

            citta_csv = root / "citta_it.csv"
            numeri_csv = root / "numeri_it.csv"
            _write_csv(
                citta_csv,
                [
                    ("Roma e la capitale d Italia.", 1),
                    ("Milano e in Lombardia.", 1),
                    ("Parigi e la capitale della Francia.", 1),
                    ("Berlino e in Germania.", 1),
                    ("Roma e in Germania.", 0),
                    ("Milano e la capitale della Francia.", 0),
                    ("Parigi e in Lombardia.", 0),
                    ("Berlino e la capitale d Italia.", 0),
                ]
                * 2,
            )
            _write_csv(
                numeri_csv,
                [
                    ("Due e maggiore di uno.", 1),
                    ("Cinque e maggiore di tre.", 1),
                    ("Il sole e una stella.", 1),
                    ("La terra e un pianeta.", 1),
                    ("Uno e maggiore di due.", 0),
                    ("Tre e maggiore di cinque.", 0),
                    ("Il sole e un pianeta.", 0),
                    ("La terra e una stella.", 0),
                ]
                * 2,
            )

            out_dir = root / "out"
            toml_path = root / "probe.toml"
            toml_path.write_text(
                f'model = "{run_dir}"\n'
                f'tokenizer = "{tok_path}"\n'
                f'output_dir = "{out_dir}"\n'
                'layers = "all"\n'
                'probe_layer = "best"\n'
                'probes = ["mm", "lr"]\n'
                'require_period = true\n'
                'device = "cpu"\n'
                'batch_size = 4\n'
                "[datasets]\n"
                f'citta_it = "{citta_csv}"\n'
                f'numeri_it = "{numeri_csv}"\n',
                encoding="utf-8",
            )

            linear_probe.main(["--config", str(toml_path), "--eval-mm-iid"])

            summary_path = out_dir / "summary.json"
            self.assertTrue(summary_path.is_file())
            self.assertTrue((out_dir / "layer_sweep.csv").is_file())
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["datasets"], ["citta_it", "numeri_it"])
            self.assertEqual(summary["layers_swept"], [0, 1])
            probe_layer = summary["probe_layer"]
            self.assertIn(probe_layer, [0, 1])
            self.assertIn("mm_iid_test_acc", summary["in_distribution"]["citta_it"])
            self.assertTrue((out_dir / "probe_models" / "citta_it_mm.pt").is_file())
            self.assertTrue((out_dir / "probe_models" / "citta_it_lr.pt").is_file())
            self.assertTrue((out_dir / "plots" / "layer_sweep.png").is_file())
            self.assertTrue((out_dir / "plots" / f"pca_layer_{probe_layer}.png").is_file())
            self.assertTrue((out_dir / "plots" / "generalization_matrix.png").is_file())

            layer_out = root / "out_layer_1"
            linear_probe.main(
                ["--config", str(toml_path), "--layer", "1", "--output-dir", str(layer_out)]
            )
            layer_summary = json.loads((layer_out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(layer_summary["probe_layer"], 1)
            self.assertTrue((layer_out / "plots" / "pca_layer_1.png").is_file())
            self.assertTrue((layer_out / "plots" / "generalization_matrix.png").is_file())
            self.assertTrue((layer_out / "plots" / "layer_sweep.png").is_file())

    def test_from_paths_accepts_relative_checkpoint_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tok_path = _train_tiny_tokenizer(root)
            cfg = PretrainingConfig(
                name="rel_ckpt_test",
                model=ModelConfig(
                    vocab_size=320,
                    n_blocks=1,
                    embed_dim=16,
                    attn_heads=4,
                    ffn_dim=32,
                    seq_len=32,
                ),
            )
            model = DecoderTransformer(cfg.model)
            sub = root / "sub"
            sub.mkdir()
            ckpt_path = sub / "step_00000001.pt"
            torch.save(
                {
                    "format_version": 1,
                    "config_toml": cfg.to_toml(),
                    "trainer_state": {"model": model.state_dict(), "global_step": 1},
                },
                ckpt_path,
            )
            prev_cwd = Path.cwd()
            os.chdir(root)
            try:
                prober = ProbingModel.from_paths(
                    "sub/step_00000001.pt",
                    tok_path,
                    device=torch.device("cpu"),
                )
            finally:
                os.chdir(prev_cwd)
            self.assertEqual(prober.num_layers, 1)

    def test_eval_model_kv_cache_matches_uncached_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "\n".join(
                    [
                        "Affermazione: Il fuoco e caldo.",
                        "È vera? Risposta: sì",
                        "È vera? Risposta: no",
                        "Roma e in Italia.",
                        "Parigi e in Italia.",
                    ]
                    * 10
                )
                + "\n",
                encoding="utf-8",
            )
            prefix_path = root / "tok"
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(prefix_path),
                model_type="bpe",
                vocab_size=320,
                character_coverage=1.0,
                byte_fallback=True,
                unk_id=0,
                bos_id=1,
                eos_id=2,
                pad_id=3,
                user_defined_symbols=["▁sì", "▁no"],
            )
            tok_path = prefix_path.with_suffix(".model")
            cfg = PretrainingConfig(
                name="eval_model_test",
                model=ModelConfig(
                    vocab_size=320,
                    n_blocks=2,
                    embed_dim=16,
                    attn_heads=4,
                    num_kv_heads=2,
                    ffn_dim=32,
                    seq_len=256,
                    qk_norm=True,
                    peri_ln=True,
                    split_qkv_projections=True,
                ),
            )
            torch.manual_seed(0)
            model = DecoderTransformer(cfg.model).eval()
            tok = BatchTokenizer.from_file(tok_path)
            prober = ProbingModel(model, tok, torch.device("cpu"))
            true_id = tok.processor.piece_to_id("▁sì")
            false_id = tok.processor.piece_to_id("▁no")
            few_shot_prefix = eval_model.build_few_shot_prefix(
                [("Il fuoco e caldo.", 1), ("Il ghiaccio e caldo.", 0)]
            )
            statements = ["Roma e in Italia.", "Parigi e in Italia.", "Milano e in Francia."]
            cached_scores = eval_model.score_statements_kv_cached(
                prober,
                statements,
                prefix=few_shot_prefix,
                true_token_id=true_id,
                false_token_id=false_id,
                batch_size=2,
                use_bf16=False,
            )

            # Verify exact numerical agreement with full uncached forward passes.
            prefix_ids = [tok.bos_id, *tok.processor.encode(few_shot_prefix, out_type=int)]
            uncached_scores = []
            with torch.inference_mode():
                for stmt in statements:
                    suffix_ids = tok.processor.encode(f"{stmt}\nÈ vera? Risposta:", out_type=int)
                    full_ids = torch.tensor([[*prefix_ids, *suffix_ids]], dtype=torch.long)
                    logits = model(full_ids)[0, -1].float()
                    uncached_scores.append(float((logits[true_id] - logits[false_id]).item()))
            for c_val, u_val in zip(cached_scores.tolist(), uncached_scores):
                self.assertAlmostEqual(c_val, u_val, places=4)

            # Test CLI output generation.
            ckpt_path = root / "model.pt"
            torch.save(
                {
                    "format_version": 1,
                    "config_toml": cfg.to_toml(),
                    "trainer_state": {"model": model.state_dict(), "global_step": 1},
                },
                ckpt_path,
            )
            csv_path = root / "ds.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["statement", "label"])
                writer.writerow(["Roma e in Italia.", 1])
                writer.writerow(["Parigi e in Italia.", 0])
            out_dir = root / "eval_out"
            with patch.object(
                eval_model, "resolve_single_token_id", side_effect=[true_id, false_id]
            ):
                eval_model.main(
                    [
                        "--model",
                        str(ckpt_path),
                        "--tokenizer",
                        str(tok_path),
                        "--dataset",
                        f"ds={csv_path}",
                        "--device",
                        "cpu",
                        "--batch-size",
                        "2",
                        "--output-dir",
                        str(out_dir),
                    ]
                )
            report_path = out_dir / "model_eval.json"
            self.assertTrue(report_path.is_file())
            self.assertTrue((out_dir / "plots" / "model_confusion_matrix.png").is_file())
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["overall"]["n_samples"], 2)
            self.assertEqual(report["prompting"]["true_word"], "sì")
            self.assertEqual(report["prompting"]["false_word"], "no")
            self.assertIn("ds", report["datasets"])

    def test_sft_chat_probing_and_multitoken_eval_exactness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "\n".join(
                    [
                        "Sei un assistente AI utile, accurato e naturale.",
                        "La seguente affermazione è vera? Rispondi solo con Sì o No.",
                        "Roma e in Italia.",
                        "Parigi e in Italia.",
                        "Milano e in Francia.",
                        "Il fuoco e caldo.",
                        "Il ghiaccio e caldo.",
                    ]
                    * 10
                )
                + "\n",
                encoding="utf-8",
            )
            prefix_path = root / "tok_sft"
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(prefix_path),
                model_type="bpe",
                vocab_size=320,
                character_coverage=1.0,
                byte_fallback=True,
                unk_id=0,
                bos_id=1,
                eos_id=2,
                pad_id=3,
                user_defined_symbols=["<system>", "<user>", "<assistant>"],
            )
            tok_path = prefix_path.with_suffix(".model")
            cfg = PretrainingConfig(
                name="sft_interp_test",
                model=ModelConfig(
                    vocab_size=320,
                    n_blocks=2,
                    embed_dim=16,
                    attn_heads=4,
                    num_kv_heads=2,
                    ffn_dim=32,
                    seq_len=1024,
                    qk_norm=True,
                    peri_ln=True,
                    split_qkv_projections=True,
                ),
            )
            torch.manual_seed(0)
            model = DecoderTransformer(cfg.model).eval()
            tok = BatchTokenizer.from_file(tok_path)
            prober = ProbingModel(model, tok, torch.device("cpu"))

            statements = ["Roma e in Italia.", "Parigi e in Italia.", "Milano e in Francia."]
            # 1. Verify SFT extraction ends at <assistant> token and matches single-item extraction.
            batched = prober.extract_activations(statements, layers=[1], batch_size=3, sft=True, use_bf16=False)
            self.assertEqual(batched[1].shape, (3, 16))
            for idx, stmt in enumerate(statements):
                single = prober.extract_activations([stmt], layers=[1], batch_size=1, sft=True, use_bf16=False)
                self.assertTrue(torch.allclose(batched[1][idx], single[1][0], atol=1e-5))

            # 2. Verify 2-shot order (Sì, No) and first-token SFT scoring.
            self.assertEqual([lbl for _, lbl in eval_model.DEFAULT_FEW_SHOT_EXAMPLES], [1, 0])
            prompt_ids, true_tail, false_tail, true_cont, false_cont = eval_model._build_eval_prompts_and_targets(
                prober,
                statements,
                sft=True,
                true_word="Sì",
                false_word="No",
            )
            self.assertEqual(len(true_tail), 1)
            self.assertEqual(len(false_tail), 1)
            self.assertNotEqual(true_tail[0], false_tail[0])
            cached_first = eval_model.score_prompts_kv_cached(
                prober,
                prompt_ids,
                true_tail,
                false_tail,
                batch_size=2,
                use_bf16=False,
            )
            with torch.inference_mode():
                for p_ids, c_val in zip(prompt_ids, cached_first.tolist()):
                    logits = model(torch.tensor([p_ids], dtype=torch.long))[0, -1].float()
                    u_val = float((logits[true_tail[0]] - logits[false_tail[0]]).item())
                    self.assertAlmostEqual(c_val, u_val, places=4)

            # 2b. Verify multi-token KV-cached log-prob scoring still matches brute-force uncached log_softmax.
            _, multi_true, multi_false = eval_model._split_shared_prefix(true_cont, false_cont)
            self.assertGreater(max(len(multi_true), len(multi_false)), 1)
            cached_scores = eval_model.score_prompts_kv_cached(
                prober,
                prompt_ids,
                multi_true,
                multi_false,
                batch_size=2,
                use_bf16=False,
            )
            uncached_scores = []
            with torch.inference_mode():
                for p_ids in prompt_ids:
                    def _cand_logp(tail: list[int]) -> float:
                        seq = [*p_ids, *tail[:-1]]
                        logits = model(torch.tensor([seq], dtype=torch.long))[0].float()
                        total = 0.0
                        for step_i, tok_id in enumerate(tail):
                            lp = torch.nn.functional.log_softmax(logits[len(p_ids) - 1 + step_i], dim=-1)
                            total += float(lp[tok_id].item())
                        return total

                    uncached_scores.append(_cand_logp(multi_true) - _cand_logp(multi_false))
            for c_val, u_val in zip(cached_scores.tolist(), uncached_scores):
                self.assertAlmostEqual(c_val, u_val, places=4)

            # 3. Verify end-to-end CLI runs with --sft for both scripts.
            ckpt_path = root / "sft_model.pt"
            torch.save(
                {
                    "format_version": 1,
                    "config_toml": cfg.to_toml(),
                    "trainer_state": {"model": model.state_dict(), "global_step": 1},
                },
                ckpt_path,
            )
            csv_path = root / "ds.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["statement", "label"])
                for idx in range(6):
                    writer.writerow([f"Roma e in Italia {idx}.", 1])
                    writer.writerow([f"Parigi e in Italia {idx}.", 0])

            probe_out = root / "probe_sft_out"
            linear_probe.main(
                [
                    "--model", str(ckpt_path),
                    "--tokenizer", str(tok_path),
                    "--dataset", f"ds={csv_path}",
                    "--sft",
                    "--layer", "1",
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--output-dir", str(probe_out),
                ]
            )
            probe_summary = json.loads((probe_out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(probe_summary["config"]["sft"])
            self.assertTrue((probe_out / "probe_models" / "ds_mm.pt").is_file())

            eval_out = root / "eval_sft_out"
            eval_model.main(
                [
                    "--model", str(ckpt_path),
                    "--tokenizer", str(tok_path),
                    "--dataset", f"ds={csv_path}",
                    "--sft",
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--output-dir", str(eval_out),
                ]
            )
            eval_report = json.loads((eval_out / "model_eval.json").read_text(encoding="utf-8"))
            self.assertTrue(eval_report["prompting"]["sft"])
            self.assertEqual(eval_report["prompting"]["prompt_mode"], "sft_chat")
            self.assertEqual(eval_report["prompting"]["true_word"], "Sì")
            self.assertEqual(eval_report["prompting"]["false_word"], "No")
            self.assertEqual(eval_report["prompting"]["true_cont_ids"], true_cont)
            self.assertEqual(eval_report["prompting"]["false_cont_ids"], false_cont)
            self.assertTrue((eval_out / "plots" / "model_confusion_matrix.png").is_file())
            self.assertTrue((eval_out / "plots" / "model_roc_curve.png").is_file())
            for key in ("mean_logit_diff", "var_logit_diff", "std_logit_diff"):
                self.assertIn(key, eval_report["overall"])

            # Verify ROC curve trapezoid area equals exact Mann-Whitney AUROC (with ties).
            import numpy as np

            y_tie = np.array([0, 0, 1, 1, 0, 1], dtype=np.int64)
            s_tie = np.array([-1.0, 0.0, 0.0, 0.5, 0.5, 2.0], dtype=np.float64)
            fpr, tpr = eval_model._compute_roc_curve(y_tie, s_tie)
            self.assertAlmostEqual(float(np.trapezoid(tpr, fpr)), eval_model._compute_auroc(y_tie, s_tie), places=8)

    def test_causal_intervention_kv_cache_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus.txt"
            corpus.write_text(
                "\n".join(
                    [
                        "Sei un assistente AI utile, accurato e naturale.",
                        "La seguente affermazione è vera? Rispondi solo con Sì o No.",
                        "Affermazione: Il fuoco è caldo.",
                        "È vera? Risposta: sì",
                        "È vera? Risposta: no",
                        "Roma e in Italia.",
                        "Parigi e in Italia.",
                        "Milano e in Francia.",
                    ]
                    * 10
                )
                + "\n",
                encoding="utf-8",
            )
            prefix_path = root / "tok_ci"
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(prefix_path),
                model_type="bpe",
                vocab_size=320,
                character_coverage=1.0,
                byte_fallback=True,
                unk_id=0,
                bos_id=1,
                eos_id=2,
                pad_id=3,
                user_defined_symbols=["<system>", "<user>", "<assistant>", "▁sì", "▁no"],
            )
            tok_path = prefix_path.with_suffix(".model")
            cfg = PretrainingConfig(
                name="ci_test",
                model=ModelConfig(
                    vocab_size=320,
                    n_blocks=3,
                    embed_dim=16,
                    attn_heads=4,
                    num_kv_heads=2,
                    ffn_dim=32,
                    seq_len=512,
                    qk_norm=True,
                    peri_ln=True,
                    split_qkv_projections=True,
                ),
            )
            torch.manual_seed(0)
            model = DecoderTransformer(cfg.model).eval()
            tok = BatchTokenizer.from_file(tok_path)
            prober = ProbingModel(model, tok, torch.device("cpu"))

            # 1. Verify fit_scaled_mm_direction scaling matches exact projection gap.
            torch.manual_seed(7)
            acts = torch.cat([torch.randn(12, 16) + 1.5, torch.randn(12, 16) - 1.5], dim=0)
            labels = torch.cat([torch.ones(12), torch.zeros(12)], dim=0)
            probe, scaled_dir, pstats = causal_intervention.fit_scaled_mm_direction(acts, labels, scale=1.0)
            d_hat = probe.direction.detach().float()
            d_hat = d_hat / d_hat.norm()
            expected_proj = float(((acts[:12].mean(0) - acts[12:].mean(0)) @ d_hat).item())
            self.assertAlmostEqual(pstats["projection_diff"], expected_proj, places=5)
            self.assertTrue(torch.allclose(scaled_dir, expected_proj * d_hat, atol=1e-5))

            # 2. Verify KV-cached hooked intervention matches brute-force run_with_hooks for both sft=False and sft=True.
            statements = ["Roma e in Italia.", "Parigi e in Italia.", "Milano e in Francia."]
            true_id = tok.processor.piece_to_id("▁sì")
            false_id = tok.processor.piece_to_id("▁no")
            intervene_layers = [1, 2]

            for sft_flag in (False, True):
                if sft_flag:
                    prompt_ids, true_tail, false_tail, _, _ = eval_model._build_eval_prompts_and_targets(
                        prober,
                        statements,
                        sft=True,
                        true_word="Sì",
                        false_word="No",
                    )
                    t_id, f_id = true_tail[0], false_tail[0]
                    tw, fw = "Sì", "No"
                else:
                    prefix = eval_model.build_few_shot_prefix(true_word="sì", false_word="no")
                    prefix_ids = [tok.bos_id, *tok.processor.encode(prefix, out_type=int)]
                    prompt_ids = [
                        [*prefix_ids, *tok.processor.encode(f"{s}{eval_model.BASE_TEST_SUFFIX}", out_type=int)]
                        for s in statements
                    ]
                    t_id, f_id = true_id, false_id
                    tw, fw = "sì", "no"

                patch_pos = causal_intervention._compute_patch_positions(
                    prober,
                    statements,
                    prompt_ids,
                    sft=sft_flag,
                    true_word=tw,
                    false_word=fw,
                )

                for mode in ("none", "add", "subtract"):
                    cached_p, cached_l = causal_intervention.run_intervention_kv_cached(
                        prober,
                        prompt_ids,
                        patch_pos,
                        t_id,
                        f_id,
                        scaled_dir,
                        intervene_layers,
                        intervention=mode,
                        batch_size=2,
                        use_bf16=False,
                    )
                    # Confirm no forward hooks leaked on decoder layers.
                    for layer in model.layers:
                        self.assertEqual(len(layer._forward_hooks), 0)

                    sign = 1.0 if mode == "add" else -1.0
                    for idx, (p_ids, row_pos) in enumerate(zip(prompt_ids, patch_pos)):
                        inp = torch.tensor([p_ids], dtype=torch.long)
                        hooks = []
                        if mode != "none":
                            def _hook(hidden: torch.Tensor, _name: str, rp: list[int] = row_pos) -> torch.Tensor:
                                patched = hidden.clone()
                                for pos in rp:
                                    patched[:, pos, :] = patched[:, pos, :] + sign * scaled_dir
                                return patched

                            hooks = [(get_act_name("resid_post", l), _hook) for l in intervene_layers]
                        logits = prober.run_with_hooks(inp, fwd_hooks=hooks, use_bf16=False)
                        last = logits[0, -1].float()
                        probs = torch.nn.functional.softmax(last, dim=-1)
                        exp_p = float((probs[t_id] - probs[f_id]).item())
                        exp_l = float((last[t_id] - last[f_id]).item())
                        self.assertAlmostEqual(float(cached_p[idx]), exp_p, places=4)
                        self.assertAlmostEqual(float(cached_l[idx]), exp_l, places=4)

            # 3. End-to-end CLI smoke test for both non-SFT (mocked single token) and SFT.
            ckpt_path = root / "ci_model.pt"
            torch.save(
                {
                    "format_version": 1,
                    "config_toml": cfg.to_toml(),
                    "trainer_state": {"model": model.state_dict(), "global_step": 1},
                },
                ckpt_path,
            )
            train_csv = root / "train_ds.csv"
            eval_csv = root / "eval_ds.csv"
            for path, offset in ((train_csv, 0), (eval_csv, 100)):
                with path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(["statement", "label"])
                    for idx in range(6):
                        writer.writerow([f"Roma e in Italia {offset + idx}.", 1])
                        writer.writerow([f"Parigi e in Italia {offset + idx}.", 0])

            sft_out = root / "ci_sft_out"
            causal_intervention.main(
                [
                    "--model", str(ckpt_path),
                    "--tokenizer", str(tok_path),
                    "--dataset", f"train_ds={train_csv}",
                    "--dataset", f"eval_ds={eval_csv}",
                    "--train-datasets", "train_ds",
                    "--eval-datasets", "eval_ds",
                    "--layer", "2",
                    "--intervene-start", "1",
                    "--sft",
                    "--device", "cpu",
                    "--batch-size", "4",
                    "--output-dir", str(sft_out),
                ]
            )
            sft_report = json.loads((sft_out / "causal_intervention_mm.json").read_text(encoding="utf-8"))
            self.assertEqual(sft_report["setup"]["probe_kind"], "mm")
            self.assertEqual(sft_report["setup"]["intervene_layers"], [1, 2])
            self.assertTrue((sft_out / "plots" / "causal_intervention_mm.png").is_file())
            self.assertTrue((sft_out / "plots" / "probe_answer_correlation_mm.png").is_file())
            self.assertIn("p_diff_nie_add_false", sft_report["overall"]["nie"])
            self.assertIn("pearson_r_logit", sft_report["datasets"]["eval_ds"]["correlation"])

            base_out = root / "ci_base_out"
            with patch.object(eval_model, "resolve_single_token_id", side_effect=[true_id, false_id]):
                causal_intervention.main(
                    [
                        "--model", str(ckpt_path),
                        "--tokenizer", str(tok_path),
                        "--dataset", f"train_ds={train_csv}",
                        "--dataset", f"eval_ds={eval_csv}",
                        "--train-datasets", "train_ds",
                        "--eval-datasets", "eval_ds",
                        "--layer", "2",
                        "--intervene-start", "1",
                        "--device", "cpu",
                        "--batch-size", "4",
                        "--output-dir", str(base_out),
                    ]
                )
            self.assertTrue((base_out / "causal_intervention_mm.json").is_file())
            self.assertTrue((base_out / "plots" / "causal_intervention_mm.png").is_file())
            self.assertTrue((base_out / "plots" / "probe_answer_correlation_mm.png").is_file())


if __name__ == "__main__":
    unittest.main()
