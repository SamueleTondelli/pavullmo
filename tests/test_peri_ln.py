from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from components.diagnostics import (
    compute_activation_and_sink_diagnostics,
    gradient_group_name,
    norm_subgroup_name,
)
from components.optimizer import Optimizer
from config import ModelConfig, OptimizerConfig
from model.model import DecoderTransformer


class TestPeriLN(unittest.TestCase):
    def _small_config(self, *, peri_ln: bool) -> ModelConfig:
        return ModelConfig(
            vocab_size=64,
            n_blocks=3,
            embed_dim=32,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=64,
            seq_len=16,
            initialization="gpt_scaled",
            qk_norm=True,
            peri_ln=peri_ln,
            split_qkv_projections=True,
        )

    def test_default_peri_ln_disabled_and_backward_compatible(self) -> None:
        cfg = self._small_config(peri_ln=False)
        model = DecoderTransformer(cfg)
        for layer in model.layers:
            self.assertIsInstance(layer.post_attn_norm, torch.nn.Identity)
            self.assertIsInstance(layer.post_ffn_norm, torch.nn.Identity)
        param_names = {name for name, _ in model.named_parameters()}
        self.assertFalse(any("post_attn_norm" in n or "post_ffn_norm" in n for n in param_names))

    def test_peri_ln_adds_post_sublayer_rmsnorms_and_routes_to_norm_group(self) -> None:
        cfg = self._small_config(peri_ln=True)
        model = DecoderTransformer(cfg)
        for layer in model.layers:
            self.assertIsInstance(layer.post_attn_norm, torch.nn.RMSNorm)
            self.assertIsInstance(layer.post_ffn_norm, torch.nn.RMSNorm)
            self.assertTrue(torch.allclose(layer.post_attn_norm.weight, torch.ones(cfg.embed_dim)))
            self.assertTrue(torch.allclose(layer.post_ffn_norm.weight, torch.ones(cfg.embed_dim)))

        opt_cfg = OptimizerConfig(kind="muon_adamw", lr=0.006, norm_lr_multiplier=1.0)
        opt = Optimizer(opt_cfg, model, total_steps=20)
        norm_param_ids = {id(p) for p in opt.parameter_groups["adamw"][2]["params"]}
        for idx, layer in enumerate(model.layers):
            self.assertIn(id(layer.post_attn_norm.weight), norm_param_ids)
            self.assertIn(id(layer.post_ffn_norm.weight), norm_param_ids)
            for suffix in ("post_attn_norm.weight", "post_ffn_norm.weight"):
                full_name = f"layers.{idx}.{suffix}"
                self.assertEqual(gradient_group_name(full_name), "norms")
                self.assertEqual(norm_subgroup_name(full_name), "block_norm")

    def test_peri_ln_forward_backward_and_activation_probe(self) -> None:
        torch.manual_seed(0)
        cfg = self._small_config(peri_ln=True)
        model = DecoderTransformer(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, cfg.seq_len, cfg.vocab_size))
        logits.square().mean().backward()

        for layer in model.layers:
            self.assertIsNotNone(layer.post_attn_norm.weight.grad)
            self.assertIsNotNone(layer.post_ffn_norm.weight.grad)

        metrics, slices = compute_activation_and_sink_diagnostics(model, (x, x))
        self.assertIn("activation/residual_growth_ratio", metrics)
        self.assertIn("activation/mean_sublayer_ratio", metrics)
        self.assertEqual(len(slices), cfg.n_blocks + 1)
        # Verify post-normed sublayer outputs stay O(1) RMS and invariant to output-projection scale.
        with torch.no_grad():
            for layer in model.layers:
                layer.attn.c_proj.weight.mul_(10.0)
                layer.ffn.w2.weight.mul_(10.0)
        metrics_10x, _ = compute_activation_and_sink_diagnostics(model, (x, x))
        with torch.no_grad():
            for layer in model.layers:
                layer.attn.c_proj.weight.mul_(10.0)
                layer.ffn.w2.weight.mul_(10.0)
        metrics_100x, _ = compute_activation_and_sink_diagnostics(model, (x, x))
        self.assertLess(metrics_100x["activation/layer_3/rms"], 5.0)
        self.assertAlmostEqual(
            metrics_10x["activation/layer_3/rms"],
            metrics_100x["activation/layer_3/rms"],
            delta=0.01,
        )

    def test_peri_ln_gpt_scaled_init_and_ffn_bias_false(self) -> None:
        for init_kind in ("gpt_scaled", "pytorch_default"):
            cfg = ModelConfig(
                vocab_size=64,
                n_blocks=3,
                embed_dim=32,
                attn_heads=4,
                num_kv_heads=2,
                ffn_dim=64,
                seq_len=16,
                initialization=init_kind,
                qk_norm=True,
                peri_ln=True,
                peri_ln_init="gpt_scaled",
                ffn_bias=False,
                split_qkv_projections=True,
            )
            model = DecoderTransformer(cfg)
            expected = 1.0 / (2 * cfg.n_blocks) ** 0.5
            for layer in model.layers:
                self.assertIsNone(layer.ffn.w1.bias)
                self.assertIsNone(layer.ffn.w2.bias)
                self.assertIsNone(layer.ffn.w3.bias)
                self.assertTrue(
                    torch.allclose(layer.post_attn_norm.weight, torch.full((cfg.embed_dim,), expected))
                )
                self.assertTrue(
                    torch.allclose(layer.post_ffn_norm.weight, torch.full((cfg.embed_dim,), expected))
                )
            opt = Optimizer(OptimizerConfig(kind="muon_adamw", lr=0.006), model, total_steps=20)
            # Only embeddings should remain in adamw/group_1 (no FFN biases).
            self.assertEqual(len(opt.parameter_groups["adamw"][1]["params"]), 1)

    def test_block_attnres_eval_with_grad_runs_cleanly(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=64,
            n_blocks=4,
            embed_dim=32,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=64,
            seq_len=16,
            initialization="gpt_scaled",
            qk_norm=True,
            ffn_bias=False,
            residual_kind="block_attnres",
            attnres_blocks=2,
            split_qkv_projections=True,
        )
        model = DecoderTransformer(cfg)
        model.eval()
        x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
        logits = model(x)
        loss = logits.float().square().mean()
        grads = torch.autograd.grad(loss, list(model.parameters()), allow_unused=True)
        self.assertTrue(all(g is not None for g in grads))

    def test_block_attnres_with_peri_ln_clean_and_activation_probe(self) -> None:
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=64,
            n_blocks=4,
            embed_dim=32,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=64,
            seq_len=16,
            initialization="gpt_scaled",
            qk_norm=True,
            peri_ln=True,
            peri_ln_init="gpt_scaled",
            ffn_bias=False,
            residual_kind="block_attnres",
            attnres_blocks=2,
            split_qkv_projections=True,
        )
        model = DecoderTransformer(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
        logits = model(x)
        logits.float().square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        metrics, slices = compute_activation_and_sink_diagnostics(model, (x, x))
        self.assertIn("activation/residual_growth_ratio", metrics)
        self.assertEqual(len(slices), cfg.n_blocks + 1)


if __name__ == "__main__":
    unittest.main()
