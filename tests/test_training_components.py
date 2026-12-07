"""Config-based model, optimizer and explicit-path loader behavior."""

from __future__ import annotations

import copy
import json
import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from loguru import logger
from pydantic import ValidationError

from config import AdamWConfig, ModelConfig, MuonConfig, OptimizerConfig, PretrainingConfig, ScheduleConfig
from src.model.model import (
    BlockAttnResGate, CanonAttentionLayer, CanonFFNLayer, CanonLayer, CausalSelfAttention,
    DecoderTransformer, MHCSublayer, RoPE, SwiGLUFFN, TransformerBlock, sinkhorn_knopp,
)
from components.data import TokenBlockDataset, TrainDataLoader, ValidationDataLoader
from components.diagnostics import (
    compute_activation_and_sink_diagnostics,
    compute_consecutive_cosines,
    compute_directional_eos_metrics,
    compute_hessian_sharpness,
    compute_momentum_diagnostics,
    compute_update_diagnostics,
    norm_subgroup_name,
    optimizer_name_by_parameter,
)
from components.distributed import DistributedContext
from components.optimizer import BatchedMuon, Optimizer


def model_config(**overrides):
    return ModelConfig(
        vocab_size=32, n_blocks=1, embed_dim=16, attn_heads=4, ffn_dim=32,
        seq_len=8, **overrides,
    )


class ModelConfigConstructorTests(unittest.TestCase):
    def test_model_and_layers_accept_config_and_preserve_shapes(self):
        config = model_config(qk_norm=True, attn_bias=True, canon_layers=True, canon_kernel_size=5)
        inputs = torch.randn(2, 8, 16)
        for layer in (CanonLayer(config), CausalSelfAttention(config), SwiGLUFFN(config), TransformerBlock(config)):
            self.assertEqual(layer(inputs).shape, inputs.shape)
        self.assertEqual(CanonAttentionLayer(config)(torch.randn(2, 8, 48)).shape, (2, 8, 48))
        self.assertEqual(CanonFFNLayer(config)(torch.randn(2, 8, 64)).shape, (2, 8, 64))
        rope = RoPE(config)
        self.assertEqual(rope(torch.randn(2, 4, 8, 4)).shape, (2, 4, 8, 4))
        with self.assertRaisesRegex(ValueError, "exceeds RoPE limit"):
            rope(torch.randn(2, 4, 9, 4))
        model = DecoderTransformer(config)
        self.assertEqual(model(torch.randint(0, 32, (2, 8))).shape, (2, 8, 32))
        self.assertEqual(model.layers[0].attn.c_attn.bias.shape, (48,))
        self.assertEqual(model.layers[0].ca.weight.shape, (16, 1, 5))

    def test_state_dict_layouts_and_initialization_are_reproducible(self):
        for layout in (False, True):
            for recipe in ("pytorch_default", "gpt_scaled", "olmo"):
                with self.subTest(layout=layout, recipe=recipe):
                    config = model_config(split_qkv_projections=layout, initialization=recipe)
                    torch.manual_seed(17)
                    model = DecoderTransformer(config)
                    torch.manual_seed(17)
                    same = DecoderTransformer(config)
                    for name, value in model.state_dict().items():
                        torch.testing.assert_close(value, same.state_dict()[name], rtol=0, atol=0)
                    same.load_state_dict(model.state_dict(), strict=True)
                    projection = "q_proj" if layout else "c_attn"
                    self.assertIn(f"layers.0.attn.{projection}.weight", model.state_dict())
                    self.assertFalse(any("rope_cos" in name for name in model.state_dict()))
                    inputs = torch.randint(0, 32, (2, 8))
                    torch.testing.assert_close(model(inputs), same(inputs), rtol=0, atol=0)


class OptimizerTests(unittest.TestCase):
    def config(self, kind="adamw", schedule_kind="cosine", **overrides):
        return OptimizerConfig(
            kind=kind, lr=0.02, norm_lr_multiplier=0.25,
            adamw=AdamWConfig(fused=False, weight_decay=0.1),
            schedule=ScheduleConfig(kind=schedule_kind, warmup_steps=2, min_lr=0.002),
            **overrides,
        )

    def test_partition_covers_each_trainable_parameter_once(self):
        for kind in ("adamw", "muon_adamw"):
            with self.subTest(kind=kind):
                model = DecoderTransformer(model_config(qk_norm=True, canon_layers=True))
                model.layers[0].ffn.w1.bias.requires_grad_(False)
                wrapper = Optimizer(self.config(kind), model, total_steps=8)
                names = {id(p): name for name, p in model.named_parameters()}
                groups = wrapper.optimizers["adamw"].param_groups
                self.assertTrue(any(p is model.embeddings.weight for p in groups[1]["params"]))
                self.assertEqual(groups[1]["weight_decay"], 0.0)
                self.assertEqual(groups[2]["weight_decay"], 0.0)
                self.assertAlmostEqual(groups[2]["lr"] / groups[0]["lr"], 0.25)
                self.assertTrue(any(p is model.layers[0].ca.weight for p in groups[0]["params"]))
                assigned = [id(p) for opt in wrapper.optimizers.values()
                            for group in opt.param_groups for p in group["params"]]
                self.assertEqual(len(assigned), len(set(assigned)))
                self.assertEqual(set(assigned), {id(p) for p in model.parameters() if p.requires_grad})
                if kind == "muon_adamw":
                    muon = wrapper.optimizers["muon"]
                    for group in muon.param_groups:
                        for p in group["params"]:
                            self.assertEqual(p.ndim, 2)
                            self.assertNotEqual(names[id(p)], "embeddings.weight")
                    self.assertAlmostEqual(muon.param_groups[0]["lr"], groups[0]["lr"])

    def test_step_methods_are_separate_and_all_optimizers_update(self):
        for kind in ("adamw", "muon_adamw"):
            with self.subTest(kind=kind):
                model = DecoderTransformer(model_config())
                wrapper = Optimizer(self.config(kind), model, total_steps=8)
                before = copy.deepcopy(model.state_dict())
                model(torch.randint(0, 32, (2, 8))).square().mean().backward()
                counters = {name: scheduler.last_epoch for name, scheduler in wrapper.schedulers.items()}
                wrapper.step_optimizer()
                self.assertEqual(counters, {name: s.last_epoch for name, s in wrapper.schedulers.items()})
                for optimizer in wrapper.optimizers.values():
                    self.assertTrue(optimizer.state)
                    self.assertTrue(any(not torch.equal(p, before[name])
                                        for name, p in model.named_parameters()
                                        if p in optimizer.state))
                after_update = copy.deepcopy(model.state_dict())
                wrapper.step_schedule()
                for name, scheduler in wrapper.schedulers.items():
                    self.assertEqual(scheduler.last_epoch, counters[name] + 1)
                for name, p in model.state_dict().items():
                    torch.testing.assert_close(p, after_update[name], rtol=0, atol=0)

    def test_lr_sequences_preserve_warmup_decay_and_group_ratios(self):
        for kind in ("adamw", "muon_adamw"):
            for schedule in ("cosine", "wsd"):
                with self.subTest(kind=kind, schedule=schedule):
                    config = self.config(kind, schedule)
                    config.schedule.decay_fraction = 0.5
                    config.muon.lr_multiplier = 0.4
                    wrapper = Optimizer(config, DecoderTransformer(model_config()), total_steps=8)
                    expected = [0.5, 1.0]
                    if schedule == "cosine":
                        expected += [0.1 + 0.9 * (1 + math.cos(math.pi * i / 5)) / 2 for i in range(6)]
                    else:
                        expected += [1.0, 1.0, 1.0, 1.0, 0.55, 0.1]
                    for ratio in expected:
                        groups = wrapper.optimizers["adamw"].param_groups
                        self.assertAlmostEqual(groups[0]["lr"], config.lr * ratio)
                        self.assertAlmostEqual(groups[2]["lr"], config.lr * ratio * 0.25)
                        if kind == "muon_adamw":
                            self.assertAlmostEqual(wrapper.optimizers["muon"].param_groups[0]["lr"], config.lr * ratio * 0.4)
                        wrapper.step_optimizer()
                        wrapper.step_schedule()
                    self.assertAlmostEqual(groups[0]["lr"], config.schedule.min_lr)

    def test_schedule_snapshot_and_restoration(self):
        config = self.config("muon_adamw")
        model = DecoderTransformer(model_config())
        wrapper = Optimizer(config, model, total_steps=8)
        for _ in range(3):
            model.zero_grad()
            model(torch.randint(0, 32, (2, 8))).square().mean().backward()
            wrapper.step_optimizer()
            wrapper.step_schedule()
        checkpoint = {
            "model": copy.deepcopy(model.state_dict()),
            "optimizers": {name: copy.deepcopy(opt.state_dict()) for name, opt in wrapper.optimizers.items()},
            "schedulers": {name: copy.deepcopy(s.state_dict()) for name, s in wrapper.schedulers.items()},
        }
        restored_model = DecoderTransformer(model_config())
        restored_model.load_state_dict(checkpoint["model"])
        restored = Optimizer(config, restored_model, total_steps=8)
        for name, opt in restored.optimizers.items():
            opt.load_state_dict(checkpoint["optimizers"][name])
            restored.schedulers[name].load_state_dict(checkpoint["schedulers"][name])
        inputs = torch.randint(0, 32, (2, 8))
        for active_model, active in ((model, wrapper), (restored_model, restored)):
            active_model.zero_grad()
            active_model(inputs).square().mean().backward()
            active.step_optimizer()
            active.step_schedule()
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, restored_model.state_dict()[name], rtol=0, atol=0)
        config.lr = 0.5
        self.assertEqual(wrapper.config.lr, 0.02)
        self.assertEqual(wrapper.total_steps, 8)

    def test_invalid_horizon_and_missing_trainable_parameters_fail(self):
        model = DecoderTransformer(model_config())
        with self.assertRaises(TypeError):
            Optimizer(OptimizerConfig(), model)
        for steps in (0, -1, True, 8.0):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "positive integer"):
                Optimizer(self.config(), model, total_steps=steps)
        with self.assertRaises(ValidationError):
            OptimizerConfig(schedule=ScheduleConfig(min_lr=0.1))
        with self.assertRaisesRegex(ValueError, "warmup_steps"):
            Optimizer(self.config(), model, total_steps=2)
        for p in model.parameters():
            p.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, "no trainable"):
            Optimizer(self.config(), model, total_steps=8)
        with self.assertRaisesRegex(ValueError, "eligible hidden"):
            Optimizer(self.config("muon_adamw"), torch.nn.Embedding(32, 16), total_steps=8)

    def test_decay_embeddings_opt_in_and_noop_weight_decay_warning(self):
        messages = []
        handler_id = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            # 1. Default muon_adamw without canon_layers and non-zero adamw.weight_decay warns
            model = DecoderTransformer(model_config(qk_norm=True, canon_layers=False))
            wrapper = Optimizer(self.config("muon_adamw"), model, total_steps=8)
            groups = wrapper.optimizers["adamw"].param_groups
            self.assertEqual(len(groups), 3)
            self.assertEqual(len(groups[0]["params"]), 0)
            self.assertTrue(any(p is model.embeddings.weight for p in groups[1]["params"]))
            self.assertEqual(groups[1]["weight_decay"], 0.0)
            self.assertTrue(any("adamw/group_0 is empty" in m.record["message"] for m in messages))

            # 2. decay_embeddings=True routes embeddings.weight into adamw/group_0 without warning
            messages.clear()
            cfg_decay_emb = self.config("muon_adamw")
            cfg_decay_emb.adamw.decay_embeddings = True
            wrapper_emb = Optimizer(cfg_decay_emb, model, total_steps=8)
            groups_emb = wrapper_emb.optimizers["adamw"].param_groups
            self.assertEqual(len(groups_emb), 3)
            self.assertTrue(any(p is model.embeddings.weight for p in groups_emb[0]["params"]))
            self.assertEqual(groups_emb[0]["weight_decay"], 0.1)
            self.assertFalse(any(p is model.embeddings.weight for p in groups_emb[1]["params"]))
            self.assertFalse(any(
                p is model.embeddings.weight
                for g in wrapper_emb.optimizers["muon"].param_groups
                for p in g["params"]
            ))
            self.assertEqual(messages, [])

            # 3. canon_layers=True populates adamw/group_0 -> no warning
            messages.clear()
            canon_model = DecoderTransformer(model_config(qk_norm=True, canon_layers=True))
            Optimizer(self.config("muon_adamw"), canon_model, total_steps=8)
            self.assertEqual(messages, [])

            # 4. adamw.weight_decay == 0.0 -> no warning
            messages.clear()
            cfg_zero_wd = self.config("muon_adamw")
            cfg_zero_wd.adamw.weight_decay = 0.0
            Optimizer(cfg_zero_wd, model, total_steps=8)
            self.assertEqual(messages, [])
        finally:
            logger.remove(handler_id)

    def test_batched_muon_matches_pytorch_muon_cpu_and_state_dict_interop(self):
        cfg = ModelConfig(
            vocab_size=32, n_blocks=3, embed_dim=16, attn_heads=4,
            num_kv_heads=2, split_qkv_projections=True, ffn_dim=32, seq_len=8,
        )
        for nesterov, adjust_lr_fn, weight_decay in (
            (True, "match_rms_adamw", 0.05),
            (False, "original", 0.0),
        ):
            with self.subTest(nesterov=nesterov, adjust_lr_fn=adjust_lr_fn, weight_decay=weight_decay):
                torch.manual_seed(11)
                ref_model = DecoderTransformer(cfg)
                bat_model = copy.deepcopy(ref_model)
                ref_params = [
                    p for n, p in ref_model.named_parameters()
                    if p.requires_grad and p.ndim == 2 and n != "embeddings.weight"
                ]
                bat_params = [
                    p for n, p in bat_model.named_parameters()
                    if p.requires_grad and p.ndim == 2 and n != "embeddings.weight"
                ]
                ref_opt = torch.optim.Muon(
                    ref_params, lr=0.01, weight_decay=weight_decay,
                    momentum=0.95, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn,
                )
                bat_opt = BatchedMuon(
                    bat_params, lr=0.01, weight_decay=weight_decay,
                    momentum=0.95, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn,
                )
                self.assertIsInstance(bat_opt, torch.optim.Muon)
                # Ensure all 4 distinct 2D parameter shapes exist in the fixture.
                self.assertEqual(len({tuple(p.shape) for p in bat_params}), 4)

                for step in range(3):
                    torch.manual_seed(100 + step)
                    x = torch.randint(0, 32, (2, 8))
                    for m in (ref_model, bat_model):
                        m.zero_grad(set_to_none=True)
                        m(x).square().mean().backward()
                    ref_opt.step()
                    bat_opt.step()

                for (name, p_ref), (_, p_bat) in zip(
                    ref_model.named_parameters(), bat_model.named_parameters(),
                ):
                    torch.testing.assert_close(p_bat, p_ref, rtol=1e-5, atol=1e-6)

                # Bidirectional state_dict compatibility with torch.optim.Muon.
                clone_model = copy.deepcopy(ref_model)
                clone_params = [
                    p for n, p in clone_model.named_parameters()
                    if p.requires_grad and p.ndim == 2 and n != "embeddings.weight"
                ]
                clone_bat = BatchedMuon(
                    clone_params, lr=0.01, weight_decay=weight_decay,
                    momentum=0.95, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn,
                )
                clone_bat.load_state_dict(copy.deepcopy(ref_opt.state_dict()))

                torch.manual_seed(200)
                x_next = torch.randint(0, 32, (2, 8))
                for m, opt in ((ref_model, ref_opt), (clone_model, clone_bat)):
                    m.zero_grad(set_to_none=True)
                    m(x_next).square().mean().backward()
                    opt.step()
                for p_ref, p_clone in zip(ref_model.parameters(), clone_model.parameters()):
                    torch.testing.assert_close(p_clone, p_ref, rtol=1e-5, atol=1e-6)

                # And loading BatchedMuon's state_dict back into torch.optim.Muon.
                ref_opt2 = torch.optim.Muon(
                    ref_params, lr=0.01, weight_decay=weight_decay,
                    momentum=0.95, nesterov=nesterov, adjust_lr_fn=adjust_lr_fn,
                )
                ref_opt2.load_state_dict(copy.deepcopy(clone_bat.state_dict()))
                self.assertEqual(len(ref_opt2.state), len(ref_params))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
class OptimizerCudaTests(unittest.TestCase):
    def test_fused_adamw_and_muon_update_fp32_parameters_under_autocast(self):
        for kind in ("adamw", "muon_adamw"):
            with self.subTest(kind=kind):
                model = DecoderTransformer(model_config(canon_layers=True, split_qkv_projections=True)).cuda()
                config = OptimizerConfig(
                    kind=kind, schedule=ScheduleConfig(warmup_steps=1),
                )
                optimizer = Optimizer(config, model, total_steps=4)
                before = model.embeddings.weight.detach().clone()
                inputs = torch.randint(0, 32, (2, 8), device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), inputs.flatten())
                loss.backward()
                optimizer.step_optimizer()
                optimizer.step_schedule()
                self.assertFalse(torch.equal(before, model.embeddings.weight))
                for parameter in model.parameters():
                    self.assertEqual(parameter.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(parameter).all())
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_batched_muon_matches_pytorch_muon_on_cuda(self):
        cfg = ModelConfig(
            vocab_size=32, n_blocks=3, embed_dim=16, attn_heads=4,
            num_kv_heads=2, split_qkv_projections=True, ffn_dim=32, seq_len=8,
        )
        torch.manual_seed(13)
        ref_model = DecoderTransformer(cfg).cuda()
        bat_model = copy.deepcopy(ref_model)
        ref_params = [
            p for n, p in ref_model.named_parameters()
            if p.requires_grad and p.ndim == 2 and n != "embeddings.weight"
        ]
        bat_params = [
            p for n, p in bat_model.named_parameters()
            if p.requires_grad and p.ndim == 2 and n != "embeddings.weight"
        ]
        ref_opt = torch.optim.Muon(
            ref_params, lr=0.01, weight_decay=0.05, momentum=0.95,
            nesterov=True, adjust_lr_fn="match_rms_adamw",
        )
        bat_opt = BatchedMuon(
            bat_params, lr=0.01, weight_decay=0.05, momentum=0.95,
            nesterov=True, adjust_lr_fn="match_rms_adamw",
        )
        for step in range(2):
            torch.manual_seed(300 + step)
            inputs = torch.randint(0, 32, (2, 8), device="cuda")
            for model, opt in ((ref_model, ref_opt), (bat_model, bat_opt)):
                model.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(inputs)
                    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), inputs.flatten())
                loss.backward()
                opt.step()

        for p_ref, p_bat in zip(ref_params, bat_params):
            self.assertEqual(p_bat.dtype, torch.float32)
            self.assertEqual(bat_opt.state[p_bat]["momentum_buffer"].dtype, torch.float32)
            torch.testing.assert_close(p_bat, p_ref, rtol=1e-3, atol=5e-4)


class DiagnosticsTests(unittest.TestCase):
    def test_update_momentum_and_consecutive_cosines_match_manual_math(self):
        torch.manual_seed(7)
        model = DecoderTransformer(model_config(qk_norm=True, split_qkv_projections=True))
        cfg = OptimizerConfig(
            kind="muon_adamw",
            lr=0.01,
            adamw=AdamWConfig(fused=False, weight_decay=0.0),
            schedule=ScheduleConfig(kind="wsd", warmup_steps=0, min_lr=0.0),
        )
        wrapper = Optimizer(cfg, model, total_steps=8)
        opt_by_param = optimizer_name_by_parameter(wrapper.optimizers)

        prev_grads = None
        prev_updates = None
        for step in range(2):
            model.zero_grad(set_to_none=True)
            inputs = torch.randint(0, 32, (2, 8))
            logits = model(inputs)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), inputs.flatten())
            loss.backward()

            before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            wrapper.step_optimizer()
            named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
            deltas = {n: p.detach() - before[n] for n, p in named}

            upd_metrics = compute_update_diagnostics(
                named, before_params=before, deltas=deltas, optimizer_by_param=opt_by_param, unclip_scale=2.0,
            )
            mom_metrics = compute_momentum_diagnostics(model, wrapper.optimizers, opt_by_param)

            # Manual global parameter & update norms
            expected_wnorm = math.sqrt(sum(v.double().square().sum().item() for v in before.values()))
            expected_dnorm = math.sqrt(sum(v.double().square().sum().item() for v in deltas.values()))
            expected_descent = -2.0 * sum(
                torch.dot(p.grad.detach().reshape(-1).double(), deltas[n].reshape(-1).double()).item()
                for n, p in named
            )
            self.assertAlmostEqual(upd_metrics["optimizer/all/parameter_norm"], expected_wnorm, places=6)
            self.assertAlmostEqual(upd_metrics["optimizer/all/update_norm"], expected_dnorm, places=6)
            self.assertAlmostEqual(upd_metrics["optimizer/all/first_order_descent"], expected_descent, places=6)
            self.assertIn("optimizer/muon/angular_step", upd_metrics)
            self.assertIn("optimizer/adamw/update_to_parameter_norm", upd_metrics)
            self.assertIn("parameter_groups/attention_qkv/update_norm", upd_metrics)
            self.assertIn("parameter_groups/embeddings/update_norm", upd_metrics)

            # Manual Muon momentum norm check
            muon_opt = wrapper.optimizers["muon"]
            expected_muon_mnorm = math.sqrt(sum(
                muon_opt.state[p]["momentum_buffer"].double().square().sum().item()
                for g in muon_opt.param_groups for p in g["params"]
            ))
            self.assertAlmostEqual(mom_metrics["momentum/muon/momentum_norm"], expected_muon_mnorm, places=6)
            self.assertGreater(mom_metrics["momentum/adamw/precond_inv_rms"], 0.0)
            self.assertGreater(mom_metrics["momentum/adamw/effective_lr_rms"], 0.0)
            self.assertGreater(mom_metrics["momentum/adamw/snr_rms"], 0.0)
            self.assertIn("momentum/muon_groups/attention_qkv/grad_momentum_cosine", mom_metrics)
            self.assertIn("momentum/adamw_groups/embeddings/snr_rms", mom_metrics)

            curr_grads = {n: p.grad.detach().clone() for n, p in named}
            if step == 1:
                assert prev_grads is not None and prev_updates is not None
                consec = compute_consecutive_cosines(
                    prev_grads, curr_grads, prev_updates, deltas, opt_by_param, named,
                )
                self.assertTrue(-1.0 <= consec["diagnostics/consecutive_grad_cosine"] <= 1.0)
                self.assertTrue(-1.0 <= consec["momentum/muon/consecutive_update_cosine"] <= 1.0)
                self.assertTrue(-1.0 <= consec["momentum/adamw/consecutive_grad_cosine"] <= 1.0)
            prev_grads = curr_grads
            prev_updates = {n: d.clone() for n, d in deltas.items()}
            wrapper.step_schedule()

    def test_directional_eos_metrics_match_exact_quadratic(self):
        p = torch.nn.Parameter(torch.tensor([3.0, -2.0], dtype=torch.float64))
        curv = torch.tensor([2.0, 0.5], dtype=torch.float64)
        lr = 1.0  # At eigenvalue 2.0, lr * 2.0 == 2.0 along x_0!
        g_before = curv * p.detach()
        loss_before = float(0.5 * torch.sum(curv * p.detach().square()).item())
        delta = -lr * g_before
        p_after = p.detach() + delta
        g_after = curv * p_after
        loss_after = float(0.5 * torch.sum(curv * p_after.square()).item())

        eos = compute_directional_eos_metrics(
            loss_before=loss_before,
            loss_after=loss_after,
            g_before={"embeddings.weight": g_before},
            g_after={"embeddings.weight": g_after},
            deltas={"embeddings.weight": delta},
            optimizer_by_param={id(p): "adamw"},
            named_parameters=[("embeddings.weight", p)],
        )
        rayleigh = float(torch.sum(curv * g_before.square()) / torch.sum(g_before.square()))
        self.assertAlmostEqual(eos["eos/directional_sharpness"], rayleigh, places=8)
        self.assertAlmostEqual(eos["eos/preconditioned_directional_sharpness"], lr * rayleigh, places=8)
        self.assertAlmostEqual(eos["eos/taylor_overshoot_ratio"], lr * rayleigh, places=8)
        self.assertAlmostEqual(
            eos["eos/optimizers/adamw/directional_sharpness"], eos["eos/directional_sharpness"], places=8,
        )
        self.assertAlmostEqual(
            eos["eos/groups/embeddings/directional_sharpness"], eos["eos/directional_sharpness"], places=8,
        )

    def test_hessian_sharpness_finite_and_preserves_weights_and_rng(self):
        torch.manual_seed(11)
        model = DecoderTransformer(model_config(qk_norm=True, split_qkv_projections=True))
        cfg = OptimizerConfig(
            kind="muon_adamw",
            lr=0.01,
            adamw=AdamWConfig(fused=False, weight_decay=0.0),
            schedule=ScheduleConfig(kind="wsd", warmup_steps=0, min_lr=0.0),
        )
        wrapper = Optimizer(cfg, model, total_steps=8)
        opt_by_param = optimizer_name_by_parameter(wrapper.optimizers)
        inputs = torch.randint(0, 32, (2, 8))
        targets = torch.randint(0, 32, (2, 8))
        model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten()).backward()
        wrapper.step_optimizer()
        model.zero_grad(set_to_none=True)

        orig_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
        py_rng = random.getstate()
        torch_rng = torch.get_rng_state().clone()
        dist_ctx = DistributedContext(
            strategy="none", backend="gloo", rank=0, local_rank=0, world_size=1, device=torch.device("cpu"),
        )
        warm: dict[str, list[torch.Tensor]] = {}
        metrics = compute_hessian_sharpness(
            model,
            wrapper.optimizers,
            opt_by_param,
            (inputs, targets),
            distributed=dist_ctx,
            power_iters=6,
            seed=42,
            warm_vecs=warm,
        )
        for key in (
            "eos/hessian_lambda_max",
            "eos/hessian_muon_lambda_max",
            "eos/hessian_adamw_precond_lambda_max",
            "eos/adamw_aeos_threshold",
            "eos/adamw_precond_sharpness_ratio",
        ):
            self.assertIn(key, metrics)
            self.assertTrue(math.isfinite(metrics[key]))
            self.assertGreater(metrics[key], 0.0)
        for name, param in model.named_parameters():
            self.assertTrue(torch.equal(param, orig_weights[name]), f"weight modified for {name}")
        self.assertEqual(random.getstate(), py_rng)
        self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))

    def test_residual_variants_block_attnres_and_mhc_init_grad_and_grouping(self):
        std_cfg = ModelConfig(
            vocab_size=32, n_blocks=4, embed_dim=16, attn_heads=4, ffn_dim=32, seq_len=8,
            qk_norm=True, split_qkv_projections=True,
        )
        std_model = DecoderTransformer(std_cfg)
        self.assertEqual(std_model.residual_kind, "standard")
        self.assertFalse(hasattr(std_model, "attnres_attn_gates"))
        self.assertFalse(hasattr(std_model, "mhc_attn_layers"))

        # Block AttnRes: zero query preserved after gpt_scaled reset, clean forward/backward, grouping
        attnres_cfg = ModelConfig(
            vocab_size=32, n_blocks=4, embed_dim=16, attn_heads=4, ffn_dim=32, seq_len=8,
            qk_norm=True, split_qkv_projections=True,
            initialization="gpt_scaled", residual_kind="block_attnres", attnres_blocks=2,
        )
        attnres_model = DecoderTransformer(attnres_cfg)
        for gate in attnres_model.attnres_attn_gates:
            self.assertTrue(torch.all(gate.query == 0.0))
        self.assertTrue(torch.all(attnres_model.attnres_final_gate.query == 0.0))
        x = torch.randint(0, 32, (2, 8))
        y = torch.randint(0, 32, (2, 8))
        out = attnres_model(x)
        self.assertEqual(out.shape, (2, 8, 32))
        torch.nn.functional.cross_entropy(out.flatten(0, 1), y.flatten()).backward()
        self.assertIsNotNone(attnres_model.attnres_final_gate.query.grad)
        opt_ar = Optimizer(
            OptimizerConfig(kind="muon_adamw", lr=0.01, adamw=AdamWConfig(fused=False), schedule=ScheduleConfig(warmup_steps=0)),
            attnres_model,
            total_steps=4,
        )
        ar_muon_names = {
            n for p, n in ((p, n) for n, p in attnres_model.named_parameters())
            if optimizer_name_by_parameter(opt_ar.optimizers)[id(p)] == "muon"
        }
        self.assertFalse(any("attnres_" in n for n in ar_muon_names))

        # mHC: Sinkhorn doubly stochastic row/col sums, identity b_res init, no residual params in Muon
        logits = torch.randn(2, 4, 4, 4)
        ds = sinkhorn_knopp(logits, iters=20)
        torch.testing.assert_close(ds.sum(dim=-1), torch.ones(2, 4, 4), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ds.sum(dim=-2), torch.ones(2, 4, 4), rtol=1e-5, atol=1e-5)
        mhc_cfg = ModelConfig(
            vocab_size=32, n_blocks=3, embed_dim=16, attn_heads=4, ffn_dim=32, seq_len=8,
            qk_norm=True, split_qkv_projections=True,
            initialization="gpt_scaled", residual_kind="mhc", mhc_streams=4, mhc_sinkhorn_iters=15,
        )
        mhc_model = DecoderTransformer(mhc_cfg)
        sub = mhc_model.mhc_attn_layers[0]
        torch.testing.assert_close(sub.b_res, 4.0 * torch.eye(4))
        self.assertAlmostEqual(float(torch.sigmoid(sub.b_pre)[0].item()), 0.25, places=6)
        torch.testing.assert_close(2.0 * torch.sigmoid(sub.b_post), torch.ones(4))
        out_mhc = mhc_model(x)
        self.assertEqual(out_mhc.shape, (2, 8, 32))
        torch.nn.functional.cross_entropy(out_mhc.flatten(0, 1), y.flatten()).backward()
        self.assertIsNotNone(sub.phi_res.weight.grad)
        opt_mhc = Optimizer(
            OptimizerConfig(kind="muon_adamw", lr=0.01, adamw=AdamWConfig(fused=False), schedule=ScheduleConfig(warmup_steps=0)),
            mhc_model,
            total_steps=4,
        )
        opt_map = optimizer_name_by_parameter(opt_mhc.optimizers)
        for n, p in mhc_model.named_parameters():
            if "mhc_" in n:
                self.assertNotEqual(opt_map[id(p)], "muon")

    def test_hyperball_muon_preserves_frobenius_norm_and_spectral_mup_scaling(self):
        torch.manual_seed(17)
        model = DecoderTransformer(ModelConfig(
            vocab_size=32, n_blocks=2, embed_dim=16, attn_heads=4, ffn_dim=32, seq_len=8,
            qk_norm=True, split_qkv_projections=True,
        ))
        cfg = OptimizerConfig(
            kind="muon_adamw",
            lr=0.02,
            adamw=AdamWConfig(fused=False, weight_decay=0.0),
            muon=MuonConfig(hyperball=True, weight_decay=0.05, adjust_lr_fn="match_rms_adamw"),
            schedule=ScheduleConfig(kind="wsd", warmup_steps=0, min_lr=0.0),
        )
        wrapper = Optimizer(cfg, model, total_steps=6)
        muon_opt = wrapper.optimizers["muon"]
        muon_params = [p for g in muon_opt.param_groups for p in g["params"]]
        radii0 = [float(p.detach().float().norm().item()) for p in muon_params]

        x = torch.randint(0, 32, (2, 8))
        y = torch.randint(0, 32, (2, 8))
        for _step in range(5):
            model.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
            wrapper.step_optimizer()
            for p, r0 in zip(muon_params, radii0):
                self.assertAlmostEqual(float(p.detach().float().norm().item()), r0, places=5)
            wrapper.step_schedule()

        # Final LR=0 step must be an exact no-op on Muon weights
        before_zero = [p.detach().clone() for p in muon_params]
        model.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        wrapper.step_optimizer()
        for p, prev in zip(muon_params, before_zero):
            torch.testing.assert_close(p, prev)

        # state_dict round-trip preserves hyperball radius
        saved_state = copy.deepcopy(muon_opt.state_dict())
        reloaded = Optimizer(cfg, model, total_steps=6)
        reloaded.optimizers["muon"].load_state_dict(saved_state)
        for p, r0 in zip(muon_params, radii0):
            self.assertAlmostEqual(
                float(reloaded.optimizers["muon"].state[p]["hyperball_radius"]), r0, places=5,
            )

        # spectral_mup helper matches sqrt(rows / cols)
        from components.optimizer import _adjust_lr
        self.assertAlmostEqual(_adjust_lr(0.1, "spectral_mup", (64, 16)), 0.2, places=7)
        self.assertAlmostEqual(_adjust_lr(0.1, "spectral_mup", (16, 64)), 0.05, places=7)

    def test_norm_subgroups_invariance_and_activation_sink_diagnostics(self):
        self.assertEqual(norm_subgroup_name("layers.0.attn.q_norm.weight"), "qk_norm")
        self.assertEqual(norm_subgroup_name("layers.0.attn.k_norm.weight"), "qk_norm")
        self.assertEqual(norm_subgroup_name("layers.0.attn_norm.weight"), "block_norm")
        self.assertEqual(norm_subgroup_name("layers.0.ffn_norm.weight"), "block_norm")
        self.assertEqual(norm_subgroup_name("norm.weight"), "final_norm")
        self.assertIsNone(norm_subgroup_name("embeddings.weight"))

        for kind in ("standard", "block_attnres", "mhc"):
            with self.subTest(residual_kind=kind):
                torch.manual_seed(21)
                cfg = ModelConfig(
                    vocab_size=32, n_blocks=3, embed_dim=16, attn_heads=4, ffn_dim=32, seq_len=8,
                    qk_norm=True, split_qkv_projections=True,
                    residual_kind=kind, attnres_blocks=2, mhc_streams=2, mhc_sinkhorn_iters=6,
                )
                model = DecoderTransformer(cfg)
                wrapper = Optimizer(
                    OptimizerConfig(kind="muon_adamw", lr=0.01, adamw=AdamWConfig(fused=False), schedule=ScheduleConfig(warmup_steps=0)),
                    model, total_steps=4,
                )
                opt_by_param = optimizer_name_by_parameter(wrapper.optimizers)
                x = torch.randint(0, 32, (2, 8))
                x[:, 0] = 1
                x[0, 4] = 1
                y = torch.randint(0, 32, (2, 8))
                model.zero_grad(set_to_none=True)
                before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
                torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
                wrapper.step_optimizer()
                named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
                deltas = {n: p.detach() - before[n] for n, p in named}
                upd = compute_update_diagnostics(
                    named, before_params=before, deltas=deltas, optimizer_by_param=opt_by_param,
                )
                self.assertIn("invariances/qk_norm/grad_x_weight_norm", upd)
                self.assertIn("invariances/block_norm/grad_x_weight_norm", upd)
                self.assertIn("invariances/final_norm/grad_x_weight_norm", upd)
                self.assertIn("parameter_groups/qk_norm/update_norm", upd)

                # Probe weight and RNG invariance across two steps
                orig_weights = {n: p.detach().clone() for n, p in model.named_parameters()}
                py_rng = random.getstate()
                torch_rng = torch.get_rng_state().clone()
                m1, h1 = compute_activation_and_sink_diagnostics(model, (x, y), bos_id=1)
                self.assertEqual(len(h1), 4)
                self.assertIn("activation/residual_growth_ratio", m1)
                self.assertIn("activation/logits_centered_rms", m1)
                self.assertIn("attention/max_logit_global", m1)
                self.assertIn("attention/sink_pos0_mean", m1)
                self.assertIn("attention/bos_midseq_mass", m1)
                for n, p in model.named_parameters():
                    self.assertTrue(torch.equal(p, orig_weights[n]))
                self.assertEqual(random.getstate(), py_rng)
                self.assertTrue(torch.equal(torch.get_rng_state(), torch_rng))

                m2, _ = compute_activation_and_sink_diagnostics(
                    model, (x, y), prev_hidden=h1, init_hidden=h1, bos_id=1,
                )
                self.assertAlmostEqual(m2["coord_check/step_delta_h_ratio_mean"], 0.0, places=6)
                self.assertAlmostEqual(m2["coord_check/cum_delta_h_ratio_mean"], 0.0, places=6)
                self.assertEqual(len(model._forward_hooks), 0)


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.config = PretrainingConfig.from_dict({
            "name": "loaders", "model": model_config().to_dict(),
            "training": {"batch_size": 3},
            "runtime": {"num_workers": 0, "pin_memory": False, "dataset_dir": "/unused"},
            "train_dataset": {"path": "unused"}, "validation_dataset": {"path": "unused"},
        })

    def tearDown(self):
        self.directory.cleanup()

    def artifact(self, name, token_count=81, sample=None):
        path = self.root / name
        path.mkdir()
        shards = []
        for index, start in enumerate(range(0, token_count, 7)):
            tokens = list(range(start, min(start + 7, token_count)))
            filename = f"tokens-{index:04d}.bin"
            (path / filename).write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
            shards.append({"file": filename, "tokens": len(tokens)})
        metadata = {"storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                    "token_count": token_count, "shards": shards}
        if sample is not None:
            metadata["fixed_evaluation_sample"] = {
                "sequence_length": 8, "block_count": len(sample),
                "blocks": [{"start_token": start} for start in sample],
            }
        (path / "metadata.json").write_text(json.dumps(metadata))
        return path

    def test_explicit_paths_shifted_blocks_and_validation_tail(self):
        path = self.artifact("arbitrary-name")
        validation = ValidationDataLoader(path, self.config)
        self.assertEqual([len(x) for x, _ in validation], [3, 3, 3, 1])
        blocks = torch.cat([x for x, _ in validation])
        targets = torch.cat([y for _, y in validation])
        self.assertEqual(blocks[1].tolist(), list(range(8, 16)))
        self.assertTrue(torch.equal(targets, blocks + 1))
        self.assertEqual(validation.dataset.shard_paths[0].parent, path)
        training = TrainDataLoader(path, self.config)
        self.assertEqual([len(x) for x, _ in training], [3, 3, 3])
        self.assertFalse(training.persistent_workers)
        self.assertIsNone(training.prefetch_factor)

    def test_epoch_shuffle_and_consumed_cursor_leave_model_rng_alone(self):
        loader = TrainDataLoader(self.artifact("train"), self.config)
        rng = torch.get_rng_state().clone()
        batches = [x.clone() for x, _ in loader]
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        loader.set_epoch(0)
        repeated = [x for x, _ in loader]
        for first, second in zip(batches, repeated):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        loader.set_epoch(0, start_batch=1)
        remaining = [x for x, _ in loader]
        self.assertEqual(len(remaining), 2)
        for first, second in zip(batches[1:], remaining):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        loader.set_epoch(1)
        self.assertFalse(torch.equal(batches[0], next(iter(loader))[0]))

    def test_fixed_validation_sample_is_complete_and_repeatable(self):
        starts = [0, 11, 25, 38, 50]
        path = self.artifact("fixed", sample=starts)
        loader = ValidationDataLoader(path, self.config)
        batches = [x for x, _ in loader]
        self.assertEqual([len(x) for x in batches], [3, 2])
        self.assertEqual(torch.cat(batches)[:, 0].tolist(), starts)
        self.assertEqual(torch.cat([x for x, _ in loader])[:, 0].tolist(), starts)
        config = self.config.with_overrides({"evaluation.steps": 1})
        with self.assertRaisesRegex(ValueError, "complete fixed"):
            ValidationDataLoader(path, config)
        with self.assertRaisesRegex(ValueError, "must not be used as training"):
            TrainDataLoader(path, self.config)
        with self.assertRaisesRegex(ValueError, "model.seq_len"):
            TokenBlockDataset(path, 4)

    def test_worker_prefetch_does_not_advance_resume_cursor(self):
        config = self.config.with_overrides({
            "runtime.num_workers": 1, "runtime.persistent_workers": False,
            "runtime.prefetch_factor": 3,
        })
        loader = TrainDataLoader(self.artifact("prefetch"), config)
        expected = list(loader.batch_sampler)
        iterator = iter(loader)
        next(iterator)
        self.assertEqual(loader.batch_sampler.start_batch, 0)
        del iterator
        loader.set_epoch(0, start_batch=1)
        self.assertEqual(list(loader.batch_sampler), expected[1:])

    def test_corrupt_shards_and_small_training_data_fail(self):
        small = self.artifact("small", token_count=17)
        with self.assertRaisesRegex(ValueError, "too small"):
            TrainDataLoader(small, self.config)
        path = self.artifact("corrupt")
        (path / "tokens-0000.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "bytes, expected"):
            ValidationDataLoader(path, self.config)


if __name__ == "__main__":
    unittest.main()
