"""Position scaling is determined entirely by the saved model configuration."""

import math
import unittest

import torch

from config import ModelConfig, PretrainingConfig
from model.model import RoPE
from pavullmo.pretrain import parse_overrides, prepare_config


class RoPEScalingTests(unittest.TestCase):
    def test_preset_overrides_and_snapshots(self):
        overrides = parse_overrides([
            "name=extended;init.base_checkpoint=runs/base;model.seq_len=4096;"
            "model.rope_scaling.kind=yarn;model.rope_scaling.original_seq_len=1024"
        ])
        config = prepare_config("10m_tuned_config", None, overrides)
        self.assertEqual(config.init.base_checkpoint, "runs/base")
        self.assertEqual(config.model.rope_scaling.kind, "yarn")
        self.assertEqual(config.model.rope_scaling.attention_factor, "auto")
        preset = prepare_config(
            "10m_tuned_config", None, {"name": "extended", "init.base_checkpoint": "runs/base"},
            extends=["yarn_4k_config"],
        )
        self.assertEqual(preset, config)
        self.assertEqual(PretrainingConfig.from_toml(config.to_toml()), config)
        self.assertEqual(PretrainingConfig.from_string(config.to_string()), config)

    def test_invalid_scaling(self):
        for settings in (
            {"kind": "linear"}, {"kind": "yarn"}, {"kind": "unknown"},
            {"kind": "linear", "original_seq_len": 1025},
            {"kind": "yarn", "original_seq_len": 128, "beta_fast": 1.0},
            {"kind": "yarn", "original_seq_len": 128, "attention_factor": 0.0},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ModelConfig(rope_scaling=settings)
        with self.assertRaisesRegex(ValueError, "rope_base"):
            ModelConfig(rope_base=1.0, rope_scaling={"kind": "yarn", "original_seq_len": 128})

    def test_linear_interpolation_and_nonpersistent_cache(self):
        base = RoPE(ModelConfig(seq_len=16))
        linear = RoPE(ModelConfig(seq_len=64, rope_scaling={"kind": "linear", "original_seq_len": 16}))
        self.assertFalse(linear.state_dict())
        torch.testing.assert_close(linear.rope_cos[::4], base.rope_cos, rtol=0, atol=0)
        torch.testing.assert_close(linear.rope_sin[::4], base.rope_sin, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "exceeds RoPE limit"):
            linear(torch.ones(1, 65, 64))

    def test_yarn_fast_transition_and_slow_pairs(self):
        # With 64 dimensions and base 10000 the default thresholds for 1024
        # tokens round outwards to rotary pairs 5 and 18.
        config = ModelConfig(seq_len=4096, rope_scaling={"kind": "yarn", "original_seq_len": 1024})
        rope = RoPE(config)
        for pair in (0, 5, 10, 18, 31):
            fraction = min(1.0, max(0.0, (pair - 5) / 13))
            angle = 10000 ** (-pair / 32) * (1 - fraction + fraction / 4)
            multiplier = 1 + 0.1 * math.log(4)
            for column in (pair * 2, pair * 2 + 1):
                self.assertAlmostEqual(rope.rope_cos[1, column].item(), math.cos(angle) * multiplier, places=6)
                self.assertAlmostEqual(rope.rope_sin[1, column].item(), math.sin(angle) * multiplier, places=6)
        custom = RoPE(config.with_overrides({"rope_scaling.attention_factor": 1.25}))
        torch.testing.assert_close(custom.rope_cos[0], torch.full((64,), 1.25))
        identity = RoPE(config.with_overrides({"seq_len": 1024}))
        torch.testing.assert_close(identity.rope_cos, RoPE(ModelConfig()).rope_cos, rtol=0, atol=0)
