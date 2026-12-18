"""Unit tests for opt-in NVTX annotations and cudaProfilerApi capture windows."""

from __future__ import annotations

import os
from contextlib import contextmanager
import unittest
from unittest.mock import patch

import torch

from components.optimizer import Optimizer
from components.profiling import (
    cuda_profiler_start,
    cuda_profiler_stop,
    nvtx_enabled,
    nvtx_range,
    parse_profile_step_window,
)
from config import OptimizerConfig
from model import DecoderTransformer

import test_trainer as fixtures


class ProfilingHelperTests(unittest.TestCase):
    def test_parse_profile_step_window(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(parse_profile_step_window())

        with patch.dict(
            os.environ,
            {"PAVULLMO_PROFILE_START_STEP": "11", "PAVULLMO_PROFILE_STOP_STEP": "15"},
            clear=True,
        ):
            self.assertEqual(parse_profile_step_window(), (11, 15))

        with patch.dict(
            os.environ,
            {"PAVULLMO_PROFILE_START_STEP": "3", "PAVULLMO_PROFILE_STOP_STEP": "3"},
            clear=True,
        ):
            self.assertEqual(parse_profile_step_window(), (3, 3))

        for bad_env in (
            {"PAVULLMO_PROFILE_START_STEP": "2"},
            {"PAVULLMO_PROFILE_STOP_STEP": "5"},
            {"PAVULLMO_PROFILE_START_STEP": "0", "PAVULLMO_PROFILE_STOP_STEP": "2"},
            {"PAVULLMO_PROFILE_START_STEP": "5", "PAVULLMO_PROFILE_STOP_STEP": "3"},
            {"PAVULLMO_PROFILE_START_STEP": "abc", "PAVULLMO_PROFILE_STOP_STEP": "5"},
        ):
            with self.subTest(bad_env=bad_env), patch.dict(os.environ, bad_env, clear=True):
                with self.assertRaises(ValueError):
                    parse_profile_step_window()

    def test_nvtx_enabled_and_cpu_noops(self) -> None:
        for val in ("", "0", "false"):
            with self.subTest(val=val), patch.dict(os.environ, {"PAVULLMO_NVTX": val}, clear=True):
                with patch("torch.cuda.is_available", return_value=True):
                    self.assertFalse(nvtx_enabled())

        with patch.dict(os.environ, {"PAVULLMO_NVTX": "1"}, clear=True):
            with patch("torch.cuda.is_available", return_value=True):
                self.assertTrue(nvtx_enabled())
            with patch("torch.cuda.is_available", return_value=False):
                self.assertFalse(nvtx_enabled())

        with nvtx_range("noop", enabled=False):
            pass
        cuda_profiler_start(torch.device("cpu"))
        cuda_profiler_stop(torch.device("cpu"))

    def test_optimizer_step_emits_nvtx_ranges(self) -> None:
        cfg = OptimizerConfig(
            kind="muon_adamw",
            adamw={"fused": False},
            schedule={"warmup_steps": 1},
        )
        model = DecoderTransformer(OptimizerStepModelConfig())
        tokens = torch.randint(0, 32, (2, 8))
        logits = model(tokens)
        logits.square().mean().backward()

        optimizer = Optimizer(cfg, model, total_steps=4)
        recorded: list[tuple[str, bool]] = []

        @contextmanager
        def fake_range(name: str, *, enabled: bool):
            recorded.append((name, enabled))
            yield

        with patch("components.optimizer.nvtx_range", side_effect=fake_range):
            optimizer.step_optimizer(nvtx=True)

        self.assertEqual(recorded, [("optimizer/adamw", True), ("optimizer/muon", True)])


def OptimizerStepModelConfig():
    from config import ModelConfig

    return ModelConfig(
        vocab_size=32,
        n_blocks=1,
        embed_dim=16,
        attn_heads=4,
        ffn_dim=32,
        seq_len=8,
    )


class TrainerProfilingWindowTests(unittest.TestCase):
    setUp = fixtures.TrainerTests.setUp
    tearDown = fixtures.TrainerTests.tearDown
    artifact = fixtures.TrainerTests.artifact
    config = fixtures.TrainerTests.config
    trainer = fixtures.TrainerTests.trainer

    def test_profiler_unset_never_triggers(self) -> None:
        cfg = self.config().with_overrides({"training.max_steps": 3, "optimizer.schedule.warmup_steps": 1})
        events: list[str] = []
        with patch.dict(os.environ, {}, clear=True):
            trainer = self.trainer(cfg)
            with patch("components.pretraining_trainer.cuda_profiler_start", side_effect=lambda _: events.append("start")), \
                    patch("components.pretraining_trainer.cuda_profiler_stop", side_effect=lambda _: events.append("stop")):
                trainer.train()
        self.assertEqual(trainer.global_step, 3)
        self.assertEqual(events, [])

    def test_profile_step_window_starts_and_stops_at_exact_steps(self) -> None:
        cfg = self.config().with_overrides({"training.max_steps": 4, "optimizer.schedule.warmup_steps": 1})
        events: list[tuple[str, int]] = []
        with patch.dict(
            os.environ,
            {"PAVULLMO_PROFILE_START_STEP": "2", "PAVULLMO_PROFILE_STOP_STEP": "3"},
            clear=True,
        ):
            trainer = self.trainer(cfg)
            with patch("components.pretraining_trainer.cuda_profiler_start", side_effect=lambda _: events.append(("start", trainer.global_step))), \
                    patch("components.pretraining_trainer.cuda_profiler_stop", side_effect=lambda _: events.append(("stop", trainer.global_step))):
                trainer.train()
        self.assertEqual(trainer.global_step, 4)
        self.assertEqual(events, [("start", 1), ("stop", 3)])

    def test_profile_stops_in_finally_on_exception(self) -> None:
        cfg = self.config().with_overrides({"training.max_steps": 4, "optimizer.schedule.warmup_steps": 1})
        events: list[tuple[str, int]] = []
        with patch.dict(
            os.environ,
            {"PAVULLMO_PROFILE_START_STEP": "2", "PAVULLMO_PROFILE_STOP_STEP": "4"},
            clear=True,
        ):
            trainer = self.trainer(cfg)
            original_update = trainer._update

            def failing_on_step_two(iterator):
                if trainer.global_step == 1:
                    raise RuntimeError("boom")
                return original_update(iterator)

            trainer._update = failing_on_step_two
            with patch("components.pretraining_trainer.cuda_profiler_start", side_effect=lambda _: events.append(("start", trainer.global_step))), \
                    patch("components.pretraining_trainer.cuda_profiler_stop", side_effect=lambda _: events.append(("stop", trainer.global_step))):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    trainer.train()
        self.assertEqual(events, [("start", 1), ("stop", 1)])


if __name__ == "__main__":
    unittest.main()
