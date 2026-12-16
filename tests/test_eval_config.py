"""Tests for evaluation and dataset-statistics TOML configs and CLI entry points."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from config import (
    DatasetEntryConfig,
    DatasetStatsConfig,
    EvalConfig,
    EvalModelConfig,
    EvalSuiteConfig,
    ModelConfig,
    RoPEScalingConfig,
)
from pavullmo import dataset_stats as dataset_stats_cli
from pavullmo import evaluate as evaluate_cli


class EvalConfigTests(unittest.TestCase):
    def test_eval_config_round_trip_and_compact_string(self):
        cfg = EvalConfig(
            name="trial_eval",
            models=[
                EvalModelConfig(
                    id="pavullmo-35m",
                    backend="pavullmo",
                    role="base",
                    path="artifacts/runs/run_1",
                    tokenizer="artifacts/tokenizers/production_16k/tokenizer.model",
                    all_checkpoints=True,
                    checkpoint_stride=2,
                ),
                EvalModelConfig(
                    id="minerva-350m",
                    backend="hf",
                    role="baseline",
                    path="SapienzaNLP/Minerva-350M-base-v1.0",
                ),
            ],
            suites=[
                EvalSuiteConfig(
                    name="ita_base",
                    kind="itabench",
                    tasks=["itabench_adapt_cloze", "itabench_adapt_mc"],
                    limit=20,
                )
            ],
        )
        toml_text = cfg.to_toml()
        self.assertEqual(EvalConfig.from_toml(toml_text).to_dict(), cfg.to_dict())
        compact = cfg.to_string()
        self.assertEqual(EvalConfig.from_string(compact).to_dict(), cfg.to_dict())

    def test_eval_config_validation_rules(self):
        with self.assertRaisesRegex(ValueError, "requires a tokenizer"):
            EvalConfig(
                name="missing_tok",
                models=[EvalModelConfig(id="p1", backend="pavullmo", path="runs/x")],
                suites=[EvalSuiteConfig(name="ita", kind="itabench")],
            )

        # val_loss suite does not require a tokenizer path.
        val_only = EvalConfig(
            name="val_only",
            models=[EvalModelConfig(id="p1", backend="pavullmo", path="runs/x")],
            suites=[EvalSuiteConfig(name="loss", kind="val_loss", tasks=["validation"])],
        )
        self.assertEqual(val_only.suites[0].kind, "val_loss")

        with self.assertRaisesRegex(ValueError, "unique ids"):
            EvalConfig(
                name="dup_models",
                models=[
                    EvalModelConfig(id="m1", backend="hf", path="a"),
                    EvalModelConfig(id="m1", backend="hf", path="b"),
                ],
                suites=[EvalSuiteConfig(name="s1", kind="lm_eval", tasks=["x"])],
            )

        with self.assertRaisesRegex(ValueError, "only supported for backend='pavullmo'"):
            EvalModelConfig(
                id="bad_hf",
                backend="hf",
                path="SapienzaNLP/Minerva-350M-base-v1.0",
                all_checkpoints=True,
            )

        with self.assertRaisesRegex(ValueError, "batch_size"):
            EvalModelConfig(id="bad_bs", backend="hf", path="x", batch_size="0")

    def test_bundled_presets_compose_with_cli_helpers(self):
        cfg = evaluate_cli.prepare_eval_config(
            "itabench_base",
            {"name": "baselines_itabench"},
            extends=["baselines_all"],
        )
        self.assertEqual(cfg.name, "baselines_itabench")
        self.assertEqual(len(cfg.models), 6)
        self.assertEqual(cfg.suites[0].kind, "itabench")
        self.assertEqual(
            cfg.suites[0].tasks,
            ["itabench_adapt_cloze", "itabench_adapt_mc", "itabench_trans_it-it"],
        )

    def test_dataset_stats_config_composition_and_validation(self):
        cfg = dataset_stats_cli.prepare_dataset_stats_config(
            "dataset_stats_example",
            {"name": "audit_1"},
        )
        self.assertEqual(cfg.name, "audit_1")
        self.assertEqual(cfg.datasets[0].stage, "pretraining")

        with self.assertRaisesRegex(ValueError, "unique names"):
            DatasetStatsConfig(
                name="dup",
                datasets=[
                    DatasetEntryConfig(name="d1", stage="pretraining", path="a"),
                    DatasetEntryConfig(name="d1", stage="sft", path="b"),
                ],
            )

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg_path = root / "stats.toml"
            cfg.save(cfg_path)
            reloaded = DatasetStatsConfig.load(cfg_path)
            self.assertEqual(reloaded.to_dict(), cfg.to_dict())

    def test_rope_scaling_config_round_trip_and_validation(self):
        default_model = ModelConfig()
        self.assertEqual(default_model.rope_scaling.kind, "none")

        yarn_auto = ModelConfig(
            n_blocks=2,
            embed_dim=64,
            attn_heads=2,
            ffn_dim=128,
            seq_len=4096,
            rope_scaling=RoPEScalingConfig(
                kind="yarn",
                original_seq_len=1024,
                beta_fast=32.0,
                beta_slow=1.0,
                attention_factor="auto",
            ),
        )
        self.assertEqual(
            ModelConfig.from_toml(yarn_auto.to_toml()).to_dict(),
            yarn_auto.to_dict(),
        )

        yarn_numeric = ModelConfig(
            seq_len=2048,
            rope_scaling=RoPEScalingConfig(
                kind="yarn",
                original_seq_len=1024,
                attention_factor=1.15,
            ),
        )
        self.assertEqual(
            ModelConfig.from_toml(yarn_numeric.to_toml()).to_dict(),
            yarn_numeric.to_dict(),
        )

        with self.assertRaisesRegex(ValueError, "original_seq_len must be positive"):
            ModelConfig(
                seq_len=2048,
                rope_scaling=RoPEScalingConfig(kind="yarn", original_seq_len=0),
            )

        with self.assertRaisesRegex(ValueError, "must not exceed model.seq_len"):
            ModelConfig(
                seq_len=1024,
                rope_scaling=RoPEScalingConfig(kind="yarn", original_seq_len=2048),
            )

        with self.assertRaisesRegex(ValueError, "beta_fast must exceed beta_slow"):
            RoPEScalingConfig(
                kind="yarn",
                original_seq_len=1024,
                beta_fast=1.0,
                beta_slow=2.0,
            )

        with self.assertRaisesRegex(ValueError, "attention_factor must be positive"):
            RoPEScalingConfig(
                kind="yarn",
                original_seq_len=1024,
                attention_factor=0.0,
            )

    def test_chat_eval_config_fields_and_presets(self):
        with self.assertRaisesRegex(ValueError, "requires model.apply_chat_template=true"):
            EvalModelConfig(
                id="bad_multiturn",
                backend="hf",
                path="Qwen/Qwen2.5-0.5B-Instruct",
                fewshot_as_multiturn=True,
                apply_chat_template=False,
            )

        cfg = evaluate_cli.prepare_eval_config(
            "itabench_chat",
            {"name": "chat_trial"},
            extends=["baselines_chat_small"],
        )
        self.assertEqual(cfg.name, "chat_trial")
        self.assertEqual([m.id for m in cfg.models], ["qwen2.5-0.5b-instruct", "smollm2-360m-instruct"])
        self.assertTrue(all(m.apply_chat_template for m in cfg.models))
        self.assertEqual([s.name for s in cfg.suites], ["itabench_chat_ifeval", "itabench_chat_gsm8k"])

        styled = EvalModelConfig(
            id="chat_m",
            backend="pavullmo",
            path="runs/x",
            tokenizer="tok.model",
            apply_chat_template=True,
            system_instruction="Rispondi in italiano.",
            fewshot_as_multiturn=True,
        )
        self.assertEqual(styled.system_instruction, "Rispondi in italiano.")
        self.assertTrue(styled.fewshot_as_multiturn)

        cfg_all = evaluate_cli.prepare_eval_config(
            "itabench_chat",
            {"name": "chat_all"},
            extends=["baselines_chat_all"],
        )
        self.assertEqual(len(cfg_all.models), 4)


if __name__ == "__main__":
    unittest.main()
