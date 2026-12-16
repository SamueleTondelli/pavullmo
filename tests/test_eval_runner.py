"""Tests for checkpoint discovery, compute budgets, suite runner, and reporting."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from config import (
    EvalConfig,
    EvalModelConfig,
    EvalRuntimeConfig,
    EvalSuiteConfig,
    ModelConfig,
    ModelMetadataOverride,
)
from config.serialization import dump_toml
from evaluation.models.checkpoints import discover_checkpoints
from evaluation.models.metadata import resolve_model_budget
from evaluation.runner import run_evaluation
from model import DecoderTransformer
from test_pavullmo_lm import _train_tiny_tokenizer


def _write_run_with_checkpoints(
    run_dir: Path,
    model_cfg: ModelConfig,
    steps_and_tokens: list[tuple[int, int | None]],
) -> None:
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for step, tokens_seen in steps_and_tokens:
        model = DecoderTransformer(model_cfg).eval()
        progress: dict[str, object] = {"global_step": step, "total_steps": 100}
        if tokens_seen is not None:
            progress["tokens_seen"] = tokens_seen
        toml_text = dump_toml(
            {
                "name": run_dir.name,
                "model": model_cfg.to_dict(),
                "training": {"batch_size": 2, "grad_accum_steps": 2},
                "train_dataset": {"path": "train_16k"},
            }
        )
        torch.save(
            {
                "format_version": 1,
                "full_state": True,
                "config_toml": toml_text,
                "trainer_state": {
                    "model": model.state_dict(),
                    "progress": progress,
                },
            },
            ckpt_dir / f"step_{step:08d}.pt",
        )


def _write_val_dataset(ds_dir: Path, vocab_size: int) -> None:
    ds_dir.mkdir(parents=True, exist_ok=True)
    tokens = torch.arange(32, dtype=torch.int64).remainder(vocab_size)
    (ds_dir / "shard_0.bin").write_bytes(tokens.to(torch.uint16).numpy().tobytes())
    (ds_dir / "metadata.json").write_text(
        json.dumps(
            {
                "storage": {
                    "dtype": "uint16",
                    "endianness": "little",
                    "layout": "flat_token_stream",
                },
                "token_count": int(tokens.numel()),
                "shards": [{"file": "shard_0.bin", "tokens": int(tokens.numel())}],
                "tokenizer": {"vocab_size": vocab_size},
            }
        ),
        encoding="utf-8",
    )


class EvalRunnerTests(unittest.TestCase):
    def test_checkpoint_discovery_stride_and_budget_resolution(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir = root / "runs" / "my_run"
            model_cfg = ModelConfig(
                vocab_size=64,
                n_blocks=1,
                embed_dim=16,
                attn_heads=2,
                ffn_dim=32,
                seq_len=8,
            )
            _write_run_with_checkpoints(
                run_dir,
                model_cfg,
                [(10, 320), (20, 640), (30, None), (40, 1280)],
            )

            cfg_strided = EvalModelConfig(
                id="p1",
                backend="pavullmo",
                path=str(run_dir),
                all_checkpoints=True,
                checkpoint_stride=2,
            )
            ckpts = discover_checkpoints(cfg_strided)
            # Steps 10, 30 (stride=2), plus final step 40.
            self.assertEqual([c.step for c in ckpts], [10, 30, 40])
            self.assertTrue(ckpts[0].tokens_seen_exact)
            self.assertFalse(ckpts[1].tokens_seen_exact)
            # Fallback estimate: step=30 * batch=2 * accum=2 * seq_len=8 = 960
            self.assertEqual(ckpts[1].tokens_seen, 960)

            budget = resolve_model_budget(cfg_strided, ckpts[0])
            self.assertGreater(budget.parameters_total, budget.parameters_non_embedding)
            self.assertEqual(budget.training_tokens, 320)
            self.assertAlmostEqual(
                budget.compute_flops_non_emb,
                6.0 * budget.parameters_non_embedding * 320,
            )

            hf_cfg = EvalModelConfig(
                id="minerva",
                backend="hf",
                role="baseline",
                path="SapienzaNLP/Minerva-350M-base-v1.0",
                metadata=ModelMetadataOverride(italian_tokens=40_000_000_000),
            )
            hf_budget = resolve_model_budget(hf_cfg)
            self.assertEqual(hf_budget.parameters_total, 350_000_000)
            self.assertEqual(hf_budget.training_tokens, 70_000_000_000)
            self.assertEqual(hf_budget.italian_tokens, 40_000_000_000)

    def test_end_to_end_itabench_trajectory_hf_and_val_loss(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)
            import sentencepiece as spm

            vocab_size = spm.SentencePieceProcessor(model_file=str(tok_path)).vocab_size()
            model_cfg = ModelConfig(
                vocab_size=vocab_size,
                n_blocks=1,
                embed_dim=16,
                attn_heads=2,
                ffn_dim=32,
                seq_len=16,
            )
            run_dir = root / "runs" / "pav_run"
            _write_run_with_checkpoints(
                run_dir,
                model_cfg,
                [(10, 1000), (20, 2000)],
            )
            _write_val_dataset(root / "datasets" / "val_tiny", vocab_size)
            itabench_tasks = root / "benchmarks" / "ita-bench" / "tasks"
            itabench_tasks.mkdir(parents=True)

            eval_cfg = EvalConfig(
                name="full_eval_smoke",
                models=[
                    EvalModelConfig(
                        id="pavullmo-tiny",
                        backend="pavullmo",
                        role="base",
                        path=str(run_dir),
                        tokenizer=str(tok_path),
                        all_checkpoints=True,
                        batch_size="2",
                    ),
                    EvalModelConfig(
                        id="minerva-350m",
                        backend="hf",
                        role="baseline",
                        path="SapienzaNLP/Minerva-350M-base-v1.0",
                        batch_size="2",
                    ),
                ],
                suites=[
                    EvalSuiteConfig(
                        name="itabench_base",
                        kind="itabench",
                        tasks=["itabench_adapt_cloze", "itabench_adapt_mc"],
                        limit=5,
                    ),
                    EvalSuiteConfig(
                        name="val_loss_tiny",
                        kind="val_loss",
                        tasks=["val_tiny"],
                    ),
                ],
                runtime=EvalRuntimeConfig(
                    output_dir=str(root / "evaluations"),
                    results_csv=str(root / "results" / "eval_runs.csv"),
                    benchmarks_dir=str(root / "benchmarks"),
                    dataset_dir=str(root / "datasets"),
                    device="cpu",
                    skip_existing=True,
                    generate_plots=True,
                ),
            )

            call_count = 0

            def fake_simple_evaluate(**kwargs):
                nonlocal call_count
                call_count += 1
                model_arg = kwargs["model"]
                is_hf = model_arg == "hf"
                base = 0.55 if is_hf else 0.30 + 0.05 * call_count
                return {
                    "results": {
                        "itabench_adapt_cloze": {
                            "acc,none": base,
                            "acc_stderr,none": 0.02,
                        },
                        "itabench_adapt_mc": {
                            "acc_norm,none": base + 0.05,
                            "acc_norm_stderr,none": 0.03,
                        },
                    },
                    "groups": {},
                }

            # Note: val_loss only supports pavullmo, so omit hf from val_loss?
            # Wait: let's test val_loss on pavullmo-only config first, and mock hf gracefully or separate suites.
            # Actually let's split: run itabench with both models, then run a val_loss-only config.
            ita_only_cfg = EvalConfig.from_dict(
                {**eval_cfg.to_dict(), "suites": [eval_cfg.suites[0].to_dict()]}
            )

            import lm_eval
            import lm_eval.tasks

            with patch.object(lm_eval, "simple_evaluate", side_effect=fake_simple_evaluate) as mock_eval, \
                 patch.object(lm_eval.tasks, "TaskManager", return_value=object()):
                summary = run_evaluation(ita_only_cfg)

            self.assertEqual(mock_eval.call_count, 3)  # 2 pavullmo ckpts + 1 hf baseline
            self.assertEqual(len(summary["records"]), 3)
            report_dir = Path(summary["run_dir"]) / "report"
            md_text = (report_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Model Overview & Compute Budgets", md_text)
            self.assertIn("Pre-training Checkpoint Trajectories", md_text)
            self.assertIn("pavullmo-tiny", md_text)
            self.assertIn("minerva-350m", md_text)
            self.assertTrue((report_dir / "summary.csv").is_file())
            self.assertTrue((report_dir / "comparison_itabench_base.png").is_file())
            self.assertTrue((report_dir / "compute_efficiency_itabench_base.png").is_file())
            self.assertTrue((report_dir / "trajectory_pavullmo-tiny_itabench_base.png").is_file())

            with Path(summary["results_csv"]).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 3)

            # Re-running with skip_existing=True should reuse cached JSONs without calling simple_evaluate.
            with patch.object(lm_eval, "simple_evaluate", side_effect=AssertionError("should be cached")), \
                 patch.object(lm_eval.tasks, "TaskManager", return_value=object()):
                cached_summary = run_evaluation(ita_only_cfg)
            self.assertEqual(len(cached_summary["records"]), 3)

            # Also verify real val_loss suite execution end-to-end on CPU.
            loss_cfg = EvalConfig(
                name="val_loss_smoke",
                models=[ita_only_cfg.models[0]],
                suites=[eval_cfg.suites[1]],
                runtime=eval_cfg.runtime,
            )
            loss_summary = run_evaluation(loss_cfg)
            self.assertEqual(len(loss_summary["records"]), 2)
            self.assertGreater(loss_summary["records"][0]["suite"]["macro_average"], 0.0)

    def test_itabench_relative_yaml_function_compat_restores_loader(self):
        from lm_eval.tasks import _yaml_loader
        from evaluation.suites.itabench import _relative_yaml_function_compat

        before = _yaml_loader._import_func_in_yml
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "utils.py").write_text("def greet(x):\n    return f'ciao {x}'\n", encoding="utf-8")
            sub = root / "it-x"
            sub.mkdir()
            yml = sub / "task.yaml"
            yml.write_text("fn: !function ../utils.greet\n", encoding="utf-8")

            with _relative_yaml_function_compat():
                loaded = _yaml_loader.load_yaml(yml, resolve_func=True)
                self.assertEqual(loaded["fn"]("mondo"), "ciao mondo")

        self.assertIs(_yaml_loader._import_func_in_yml, before)

    def test_sharded_workers_report_only_and_list_jobs(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tok_path = _train_tiny_tokenizer(root)
            import io
            import sentencepiece as spm
            from contextlib import redirect_stdout
            from pavullmo import evaluate as evaluate_cli

            vocab_size = spm.SentencePieceProcessor(model_file=str(tok_path)).vocab_size()
            model_cfg = ModelConfig(
                vocab_size=vocab_size,
                n_blocks=1,
                embed_dim=16,
                attn_heads=2,
                ffn_dim=32,
                seq_len=16,
            )
            run_dir = root / "runs" / "pav_run"
            _write_run_with_checkpoints(run_dir, model_cfg, [(10, 1000)])
            (root / "benchmarks" / "ita-bench" / "tasks").mkdir(parents=True)

            cfg = EvalConfig(
                name="sharded_eval",
                models=[
                    EvalModelConfig(
                        id="pavullmo-tiny",
                        backend="pavullmo",
                        role="base",
                        path=str(run_dir),
                        tokenizer=str(tok_path),
                        batch_size="2",
                    ),
                    EvalModelConfig(
                        id="minerva-350m",
                        backend="hf",
                        role="baseline",
                        path="SapienzaNLP/Minerva-350M-base-v1.0",
                        batch_size="2",
                    ),
                ],
                suites=[
                    EvalSuiteConfig(
                        name="itabench_base",
                        kind="itabench",
                        tasks=["itabench_adapt_cloze"],
                        limit=3,
                    )
                ],
                runtime=EvalRuntimeConfig(
                    output_dir=str(root / "evaluations"),
                    results_csv=str(root / "results" / "eval_runs.csv"),
                    benchmarks_dir=str(root / "benchmarks"),
                    dataset_dir=str(root / "datasets"),
                    device="cpu",
                    skip_existing=True,
                    generate_plots=False,
                ),
            )
            cfg_path = root / "eval.toml"
            cfg.save(cfg_path)

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                evaluate_cli.main(["--config", str(cfg_path), "--list-jobs"])
            self.assertEqual(
                stdout_buf.getvalue().strip().splitlines(),
                ["pavullmo-tiny\titabench_base", "minerva-350m\titabench_base"],
            )

            import lm_eval
            import lm_eval.tasks

            def fake_eval(**kwargs):
                score = 0.42 if kwargs["model"] != "hf" else 0.51
                return {
                    "results": {"itabench_adapt_cloze": {"acc,none": score}},
                    "groups": {},
                }

            with patch.object(lm_eval, "simple_evaluate", side_effect=fake_eval), \
                 patch.object(lm_eval.tasks, "TaskManager", return_value=object()):
                s1 = run_evaluation(
                    cfg,
                    only_models={"pavullmo-tiny"},
                    only_suites={"itabench_base"},
                    write_report=False,
                    write_csv=False,
                    save_config=False,
                )
                self.assertEqual(s1["report_markdown"], "")
                self.assertFalse(Path(cfg.runtime.results_csv).exists())

                # Coordinator before all shards finish must fail fast cleanly.
                with self.assertRaises(FileNotFoundError):
                    run_evaluation(cfg, report_only=True)

                s2 = run_evaluation(
                    cfg,
                    only_models={"minerva-350m"},
                    only_suites={"itabench_base"},
                    write_report=False,
                    write_csv=False,
                    save_config=False,
                )
                self.assertEqual(len(s2["records"]), 1)

            coord1 = run_evaluation(cfg, report_only=True)
            coord2 = run_evaluation(cfg, report_only=True)
            self.assertEqual(len(coord1["records"]), 2)
            self.assertEqual(len(coord2["records"]), 2)
            self.assertTrue((Path(coord1["run_dir"]) / "config.toml").is_file())
            self.assertTrue(Path(coord1["report_markdown"]).is_file())
            self.assertTrue(Path(coord1["report_csv"]).is_file())

            with Path(cfg.runtime.results_csv).open(newline="", encoding="utf-8") as handle:
                csv_rows = list(csv.DictReader(handle))
            self.assertEqual(len(csv_rows), 2)
            self.assertEqual(
                {r["model_id"] for r in csv_rows},
                {"pavullmo-tiny", "minerva-350m"},
            )


if __name__ == "__main__":
    unittest.main()
