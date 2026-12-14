"""Offline unit tests for curiosity_300m_sft_4k_config, sft_sweep_helper, and sft_sweep.sh."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from components import SFTTrainer
from config import ConfigSFT
from pavullmo import sft_sweep_helper
from pavullmo.pretrain import parse_overrides

_SFT_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DIR))
import tokenize_sft  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG_4K = ROOT / "src" / "pavullmo" / "configs" / "curiosity_300m_sft_4k_config.toml"
DDP_CONFIG = ROOT / "src" / "pavullmo" / "configs" / "ddp_config.toml"
SWEEP_SCRIPT = ROOT / "artifacts" / "scripts" / "sft_sweep.sh"


def _write_train_meta(
    dataset_dir: Path,
    *,
    example_count: int,
    token_count: int,
    assistant_target_count: int = 0,
    context_length: int = 4096,
) -> None:
    train_dir = dataset_dir / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_kind": "sft",
        "format_version": 1,
        "example_count": example_count,
        "token_count": token_count,
        "assistant_target_count": assistant_target_count or token_count // 2,
        "context_length": context_length,
    }
    (train_dir / "metadata.json").write_text(json.dumps(payload), encoding="utf-8")


class SFTSweepTests(unittest.TestCase):
    def test_4k_config_loads_and_validates_all_8_sweep_profiles(self) -> None:
        base_4k = ConfigSFT.load(CONFIG_4K, overrides={"name": "base_4k_check"})
        self.assertTrue(base_4k.sft.allow_context_change)
        self.assertEqual(base_4k.runtime.dataset_dir, "artifacts/datasets/sft_mix_4096")
        self.assertEqual(base_4k.training.batch_size, 8)
        self.assertEqual(base_4k.training.grad_accum_steps, 2)

        profiles = [
            ("0", "adamw_lr3e5_bs64", "adamw", "3e-5", "3e-6", "8", "2", "0.01", "0.0", "cosine"),
            ("1", "adamw_lr6e5_bs64", "adamw", "6e-5", "6e-6", "8", "2", "0.01", "0.0", "cosine"),
            ("2", "adamw_lr1e4_bs64", "adamw", "1e-4", "1e-5", "8", "2", "0.01", "0.0", "cosine"),
            ("3", "adamw_lr2e4_bs64", "adamw", "2e-4", "2e-5", "8", "2", "0.01", "0.0", "cosine"),
            ("4", "adamw_lr1e4_bs128", "adamw", "1e-4", "1e-5", "8", "4", "0.01", "0.0", "cosine"),
            ("5", "adamw_lr1e4_wd05_do05", "adamw", "1e-4", "1e-5", "8", "2", "0.05", "0.05", "cosine"),
            ("6", "muon_lr8e5_bs64", "muon_adamw", "8e-5", "8e-6", "8", "2", "0.01", "0.0", "cosine"),
            ("7", "muon_lr2e4_bs64", "muon_adamw", "2e-4", "2e-5", "8", "2", "0.01", "0.0", "cosine"),
        ]
        for idx, label, opt, lr, min_lr, bs, ga, wd, do, sched in profiles:
            overrides = parse_overrides(
                [
                    f"name=sweep_{idx}_{label};"
                    "sft.base_checkpoint=/tmp/fake.pt;"
                    "runtime.dataset_dir=/tmp/ds;"
                    "runtime.runs_csv=/tmp/runs.csv;"
                    f"optimizer.kind={opt};"
                    f"optimizer.lr={lr};"
                    f"optimizer.schedule.kind={sched};"
                    f"optimizer.schedule.min_lr={min_lr};"
                    "optimizer.schedule.warmup_steps=50;"
                    f"optimizer.adamw.weight_decay={wd};"
                    f"optimizer.muon.weight_decay={wd};"
                    f"model.dropout={do};"
                    f"training.batch_size={bs};"
                    f"training.grad_accum_steps={ga};"
                    "training.epochs=1;"
                    "training.max_steps=0;"
                    "evaluation.interval_steps=100;"
                    "checkpoint.interval_steps=500;"
                    "checkpoint.keep_last=3"
                ]
            )
            cfg = ConfigSFT.load(CONFIG_4K, overrides=overrides, extends=[DDP_CONFIG])
            self.assertEqual(cfg.model.seq_len, 4096)
            self.assertEqual(cfg.model.rope_scaling.kind, "yarn")
            self.assertEqual(cfg.model.rope_scaling.original_seq_len, 1024)
            self.assertTrue(cfg.sft.allow_context_change)
            self.assertEqual(cfg.checkpoint.keep_last, 3)
            self.assertEqual(cfg.optimizer.kind, opt)
            self.assertAlmostEqual(cfg.optimizer.lr, float(lr))

    def test_compute_sweep_plan_midpoint_and_target_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "ds"
            # Even steps: 6400 examples / 64 = 100 steps
            _write_train_meta(ds_dir, example_count=6400, token_count=8_000_000_000)
            plan_even = sft_sweep_helper.compute_sweep_plan(
                ds_dir, world_size=8, batch_size=8, grad_accum=1, epochs=1
            )
            plan_4gpu = sft_sweep_helper.compute_sweep_plan(
                ds_dir, world_size=4, batch_size=8, grad_accum=2, epochs=1
            )
            for field in (
                "global_batch",
                "steps_per_epoch",
                "total_steps",
                "midpoint_step",
                "warmup_steps",
                "eval_interval",
            ):
                self.assertEqual(getattr(plan_4gpu, field), getattr(plan_even, field))
            self.assertEqual(plan_even.total_steps, 100)
            self.assertEqual(plan_even.midpoint_step, 50)
            self.assertGreaterEqual(2 * plan_even.midpoint_step, plan_even.total_steps)
            self.assertLess(plan_even.warmup_steps, plan_even.total_steps)

            # Odd steps: 6464 examples / 64 = 101 steps -> midpoint=51 so 2*51 > 101 (only 1 periodic save)
            _write_train_meta(ds_dir, example_count=6464, token_count=8_000_000_000)
            plan_odd = sft_sweep_helper.compute_sweep_plan(
                ds_dir, world_size=8, batch_size=8, grad_accum=1, epochs=1
            )
            self.assertEqual(plan_odd.total_steps, 101)
            self.assertEqual(plan_odd.midpoint_step, 51)
            self.assertGreaterEqual(2 * plan_odd.midpoint_step, plan_odd.total_steps)

            # Explicit 4B token target on 8B run -> step 50 on 100-step run
            _write_train_meta(ds_dir, example_count=6400, token_count=8_000_000_000)
            plan_4b = sft_sweep_helper.compute_sweep_plan(
                ds_dir,
                world_size=8,
                batch_size=8,
                grad_accum=1,
                epochs=1,
                checkpoint_target_tokens=4_000_000_000,
            )
            self.assertEqual(plan_4b.midpoint_step, 50)
            self.assertEqual(plan_4b.midpoint_est_tokens, 4_000_000_000)

            # Target >= total run tokens falls back cleanly to 50% midpoint
            plan_over = sft_sweep_helper.compute_sweep_plan(
                ds_dir,
                world_size=8,
                batch_size=8,
                grad_accum=1,
                epochs=1,
                checkpoint_target_tokens=12_000_000_000,
            )
            self.assertEqual(plan_over.midpoint_step, 50)

            # Tiny 2-step dataset still satisfies warmup_steps < total_steps
            _write_train_meta(ds_dir, example_count=128, token_count=100_000)
            plan_tiny = sft_sweep_helper.compute_sweep_plan(
                ds_dir, world_size=8, batch_size=8, grad_accum=1, epochs=1
            )
            self.assertEqual(plan_tiny.total_steps, 2)
            self.assertEqual(plan_tiny.midpoint_step, 1)
            self.assertEqual(plan_tiny.warmup_steps, 1)
            self.assertLess(plan_tiny.warmup_steps, plan_tiny.total_steps)

    def test_summarize_runs_csv_ranks_and_finds_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt_a = root / "run_a" / "checkpoints"
            ckpt_b = root / "run_b" / "checkpoints"
            ckpt_a.mkdir(parents=True)
            ckpt_b.mkdir(parents=True)
            (ckpt_a / "step_00000050.pt").write_bytes(b"mid")
            (ckpt_a / "step_00000100.pt").write_bytes(b"final")
            (ckpt_b / "step_00000100.pt").write_bytes(b"final")

            cfg_a = ConfigSFT.load(
                CONFIG_4K,
                overrides={"name": "run_a", "optimizer.kind": "muon_adamw", "optimizer.lr": 8e-5},
                extends=[DDP_CONFIG],
            )
            cfg_b = ConfigSFT.load(
                CONFIG_4K,
                overrides={"name": "run_b", "optimizer.kind": "adamw", "optimizer.lr": 1e-4},
                extends=[DDP_CONFIG],
            )

            csv_0 = root / "runs_task0.csv"
            csv_1 = root / "runs_task1.csv"
            fields = [
                "experiment_name",
                "dataset_variant",
                "train_loss",
                "validation_loss",
                "test_loss",
                "train_script",
                "model_path",
                "config",
            ]
            with csv_0.open("w", encoding="utf-8", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=fields)
                w.writeheader()
                w.writerow(
                    {
                        "experiment_name": "run_b",
                        "dataset_variant": "train",
                        "train_loss": "2.1",
                        "validation_loss": "2.45",
                        "test_loss": "2.48",
                        "train_script": "components.sft_trainer.SFTTrainer",
                        "model_path": str(ckpt_b / "step_00000100.pt"),
                        "config": cfg_b.to_string(),
                    }
                )
            with csv_1.open("w", encoding="utf-8", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=fields)
                w.writeheader()
                w.writerow(
                    {
                        "experiment_name": "run_a",
                        "dataset_variant": "train",
                        "train_loss": "1.9",
                        "validation_loss": "2.15",
                        "test_loss": "2.19",
                        "train_script": "components.sft_trainer.SFTTrainer",
                        "model_path": str(ckpt_a / "step_00000100.pt"),
                        "config": cfg_a.to_string(),
                    }
                )

            ranked = sft_sweep_helper.summarize_runs_csv([csv_0, csv_1])
            self.assertEqual([r["experiment_name"] for r in ranked], ["run_a", "run_b"])
            self.assertEqual(
                ranked[0]["checkpoints"], ["step_00000050.pt", "step_00000100.pt"]
            )
            self.assertEqual(ranked[0]["hyperparameters"]["optimizer"], "muon_adamw")
            table = sft_sweep_helper.format_leaderboard(ranked)
            self.assertIn("run_a", table)
            self.assertIn("step_00000050.pt", table)

    def test_sft_sweep_sh_dry_run_and_array_mode(self) -> None:
        syntax = subprocess.run(
            ["bash", "-n", str(SWEEP_SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        script_text = SWEEP_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("#SBATCH --gres=gpu:b300:4", script_text)
        self.assertIn("#SBATCH --cpus-per-task=32", script_text)
        self.assertNotIn("--mem=858000", script_text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_dir = root / "tok_ds"
            _write_train_meta(ds_dir, example_count=51200, token_count=50_000_000)
            ckpt = root / "base.pt"
            ckpt.write_bytes(b"stub")
            runs_csv = root / "results" / "sweep.csv"

            base_env = {
                **os.environ,
                "DRY_RUN": "1",
                "PYTHON_BIN": sys.executable,
                "BASE_CHECKPOINT": str(ckpt),
                "DATASET_DIR": str(ds_dir),
                "RUNS_CSV": str(runs_csv),
                "SWEEP_PREFIX": "test_sweep",
            }
            full_proc = subprocess.run(
                ["bash", str(SWEEP_SCRIPT)],
                cwd=ROOT,
                env=base_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(full_proc.returncode, 0, full_proc.stderr)
            self.assertEqual(full_proc.stdout.count("DRY_RUN cmd:"), 8)
            self.assertIn("--nproc_per_node=4", full_proc.stdout)
            self.assertIn("training.grad_accum_steps=2", full_proc.stdout)
            self.assertIn("training.grad_accum_steps=4", full_proc.stdout)
            self.assertIn("test_sweep_0_adamw_lr3e5_bs64", full_proc.stdout)
            self.assertIn("test_sweep_7_muon_lr2e4_bs64", full_proc.stdout)
            self.assertIn("sft.allow_context_change=true", full_proc.stdout)
            self.assertIn("checkpoint.interval_steps=400", full_proc.stdout)
            self.assertIn("checkpoint.interval_steps=200", full_proc.stdout)

            proc_8gpu = subprocess.run(
                ["bash", str(SWEEP_SCRIPT)],
                cwd=ROOT,
                env={**base_env, "NPROC_PER_NODE": "8"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_8gpu.returncode, 0, proc_8gpu.stderr)
            self.assertIn("--nproc_per_node=8", proc_8gpu.stdout)
            self.assertIn("training.grad_accum_steps=1", proc_8gpu.stdout)
            self.assertIn("training.grad_accum_steps=2", proc_8gpu.stdout)
            self.assertIn("checkpoint.interval_steps=400", proc_8gpu.stdout)
            self.assertIn("checkpoint.interval_steps=200", proc_8gpu.stdout)

            proc_bad_gpus = subprocess.run(
                ["bash", str(SWEEP_SCRIPT)],
                cwd=ROOT,
                env={**base_env, "NPROC_PER_NODE": "3"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_bad_gpus.returncode, 0)
            self.assertIn("not divisible", proc_bad_gpus.stderr)

            array_proc = subprocess.run(
                ["bash", str(SWEEP_SCRIPT)],
                cwd=ROOT,
                env={**base_env, "SLURM_ARRAY_TASK_ID": "2"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(array_proc.returncode, 0, array_proc.stderr)
            self.assertEqual(array_proc.stdout.count("DRY_RUN cmd:"), 1)
            self.assertIn("test_sweep_2_adamw_lr1e4_bs64", array_proc.stdout)
            self.assertIn("sweep_task2.csv", array_proc.stdout)

    def test_sft_trainer_allow_context_change_extends_1k_to_yarn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds_root = root / "datasets"
            for split_name in ("train", "validation", "test"):
                split_dir = ds_root / split_name
                split_dir.mkdir(parents=True, exist_ok=True)
                writer = tokenize_sft._ShardedSFTWriter(split_dir, shard_tokens=64)
                offsets = [0]
                asst_targets = 0
                examples = [
                    ([1, 5, 10, 11, 6, 12, 13, 2], [0, 0, 0, 0, 1, 1, 1, 1])
                    for _ in range(4)
                ]
                for toks, mask in examples:
                    writer.write(toks, mask)
                    offsets.append(offsets[-1] + len(toks))
                    asst_targets += sum(mask[1:])
                tok_shards, mask_shards, total_tokens = writer.finish()
                offsets_bytes = struct.pack(f"<{len(offsets)}Q", *offsets)
                (split_dir / "offsets.bin").write_bytes(offsets_bytes)
                meta = {
                    "format_version": 1,
                    "dataset_kind": "sft",
                    "split": split_name,
                    "storage": {
                        "dtype": "uint16",
                        "mask_dtype": "uint8",
                        "offsets_dtype": "uint64",
                        "endianness": "little",
                        "layout": "indexed_sft_stream",
                        "shard_token_limit": 64,
                    },
                    "token_count": total_tokens,
                    "example_count": len(examples),
                    "assistant_target_count": asst_targets,
                    "min_tokens": 8,
                    "max_tokens": 8,
                    "context_length": 32,
                    "tokenizer": {
                        "file": "synthetic.model",
                        "sha256": "tok-sha",
                        "vocab_size": 32,
                        "special_token_ids": {
                            "unk": 0, "bos": 1, "eos": 2, "pad": 3,
                            "system": 4, "user": 5, "assistant": 6,
                        },
                    },
                    "shards": tok_shards,
                    "mask_shards": mask_shards,
                    "offsets": {
                        "file": "offsets.bin",
                        "count": len(offsets),
                        "bytes": len(offsets_bytes),
                        "sha256": hashlib.sha256(offsets_bytes).hexdigest(),
                    },
                }
                (split_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

            # Build a 16-context unscaled base checkpoint (simulating 1024 pretrained weights)
            base_cfg = ConfigSFT.from_dict(
                {
                    "name": "base_16",
                    "train_dataset": {"path": "train"},
                    "validation_dataset": {"path": "validation"},
                    "test_dataset": {"path": "test"},
                    "model": {
                        "vocab_size": 32,
                        "n_blocks": 1,
                        "embed_dim": 16,
                        "attn_heads": 4,
                        "ffn_dim": 32,
                        "seq_len": 16,
                    },
                    "optimizer": {
                        "kind": "adamw",
                        "lr": 1e-3,
                        "adamw": {"fused": False},
                        "schedule": {"kind": "cosine", "warmup_steps": 1, "min_lr": 0.0},
                    },
                    "training": {"batch_size": 2, "epochs": 1, "max_steps": 2, "seed": 42},
                    "evaluation": {"interval_steps": 2, "steps": 0},
                    "runtime": {
                        "dataset_dir": str(ds_root),
                        "output_dir": str(root / "runs"),
                        "runs_csv": str(root / "runs.csv"),
                        "num_workers": 0,
                        "pin_memory": False,
                        "compile_model": False,
                    },
                    "logging": {"console": False},
                }
            )
            with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
                with SFTTrainer(base_cfg) as base_trainer:
                    with torch.no_grad():
                        base_trainer.model.embeddings.weight.fill_(0.125)
                    expected_emb = base_trainer.model.embeddings.weight.detach().clone()
                    base_ckpt = base_trainer.save_checkpoint()

                # Extending to seq_len=32 with YaRN fails if allow_context_change=False
                yarn_cfg_disallowed = base_cfg.with_overrides(
                    {
                        "name": "sft_32_blocked",
                        "model.seq_len": 32,
                        "model.rope_scaling.kind": "yarn",
                        "model.rope_scaling.original_seq_len": 16,
                        "sft.base_checkpoint": str(base_ckpt),
                        "sft.allow_context_change": False,
                    }
                )
                with self.assertRaisesRegex(ValueError, "seq_len|rope_scaling"):
                    SFTTrainer(yarn_cfg_disallowed)

                # With allow_context_change=True, SFTTrainer loads the 16-ctx weights into 32-ctx YaRN and trains
                yarn_cfg_allowed = yarn_cfg_disallowed.with_overrides(
                    {
                        "name": "sft_32_yarn",
                        "sft.allow_context_change": True,
                    }
                )
                with SFTTrainer(yarn_cfg_allowed) as trainer:
                    torch.testing.assert_close(
                        trainer.model.embeddings.weight.cpu(),
                        expected_emb,
                    )
                    self.assertEqual(trainer.model.layers[0].attn.rope.seq_len, 32)
                    trainer.train()
                    self.assertEqual(trainer.global_step, 2)


if __name__ == "__main__":
    unittest.main()
