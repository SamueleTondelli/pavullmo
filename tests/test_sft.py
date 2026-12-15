"""SFT config, tokenization, masking, checkpoint resume, DDP parity, and launcher tests."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import socket
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sentencepiece as spm
import torch
import torch.multiprocessing as mp
from pydantic import ValidationError

from components import PretrainingTrainer, SFTCollator, SFTDataset, SFTTrainer
from config import ConfigSFT, PretrainingConfig, SFTConfig, SFTEvaluationConfig
from model import DecoderTransformer
from pavullmo import generate, sft_trainer

_SFT_DATASET_DIR = Path(__file__).resolve().parents[1] / "src" / "dataset" / "sft-dataset"
if str(_SFT_DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(_SFT_DATASET_DIR))
import tokenize_sft


ROOT = Path(__file__).resolve().parents[1]
TOKENIZED_DIR = ROOT / "src" / "post-training" / "dataset" / "tokenized"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_synthetic_sft_split(
    root: Path,
    split_name: str,
    examples: list[tuple[list[int], list[int]]],
    *,
    vocab_size: int = 32,
    pad_id: int = 3,
    context_length: int = 16,
    shard_tokens: int = 13,
    tokenizer_hash: str = "sft-tok-sha256",
) -> Path:
    split_dir = root / "datasets" / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    writer = tokenize_sft._ShardedSFTWriter(split_dir, shard_tokens)
    offsets = [0]
    assistant_targets = 0
    min_tokens = None
    max_tokens = 0
    for token_ids, loss_mask in examples:
        writer.write(token_ids, loss_mask)
        offsets.append(offsets[-1] + len(token_ids))
        assistant_targets += sum(loss_mask[1:])
        min_tokens = len(token_ids) if min_tokens is None else min(min_tokens, len(token_ids))
        max_tokens = max(max_tokens, len(token_ids))
    token_shards, mask_shards, total_tokens = writer.finish()
    offsets_bytes = struct.pack(f"<{len(offsets)}Q", *offsets)
    (split_dir / "offsets.bin").write_bytes(offsets_bytes)
    metadata = {
        "format_version": 1,
        "dataset_kind": "sft",
        "split": split_name,
        "storage": {
            "dtype": "uint16",
            "mask_dtype": "uint8",
            "offsets_dtype": "uint64",
            "endianness": "little",
            "layout": "indexed_sft_stream",
            "shard_token_limit": shard_tokens,
        },
        "token_count": total_tokens,
        "example_count": len(examples),
        "assistant_target_count": assistant_targets,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "context_length": context_length,
        "tokenizer": {
            "file": "synthetic.model",
            "sha256": tokenizer_hash,
            "vocab_size": vocab_size,
            "special_token_ids": {
                "unk": 0, "bos": 1, "eos": 2, "pad": pad_id,
                "system": 4, "user": 5, "assistant": 6,
            },
        },
        "shards": token_shards,
        "mask_shards": mask_shards,
        "offsets": {
            "file": "offsets.bin",
            "count": len(offsets),
            "bytes": len(offsets_bytes),
            "sha256": hashlib.sha256(offsets_bytes).hexdigest(),
        },
    }
    (split_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return split_dir


def _sft_config_dict(
    root: Path,
    *,
    name: str,
    batch_size: int = 2,
    grad_accum_steps: int = 1,
    epochs: int = 2,
    max_steps: int = 4,
    strategy: str = "none",
    optimizer: str = "adamw",
    dropout: float = 0.0,
    z_loss_coefficient: float = 0.0,
    mask_prompt_tokens: bool = True,
    pad_to_max_length: bool = True,
    base_checkpoint: str = "",
) -> dict:
    return {
        "name": name,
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
            "dropout": dropout,
        },
        "optimizer": {
            "kind": optimizer,
            "lr": 1e-3,
            "adamw": {"fused": False},
            "schedule": {"kind": "cosine", "warmup_steps": 1, "min_lr": 0.0},
        },
        "training": {
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "epochs": epochs,
            "max_steps": max_steps,
            "z_loss_coefficient": z_loss_coefficient,
            "max_grad_norm": 1.0,
            "seed": 42,
        },
        "evaluation": {"interval_steps": 2, "steps": 0},
        "sft": {
            "base_checkpoint": base_checkpoint,
            "mask_prompt_tokens": mask_prompt_tokens,
            "pad_to_max_length": pad_to_max_length,
            "evaluate_test": True,
        },
        "runtime": {
            "dataset_dir": str(root / "datasets"),
            "output_dir": str(root / "runs"),
            "runs_csv": str(root / "sft_runs.csv"),
            "num_workers": 0,
            "pin_memory": False,
            "compile_model": False,
        },
        "logging": {"console": False, "diagnostics_interval": 2},
        "checkpoint": {"interval_steps": 0, "keep_last": 2, "save_training_state": True},
        "distributed": {"strategy": strategy, "backend": "gloo", "timeout_seconds": 60},
    }


def _ddp_sft_worker(
    rank: int, world_size: int, port: int, config_dict: dict, out_path: str
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
        config = ConfigSFT.from_dict(config_dict)
        with SFTTrainer(config) as trainer:
            trainer.train()
            if rank == 0:
                torch.save({
                    "model": {k: v.cpu() for k, v in trainer.model.state_dict().items()},
                    "train_loss": trainer.train_loss,
                    "validation_loss": trainer.validation_loss,
                    "test_loss": trainer.test_loss,
                    "global_step": trainer.global_step,
                    "epoch": trainer.epoch,
                    "next_batch": trainer.next_batch,
                    "tokens_seen": trainer.tokens_seen,
                    "examples_seen": trainer.examples_seen,
                    "checkpoint": str(trainer.checkpoints.latest_checkpoint),
                }, out_path)


def _ddp_sft_resume_worker(
    rank: int,
    world_size: int,
    port: int,
    config_dict: dict | None,
    resume_path: str | None,
    overrides: dict | None,
    out_path: str,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
        if resume_path is None:
            assert config_dict is not None
            trainer = SFTTrainer(ConfigSFT.from_dict(config_dict))
        else:
            trainer = SFTTrainer.from_checkpoint(resume_path, overrides=overrides)
        with trainer:
            trainer.train()
            if rank == 0:
                torch.save({
                    "model": {k: v.cpu() for k, v in trainer.model.state_dict().items()},
                    "train_loss": trainer.train_loss,
                    "validation_loss": trainer.validation_loss,
                    "test_loss": trainer.test_loss,
                    "global_step": trainer.global_step,
                    "tokens_seen": trainer.tokens_seen,
                    "examples_seen": trainer.examples_seen,
                }, out_path)


class SFTConfigTests(unittest.TestCase):
    def test_defaults_round_trip_and_validation(self):
        cfg = ConfigSFT(name="sft-trial")
        self.assertIsInstance(cfg.sft, SFTConfig)
        self.assertIsInstance(cfg.evaluation, SFTEvaluationConfig)
        self.assertEqual(cfg.train_dataset.path, "train")
        self.assertEqual(cfg.validation_dataset.path, "validation")
        self.assertEqual(cfg.test_dataset.path, "test")
        self.assertEqual(cfg.runtime.runs_csv, "artifacts/results/sft_runs.csv")
        self.assertTrue(cfg.sft.mask_prompt_tokens)
        self.assertTrue(cfg.sft.pad_to_max_length)
        self.assertTrue(cfg.sft.evaluate_test)
        self.assertEqual(cfg.evaluation.steps, 0)

        round_trip = ConfigSFT.from_string(cfg.to_string())
        self.assertEqual(round_trip, cfg)
        toml_trip = ConfigSFT.from_toml(cfg.to_toml())
        self.assertEqual(toml_trip, cfg)

        updated = cfg.with_overrides({"sft.mask_prompt_tokens": False, "training.max_steps": 20})
        self.assertFalse(updated.sft.mask_prompt_tokens)
        self.assertEqual(updated.training.max_steps, 20)

        with self.assertRaises(ValidationError):
            ConfigSFT.from_dict({
                "name": "bad",
                "training": {"max_steps": 5},
                "optimizer": {"schedule": {"warmup_steps": 5}},
            })

    def test_curiosity_sft_smoke_preset_composes(self):
        cfg = sft_trainer.prepare_config(
            "curiosity_300m_sft_smoke_config",
            None,
            {"name": "sft-smoke"},
        )
        assert cfg is not None
        self.assertEqual((cfg.model.n_blocks, cfg.model.embed_dim, cfg.model.num_kv_heads), (18, 768, 3))
        self.assertEqual(cfg.optimizer.kind, "adamw")
        self.assertEqual(cfg.optimizer.lr, 2e-5)
        self.assertEqual(cfg.distributed.strategy, "ddp")
        self.assertTrue(cfg.sft.mask_prompt_tokens)
        self.assertTrue(cfg.sft.pad_to_max_length)
        self.assertEqual(cfg.training.max_steps, 30)
        self.assertEqual(cfg.evaluation.steps, 0)
        self.assertEqual(cfg.runtime.dataset_dir, "artifacts/datasets/tokenized")

    def test_curiosity_sft_full_preset_composes(self):
        cfg = sft_trainer.prepare_config(
            "curiosity_300m_sft_config",
            None,
            {"name": "sft-full"},
        )
        assert cfg is not None
        self.assertEqual((cfg.model.n_blocks, cfg.model.embed_dim, cfg.model.num_kv_heads), (18, 768, 3))
        self.assertEqual(cfg.optimizer.kind, "adamw")
        self.assertEqual(cfg.optimizer.lr, 2e-5)
        self.assertEqual(cfg.optimizer.schedule.warmup_steps, 50)
        self.assertEqual(cfg.training.epochs, 3)
        self.assertEqual(cfg.training.max_steps, 0)
        self.assertEqual(cfg.evaluation.steps, 0)
        self.assertEqual(cfg.distributed.strategy, "ddp")
        self.assertEqual(cfg.runtime.dataset_dir, "artifacts/datasets/tokenized")
        self.assertEqual(cfg.runtime.runs_csv, "artifacts/results/sft_runs.csv")


class SFTTokenizerAndDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.addCleanup(self.directory.cleanup)

    def test_validate_messages_and_bin_round_trip(self):
        tokenize_sft.validate_messages("ok", [
            {"role": "system", "content": "Sei utile."},
            {"role": "user", "content": "Ciao"},
            {"role": "assistant", "content": "Ciao!"},
            {"role": "user", "content": "Come va?"},
            {"role": "assistant", "content": "Bene."},
        ])
        for bad in (
            [],
            [{"role": "user", "content": "hi"}],
            [{"role": "assistant", "content": "hi"}],
            [{"role": "user", "content": "hi"}, {"role": "system", "content": "sys"}, {"role": "assistant", "content": "a"}],
            [{"role": "user", "content": "  "}, {"role": "assistant", "content": "a"}],
            [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tokenize_sft.validate_messages("bad", bad)

        examples = [
            ([1, 4, 10, 5, 11, 6, 12, 13, 2], [0, 0, 0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 14, 15, 6, 16, 2], [0, 0, 0, 0, 1, 1, 1]),
            ([1, 5, 17, 6, 18, 19, 20, 2], [0, 0, 0, 1, 1, 1, 1, 1]),
        ]
        # shard_tokens=7 forces cross-shard reads in SFTDataset.
        split_dir = _write_synthetic_sft_split(
            self.root, "train", examples, shard_tokens=7, context_length=16,
        )
        self.assertTrue((split_dir / "tokens-00001.bin").is_file())
        self.assertTrue((split_dir / "loss_mask-00001.bin").is_file())

        masked = SFTDataset(split_dir, 16, mask_prompt_tokens=True)
        unmasked = SFTDataset(split_dir, 16, mask_prompt_tokens=False)
        self.assertEqual(len(masked), 3)

        x0, y0 = masked[0]
        self.assertEqual(x0.tolist(), [1, 4, 10, 5, 11, 6, 12, 13])
        self.assertEqual(y0.tolist(), [-100, -100, -100, -100, 6, 12, 13, 2])

        x1, y1 = masked[1]
        self.assertEqual(x1.tolist(), [1, 5, 14, 15, 6, 16])
        self.assertEqual(y1.tolist(), [-100, -100, -100, 6, 16, 2])

        _, y0_unmasked = unmasked[0]
        self.assertEqual(y0_unmasked.tolist(), [4, 10, 5, 11, 6, 12, 13, 2])

        collator_static = SFTCollator(pad_id=3, sequence_length=12, pad_to_max_length=True)
        bx, by = collator_static([masked[0], masked[1]])
        self.assertEqual(bx.shape, (2, 12))
        self.assertEqual(bx[1, 6:].tolist(), [3] * 6)
        self.assertEqual(by[1, 6:].tolist(), [-100] * 6)

        collator_dyn = SFTCollator(pad_id=3, sequence_length=12, pad_to_max_length=False)
        dx, dy = collator_dyn([masked[0], masked[1]])
        self.assertEqual(dx.shape, (2, 8))
        self.assertEqual(dy[1, 6:].tolist(), [-100, -100])

    def test_symlink_rejected(self):
        split_dir = _write_synthetic_sft_split(
            self.root, "train", [([1, 5, 10, 6, 11, 2], [0, 0, 0, 1, 1, 1])],
        )
        link = self.root / "symlink_train"
        link.symlink_to(split_dir)
        with self.assertRaisesRegex(ValueError, "symlink"):
            SFTDataset(link, 16)

    def test_cli_defaults_and_split_resolution(self):
        self.assertEqual(
            tokenize_sft.DEFAULT_OUTPUT_DIR,
            ROOT / "artifacts" / "datasets" / "tokenized",
        )
        args_a = tokenize_sft.parse_args([
            "--tokenizer", "tok.model", "--dataset-dir", "raw_splits",
        ])
        args_b = tokenize_sft.parse_args([
            "--tokenizer", "tok.model", "--splits-dir", "raw_splits",
        ])
        self.assertEqual(args_a.dataset_dir, Path("raw_splits"))
        self.assertEqual(args_b.dataset_dir, Path("raw_splits"))
        self.assertEqual(args_a.output_dir, tokenize_sft.DEFAULT_OUTPUT_DIR)
        self.assertFalse(args_a.skip_overlong)

        splits_dir = self.root / "custom_splits"
        splits_dir.mkdir()
        (splits_dir / "train.jsonl").write_text("", encoding="utf-8")
        (splits_dir / "val.jsonl").write_text("", encoding="utf-8")
        self.assertEqual(
            tokenize_sft._resolve_split_file(splits_dir, "validation"),
            splits_dir / "val.jsonl",
        )
        (splits_dir / "validation.jsonl").write_text("", encoding="utf-8")
        self.assertEqual(
            tokenize_sft._resolve_split_file(splits_dir, "validation"),
            splits_dir / "validation.jsonl",
        )
        with self.assertRaises(FileNotFoundError):
            tokenize_sft._resolve_split_file(splits_dir, "test")

    def test_skip_overlong_stale_shard_cleanup_and_main_round_trip(self):
        tok_path = ROOT / "artifacts" / "tokenizers" / "16k" / "tokenizer.model"
        if not tok_path.is_file():
            self.skipTest("16k tokenizer.model not present locally")

        splits_dir = self.root / "jsonl_splits"
        splits_dir.mkdir()
        short_ex = {
            "id": "ex_short",
            "messages": [
                {"role": "user", "content": "Ciao"},
                {"role": "assistant", "content": "Ciao!"},
            ],
        }
        long_ex = {
            "id": "ex_long",
            "messages": [
                {"role": "user", "content": "Ripeti " + ("parola " * 80)},
                {"role": "assistant", "content": "Ok"},
            ],
        }
        (splits_dir / "train.jsonl").write_text(
            json.dumps(short_ex) + "\n" + json.dumps(long_ex) + "\n",
            encoding="utf-8",
        )
        (splits_dir / "val.jsonl").write_text(json.dumps(short_ex) + "\n", encoding="utf-8")
        (splits_dir / "test.jsonl").write_text(json.dumps(short_ex) + "\n", encoding="utf-8")

        out_dir = self.root / "tokenized_out"
        stale_dir = out_dir / "train"
        stale_dir.mkdir(parents=True)
        (stale_dir / "tokens-00099.bin").write_bytes(b"stale")
        (stale_dir / "loss_mask-00099.bin").write_bytes(b"stale")

        with self.assertRaises(ValueError):
            tokenize_sft.main([
                "--tokenizer", str(tok_path),
                "--dataset-dir", str(splits_dir),
                "--output-dir", str(out_dir),
                "--context-length", "32",
            ])

        tokenize_sft.main([
            "--tokenizer", str(tok_path),
            "--dataset-dir", str(splits_dir),
            "--output-dir", str(out_dir),
            "--context-length", "32",
            "--skip-overlong",
        ])
        self.assertFalse((stale_dir / "tokens-00099.bin").exists())
        self.assertFalse((stale_dir / "loss_mask-00099.bin").exists())
        train_meta = json.loads((stale_dir / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(train_meta["example_count"], 1)
        self.assertEqual(train_meta["skipped_overlong"], 1)

        for split_name in ("train", "validation", "test"):
            ds = SFTDataset(out_dir / split_name, 32)
            self.assertEqual(len(ds), 1)


class SFTTrainerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.device_patch = patch(
            "components.generic_trainer._select_device", return_value=torch.device("cpu")
        )
        self.device_patch.start()
        self.trainers: list[SFTTrainer] = []

        train_examples = [
            ([1, 5, 10, 11, 6, 12, 13, 2], [0, 0, 0, 0, 1, 1, 1, 1]),
            ([1, 4, 9, 5, 14, 6, 15, 2], [0, 0, 0, 0, 0, 1, 1, 1]),
            ([1, 5, 16, 17, 18, 6, 19, 20, 2], [0, 0, 0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 21, 6, 22, 23, 24, 25, 2], [0, 0, 0, 1, 1, 1, 1, 1, 1]),
            ([1, 4, 8, 5, 26, 27, 6, 28, 2], [0, 0, 0, 0, 0, 0, 1, 1, 1]),
            ([1, 5, 29, 6, 30, 31, 2], [0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 10, 12, 6, 14, 15, 2], [0, 0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 11, 13, 6, 16, 17, 18, 2], [0, 0, 0, 0, 1, 1, 1, 1, 1]),
        ]
        val_examples = [
            ([1, 5, 10, 6, 12, 13, 2], [0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 14, 15, 6, 16, 2], [0, 0, 0, 0, 1, 1, 1]),
            ([1, 4, 9, 5, 17, 6, 18, 19, 2], [0, 0, 0, 0, 0, 1, 1, 1, 1]),
        ]
        test_examples = [
            ([1, 5, 20, 6, 21, 22, 2], [0, 0, 0, 1, 1, 1, 1]),
            ([1, 5, 23, 24, 6, 25, 26, 2], [0, 0, 0, 0, 1, 1, 1, 1]),
        ]
        _write_synthetic_sft_split(self.root, "train", train_examples)
        _write_synthetic_sft_split(self.root, "validation", val_examples)
        _write_synthetic_sft_split(self.root, "test", test_examples)

    def tearDown(self):
        for trainer in self.trainers:
            trainer.close()
        self.device_patch.stop()
        self.directory.cleanup()

    def make_trainer(self, **overrides) -> SFTTrainer:
        cfg = ConfigSFT.from_dict(_sft_config_dict(self.root, **overrides))
        trainer = SFTTrainer(cfg)
        self.trainers.append(trainer)
        return trainer

    def test_masking_ignores_prompt_and_pad_tokens_in_loss_and_grads(self):
        trainer = self.make_trainer(name="mask-check", z_loss_coefficient=0.05)
        inputs = torch.tensor([[1, 5, 10, 6, 12, 2, 3, 3]], dtype=torch.long)
        labels = torch.tensor([[-100, -100, -100, 12, 2, -100, -100, -100]], dtype=torch.long)
        metrics: dict[str, torch.Tensor] = {}
        loss_fn = trainer.compute_loss

        # Changing logits at masked (-100) positions must not change loss or gradients.
        logits_a = torch.randn(1, 8, 32, requires_grad=True)
        logits_b = logits_a.detach().clone()
        logits_b[0, [0, 1, 2, 5, 6, 7], :] += 5.0
        logits_b.requires_grad_(True)

        loss_a = loss_fn(logits_a, labels=labels, loss_scale=0.5, metrics=metrics)
        loss_b = loss_fn(logits_b, labels=labels, loss_scale=0.5, metrics={})
        torch.testing.assert_close(loss_a, loss_b)
        loss_a.backward()
        loss_b.backward()
        assert logits_a.grad is not None and logits_b.grad is not None
        self.assertEqual(logits_a.grad[0, [0, 1, 2, 5, 6, 7]].abs().sum().item(), 0.0)
        torch.testing.assert_close(logits_a.grad, logits_b.grad)

        # Unmasked mode supervises non-pad prompt tokens too.
        unmasked_trainer = self.make_trainer(name="unmasked-check", mask_prompt_tokens=False)
        batch_x, batch_y = next(iter(unmasked_trainer.train_loader))
        # Non-pad positions are supervised; pad positions remain -100.
        self.assertTrue(bool((batch_y[batch_x == 3] == -100).all()))
        self.assertTrue(bool((batch_y[:, 0] != -100).all()))

    def test_base_checkpoint_loading_and_mismatch_validation(self):
        # Current format checkpoint (allowing dropout to differ for SFT).
        pre_cfg = ConfigSFT.from_dict(_sft_config_dict(self.root, name="base", dropout=0.0))
        base_model = DecoderTransformer(pre_cfg.model)
        with torch.no_grad():
            base_model.embeddings.weight.fill_(0.125)
        base_ckpt = self.root / "base_current.pt"
        torch.save({
            "format_version": 1,
            "config_toml": pre_cfg.to_toml(),
            "full_state": False,
            "trainer_state": {"model": base_model.state_dict()},
        }, base_ckpt)

        sft = self.make_trainer(
            name="from-current",
            dropout=0.1,
            base_checkpoint=str(base_ckpt),
        )
        torch.testing.assert_close(sft.model.embeddings.weight, base_model.embeddings.weight)
        self.assertEqual(sft.source_checkpoint, str(base_ckpt.resolve()))

        # Legacy format checkpoint.
        legacy_ckpt = self.root / "base_legacy.pt"
        torch.save({
            "hyperparameters": {
                "VOCAB_SIZE": 32, "N_BLOCKS": 1, "EMBED_DIM": 16,
                "ATTN_HEADS": 4, "FFN_DIM": 32, "SEQ_LEN": 16,
                "ROPE_BASE": 10000.0, "DROPOUT": 0.0,
            },
            "model_state_dict": base_model.state_dict(),
        }, legacy_ckpt)
        sft_legacy = self.make_trainer(name="from-legacy", base_checkpoint=str(legacy_ckpt))
        torch.testing.assert_close(sft_legacy.model.embeddings.weight, base_model.embeddings.weight)

        # Structural mismatch fails loudly.
        bad_cfg = ConfigSFT.from_dict(_sft_config_dict(self.root, name="bad-base")).with_overrides(
            {"model.embed_dim": 32}
        )
        with self.assertRaisesRegex(ValueError, "embed_dim"):
            SFTTrainer(bad_cfg.with_overrides({"sft.base_checkpoint": str(base_ckpt)}))

    def test_sft_preserves_base_rope_scaling_and_accepts_older_resumes(self):
        base = self.make_trainer(name="unscaled")
        path = base.save_checkpoint()
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload["trainer_state"]["training_signature"]["model"].pop("rope_scaling")
        torch.save(payload, path)
        with SFTTrainer.from_checkpoint(path) as restored:
            self.assertEqual(restored.config.model.rope_scaling.kind, "none")

        scaled = base.config.with_overrides({
            "name": "scaled", "model.rope_scaling.kind": "yarn",
            "model.rope_scaling.original_seq_len": 8,
        })
        with SFTTrainer(scaled) as trainer:
            scaled_path = trainer.save_checkpoint()
        overrides = {"name": "from-scaled", "sft.base_checkpoint": str(scaled_path)}
        with self.assertRaisesRegex(ValueError, "rope_scaling"):
            SFTTrainer(base.config.with_overrides(overrides))
        with SFTTrainer(scaled.with_overrides(overrides)) as initialized:
            self.assertEqual(initialized.source_checkpoint, str(scaled_path))

    def test_train_validate_test_csv_and_exact_resume(self):
        full = self.make_trainer(name="full-sft", batch_size=2, grad_accum_steps=1, max_steps=4)
        full.train()
        self.assertEqual(full.global_step, 4)
        self.assertIsNotNone(full.train_loss)
        self.assertIsNotNone(full.validation_loss)
        self.assertIsNotNone(full.test_loss)

        with (self.root / "sft_runs.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["experiment_name"], "full-sft")
        self.assertEqual(rows[0]["train_script"], "components.sft_trainer.SFTTrainer")
        self.assertAlmostEqual(float(rows[0]["test_loss"]), full.test_loss, places=6)

        # Stop at step 2 and resume to step 4; trajectory must match identically.
        part_cfg = ConfigSFT.from_dict(
            _sft_config_dict(self.root, name="part-sft", batch_size=2, grad_accum_steps=1, max_steps=4)
        ).with_overrides({"checkpoint.interval_steps": 2})
        part = SFTTrainer(part_cfg)
        self.trainers.append(part)

        orig_save = part.save_checkpoint

        def stop_after_two():
            path = orig_save()
            if part.global_step == 2:
                part.request_stop()
            return path

        with patch.object(part, "save_checkpoint", side_effect=stop_after_two):
            part.train()
        self.assertEqual(part.global_step, 2)
        ckpt_step2 = part.checkpoints.latest_checkpoint

        resumed = SFTTrainer.from_checkpoint(ckpt_step2, overrides={"name": "resumed-sft"})
        self.trainers.append(resumed)
        resumed.train()
        self.assertEqual(resumed.global_step, 4)
        self.assertAlmostEqual(resumed.train_loss, full.train_loss, places=6)
        self.assertAlmostEqual(resumed.validation_loss, full.validation_loss, places=6)
        self.assertAlmostEqual(resumed.test_loss, full.test_loss, places=6)
        for name, param in full.model.named_parameters():
            torch.testing.assert_close(resumed.model.state_dict()[name], param)

    def test_ddp_parity_and_resume_across_two_ranks(self):
        # Single-process reference: batch_size=2, grad_accum_steps=2 -> 4 examples/step.
        ref_accum = self.make_trainer(
            name="ref-accum", batch_size=2, grad_accum_steps=2,
            epochs=2, max_steps=2, optimizer="muon_adamw", z_loss_coefficient=0.01,
        )
        ref_accum.train()

        # 2-rank DDP: batch_size=2, grad_accum_steps=1, world_size=2 -> 4 examples/step.
        ddp_out = self.root / "ddp_out.pt"
        ddp_dict = _sft_config_dict(
            self.root, name="ddp-sft", batch_size=2, grad_accum_steps=1,
            epochs=2, max_steps=2, strategy="ddp", optimizer="muon_adamw",
            z_loss_coefficient=0.01,
        )
        ddp_dict["checkpoint"]["interval_steps"] = 1
        mp.spawn(
            _ddp_sft_worker,
            args=(2, _free_port(), ddp_dict, str(ddp_out)),
            nprocs=2,
            join=True,
        )
        res = torch.load(ddp_out, map_location="cpu", weights_only=True)
        self.assertEqual(res["global_step"], ref_accum.global_step)
        self.assertEqual(res["tokens_seen"], ref_accum.tokens_seen)
        self.assertEqual(res["examples_seen"], ref_accum.examples_seen)
        self.assertAlmostEqual(res["train_loss"], ref_accum.train_loss, delta=1e-5)
        self.assertAlmostEqual(res["validation_loss"], ref_accum.validation_loss, delta=1e-5)
        self.assertAlmostEqual(res["test_loss"], ref_accum.test_loss, delta=1e-5)
        for name, param in ref_accum.model.named_parameters():
            torch.testing.assert_close(res["model"][name], param.cpu(), atol=1e-5, rtol=1e-4)

        # Resume 2-rank DDP from step 1 -> step 2 and verify parity with uninterrupted DDP.
        step1_ckpt = Path(res["checkpoint"]).parent / "step_00000001.pt"
        self.assertTrue(step1_ckpt.is_file())
        ddp_resumed_out = self.root / "ddp_resumed_out.pt"
        mp.spawn(
            _ddp_sft_resume_worker,
            args=(2, _free_port(), None, str(step1_ckpt), {"name": "ddp-sft-resumed"}, str(ddp_resumed_out)),
            nprocs=2,
            join=True,
        )
        resumed = torch.load(ddp_resumed_out, map_location="cpu", weights_only=True)
        self.assertEqual(resumed["global_step"], res["global_step"])
        self.assertEqual(resumed["tokens_seen"], res["tokens_seen"])
        self.assertAlmostEqual(resumed["train_loss"], res["train_loss"], delta=1e-5)
        self.assertAlmostEqual(resumed["validation_loss"], res["validation_loss"], delta=1e-5)
        self.assertAlmostEqual(resumed["test_loss"], res["test_loss"], delta=1e-5)
        for name, param in res["model"].items():
            torch.testing.assert_close(resumed["model"][name], param, atol=1e-5, rtol=1e-4)

    def test_sft_launcher_cli_run_and_resume(self):
        cfg_path = self.root / "sft.toml"
        cfg = ConfigSFT.from_dict(
            _sft_config_dict(self.root, name="cli-sft", batch_size=2, grad_accum_steps=1, max_steps=2)
        ).with_overrides({"checkpoint.interval_steps": 1})
        cfg.save(cfg_path)

        sft_trainer.main(["--config", str(cfg_path)])
        run_dir = self.root / "runs" / "cli-sft"
        self.assertTrue((run_dir / "checkpoints" / "step_00000002.pt").is_file())

        step1_ckpt = run_dir / "checkpoints" / "step_00000001.pt"
        sft_trainer.main([
            "--resume", str(step1_ckpt),
            "--override", "name=cli-sft-resumed",
        ])
        self.assertTrue((self.root / "runs" / "cli-sft-resumed" / "checkpoints" / "step_00000002.pt").is_file())

    def test_update_token_weighting_single_allreduce_and_zero_token_guard(self):
        # Single-batch (bs=4, ga=1) vs accumulated (bs=2, ga=2) on unequal-length examples.
        full_bs = self.make_trainer(
            name="token-weight-bs4", batch_size=4, grad_accum_steps=1,
            epochs=1, max_steps=1, z_loss_coefficient=0.05,
        )
        accum = self.make_trainer(
            name="token-weight-bs2-ga2", batch_size=2, grad_accum_steps=2,
            epochs=1, max_steps=1, z_loss_coefficient=0.05,
        )
        full_bs.train()
        accum.train()
        self.assertEqual(full_bs.tokens_seen, accum.tokens_seen)
        self.assertEqual(full_bs.examples_seen, accum.examples_seen)
        self.assertAlmostEqual(full_bs.train_loss, accum.train_loss, delta=1e-6)
        for name, param in full_bs.model.named_parameters():
            torch.testing.assert_close(accum.model.state_dict()[name], param, atol=1e-5, rtol=1e-4)

        # Verify _update streams microbatches and only performs one all_reduce_sum (after backward).
        probe = self.make_trainer(
            name="single-allreduce-check", batch_size=2, grad_accum_steps=2,
            epochs=1, max_steps=1,
        )
        events: list[str] = []
        orig_fb = probe.forward_backward

        def tracked_fb(*args, **kwargs):
            events.append("forward_backward")
            return orig_fb(*args, **kwargs)

        def tracked_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
            events.append("all_reduce_sum")
            return tensor

        iterator = probe._train_iterator()
        with (
            patch.object(probe, "forward_backward", side_effect=tracked_fb),
            patch.object(type(probe.distributed), "enabled", property(lambda self: True)),
            patch.object(probe.distributed, "all_reduce_sum", side_effect=tracked_all_reduce),
        ):
            probe._update(iterator)
        self.assertEqual(events, ["forward_backward", "forward_backward", "all_reduce_sum"])

        # All-masked step must raise without stepping the optimizer.
        zero_trainer = self.make_trainer(
            name="zero-active-check", batch_size=2, grad_accum_steps=1,
            epochs=1, max_steps=1,
        )
        before_weight = zero_trainer.model.embeddings.weight.detach().clone()
        empty_batch = (
            torch.full((2, 16), 3, dtype=torch.long),
            torch.full((2, 16), -100, dtype=torch.long),
        )
        with self.assertRaisesRegex(RuntimeError, "zero supervised tokens"):
            zero_trainer._update(iter([empty_batch]))
        torch.testing.assert_close(zero_trainer.model.embeddings.weight, before_weight)
        self.assertEqual(zero_trainer.global_step, 0)

    def test_periln_pretrain_to_yarn_midtrain_to_sft_roundtrip(self):
        # Build tiny flat token artifacts for PretrainingTrainer (1K -> 4K scaled down to 8 -> 16).
        def write_token_artifact(name: str, tokens: list[int]) -> Path:
            art_dir = self.root / "datasets" / name
            art_dir.mkdir(parents=True, exist_ok=True)
            raw = struct.pack(f"<{len(tokens)}H", *tokens)
            (art_dir / "tokens-00000.bin").write_bytes(raw)
            meta = {
                "format_version": 1,
                "split": name,
                "token_count": len(tokens),
                "storage": {
                    "dtype": "uint16",
                    "endianness": "little",
                    "layout": "flat_token_stream",
                    "shard_token_limit": 10000,
                },
                "tokenizer": {
                    "file": "synthetic.model",
                    "sha256": "sft-tok-sha256",
                    "vocab_size": 32,
                    "special_token_ids": {
                        "unk": 0, "bos": 1, "eos": 2, "pad": 3,
                        "system": 4, "user": 5, "assistant": 6,
                    },
                },
                "shards": [{
                    "file": "tokens-00000.bin",
                    "tokens": len(tokens),
                    "bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }],
            }
            (art_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
            return art_dir

        # Packed blocks containing multiple BOS/EOS docs and trailing PAD tokens.
        packed = ([1, 7, 8, 9, 2, 1, 10, 11, 12, 13, 2, 1, 14, 15, 2, 3] * 16) + [3]
        write_token_artifact("pretrain_train", packed)
        write_token_artifact("pretrain_val", packed)

        # Stage 1: No-decay Peri-LN pretraining (matching 261215_pretrain_nodecay architecture).
        pre_cfg = PretrainingConfig.from_dict({
            "name": "pretrain_nodecay_tiny",
            "train_dataset": {"path": "pretrain_train"},
            "validation_dataset": {"path": "pretrain_val"},
            "model": {
                "vocab_size": 32,
                "n_blocks": 1,
                "embed_dim": 16,
                "attn_heads": 4,
                "num_kv_heads": 2,
                "ffn_dim": 32,
                "seq_len": 8,
                "dropout": 0.0,
                "rope_base": 10000.0,
                "initialization": "gpt_scaled",
                "qk_norm": True,
                "peri_ln": True,
                "peri_ln_init": "gpt_scaled",
                "split_qkv_projections": True,
                "attn_bias": False,
                "ffn_bias": False,
            },
            "optimizer": {
                "kind": "muon_adamw",
                "lr": 6e-3,
                "norm_lr_multiplier": 1.0,
                "adamw": {"weight_decay": 0.0, "fused": False},
                "muon": {"lr_multiplier": 2.0, "weight_decay": 0.05},
                "schedule": {"kind": "wsd", "min_lr": 0.0, "warmup_steps": 1, "decay_fraction": 0.0},
            },
            "training": {
                "batch_size": 2,
                "grad_accum_steps": 1,
                "epochs": 1,
                "max_steps": 2,
                "z_loss_coefficient": 1e-4,
                "seed": 42,
            },
            "evaluation": {"interval_steps": 2, "steps": 2},
            "runtime": {
                "dataset_dir": str(self.root / "datasets"),
                "output_dir": str(self.root / "runs"),
                "runs_csv": str(self.root / "pretrain_runs.csv"),
                "num_workers": 0,
                "pin_memory": False,
                "compile_model": False,
            },
            "logging": {"console": False, "diagnostics_interval": 2},
            "checkpoint": {"interval_steps": 0, "keep_last": 1, "save_training_state": True},
            "distributed": {"strategy": "none"},
        })
        with PretrainingTrainer(pre_cfg) as pre_trainer:
            pre_trainer.train()
            pre_run_dir = pre_trainer.run_dir

        # Stage 2: YaRN 2x context-extension midtraining with intra-doc masking + weights-only save.
        mid_cfg = pre_cfg.with_overrides({
            "name": "midtrain_yarn_tiny",
            "init.base_checkpoint": str(pre_run_dir),
            "model.seq_len": 16,
            "model.rope_scaling.kind": "yarn",
            "model.rope_scaling.original_seq_len": 8,
            "optimizer.lr": 4e-3,
            "optimizer.schedule.warmup_steps": 1,
            "optimizer.schedule.decay_fraction": 0.5,
            "training.intra_doc_masking": True,
            "training.ignore_pad_tokens": True,
            "checkpoint.save_training_state": False,
        })
        with PretrainingTrainer(mid_cfg) as mid_trainer:
            mid_trainer.train()
            mid_run_dir = mid_trainer.run_dir
            mid_state = {k: v.detach().clone() for k, v in mid_trainer.model.state_dict().items()}
        self.assertIn("layers.0.post_attn_norm.weight", mid_state)
        self.assertIn("layers.0.post_ffn_norm.weight", mid_state)
        self.assertNotIn("layers.0.ffn.w1.bias", mid_state)

        # Stage 3: SFT directly from the weights-only midtrain run directory.
        # Leave model.peri_ln_init at default "ones" to verify init-only settings do not block load.
        sft_base_dict = _sft_config_dict(
            self.root,
            name="sft_from_midtrain",
            batch_size=2,
            grad_accum_steps=1,
            epochs=2,
            max_steps=4,
            dropout=0.1,
            base_checkpoint=str(mid_run_dir),
        )
        sft_base_dict["model"].update({
            "num_kv_heads": 2,
            "qk_norm": True,
            "peri_ln": True,
            "split_qkv_projections": True,
            "ffn_bias": False,
            "rope_scaling": {"kind": "yarn", "original_seq_len": 8},
        })
        sft_base_dict["checkpoint"]["interval_steps"] = 2

        # Missing peri_ln or mismatched ffn_bias must still be rejected loudly.
        bad_peri = copy.deepcopy(sft_base_dict)
        bad_peri["name"] = "sft_bad_periln"
        bad_peri["model"]["peri_ln"] = False
        with self.assertRaisesRegex(ValueError, "peri_ln"):
            SFTTrainer(ConfigSFT.from_dict(bad_peri))

        bad_bias = copy.deepcopy(sft_base_dict)
        bad_bias["name"] = "sft_bad_ffnbias"
        bad_bias["model"]["ffn_bias"] = True
        with self.assertRaisesRegex(ValueError, "ffn_bias"):
            SFTTrainer(ConfigSFT.from_dict(bad_bias))

        # Valid SFT loads exact midtrain weights, trains, evaluates, checkpoints, and resumes cleanly.
        sft_cfg = ConfigSFT.from_dict(sft_base_dict)
        with SFTTrainer(sft_cfg) as trainer:
            for key, tensor in mid_state.items():
                torch.testing.assert_close(trainer.model.state_dict()[key], tensor)
            trainer.train()
            self.assertEqual(trainer.global_step, 4)
            self.assertIsNotNone(trainer.train_loss)
            self.assertIsNotNone(trainer.validation_loss)
            self.assertIsNotNone(trainer.test_loss)
            sft_run_dir = trainer.run_dir
            ckpt_step2 = sft_run_dir / "checkpoints" / "step_00000002.pt"
            final_state = {k: v.detach().clone() for k, v in trainer.model.state_dict().items()}

        # Resume from mid-SFT checkpoint and verify identical final weights.
        with SFTTrainer.from_checkpoint(ckpt_step2, overrides={"name": "sft_from_midtrain_resume"}) as resumed:
            resumed.train()
            self.assertEqual(resumed.global_step, 4)
            for key, tensor in final_state.items():
                torch.testing.assert_close(resumed.model.state_dict()[key], tensor)

        # Inference loader must load both the midtrain and final SFT checkpoints cleanly.
        for run_dir in (mid_run_dir, sft_run_dir):
            loaded, vocab_size, seq_len = generate.load_model(run_dir, torch.device("cpu"))
            self.assertEqual(vocab_size, 32)
            self.assertEqual(seq_len, 16)
            logits = loaded(torch.tensor([[1, 7, 8, 9]], dtype=torch.long))
            self.assertEqual(tuple(logits.shape), (1, 4, 32))


@unittest.skipUnless(
    (TOKENIZED_DIR / "train" / "metadata.json").is_file(),
    "tokenized SFT artifacts not generated",
)
class TokenizedRealDatasetSmokeTests(unittest.TestCase):
    def test_real_tokenized_sft_dataset_smoke_run(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = ConfigSFT.from_dict({
                "name": "real-tokenized-smoke",
                "train_dataset": {"path": "train"},
                "validation_dataset": {"path": "validation"},
                "test_dataset": {"path": "test"},
                "model": {
                    "vocab_size": 16384,
                    "n_blocks": 1,
                    "embed_dim": 32,
                    "attn_heads": 4,
                    "ffn_dim": 64,
                    "seq_len": 1024,
                    "split_qkv_projections": True,
                },
                "optimizer": {
                    "kind": "adamw",
                    "lr": 1e-4,
                    "adamw": {"fused": False},
                    "schedule": {"kind": "cosine", "warmup_steps": 1},
                },
                "training": {
                    "batch_size": 2,
                    "grad_accum_steps": 1,
                    "epochs": 1,
                    "max_steps": 2,
                    "seed": 42,
                },
                "evaluation": {"interval_steps": 2, "steps": 2},
                "sft": {
                    "mask_prompt_tokens": True,
                    "pad_to_max_length": True,
                    "evaluate_test": True,
                },
                "runtime": {
                    "dataset_dir": str(TOKENIZED_DIR),
                    "output_dir": str(root / "runs"),
                    "runs_csv": str(root / "sft_runs.csv"),
                    "num_workers": 0,
                    "pin_memory": False,
                    "compile_model": False,
                },
                "logging": {"console": False, "diagnostics_interval": 2},
                "checkpoint": {"interval_steps": 0, "keep_last": 1, "save_training_state": True},
                "distributed": {"strategy": "none"},
            })
            with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
                result = sft_trainer.run_training(cfg)
            self.assertTrue(result["completed"])
            self.assertEqual(result["global_step"], 2)
            self.assertGreater(result["train_loss"], 0.0)
            self.assertGreater(result["validation_loss"], 0.0)
            self.assertGreater(result["test_loss"], 0.0)
            self.assertTrue(Path(result["checkpoint"]).is_file())


if __name__ == "__main__":
    unittest.main()
