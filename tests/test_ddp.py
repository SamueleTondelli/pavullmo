"""DistributedDataParallel config, sampler sharding, multi-process parity and resume."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import socket
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.multiprocessing as mp
from pydantic import ValidationError

from components.checkpoint import CheckpointManager, model_state_from_checkpoint
from components.data import EpochBatchSampler, ValidationBatchSampler
from components.distributed import init_distributed
from components.pretraining_trainer import PretrainingTrainer
from config import DistributedConfig, PretrainingConfig
from pavullmo import pretrain


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_artifact(root: Path, name: str, token_count: int) -> Path:
    directory = root / "datasets" / name
    directory.mkdir(parents=True, exist_ok=True)
    shards = []
    for index, start in enumerate(range(0, token_count, 19)):
        tokens = [i % 32 for i in range(start, min(start + 19, token_count))]
        data = struct.pack(f"<{len(tokens)}H", *tokens)
        file = f"tokens-{index}.bin"
        (directory / file).write_bytes(data)
        shards.append({
            "file": file,
            "tokens": len(tokens),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    metadata = {
        "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
        "token_count": token_count,
        "shards": shards,
        "tokenizer": {"vocab_size": 32, "sha256": "tokenizer-sha256"},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    return directory


def _base_config_dict(root: Path, *, name: str, batch_size: int, grad_accum_steps: int,
                      optimizer: str = "muon_adamw", dropout: float = 0.0,
                      max_steps: int = 4, strategy: str = "ddp") -> dict:
    return {
        "name": name,
        "train_dataset": {"path": "train"},
        "validation_dataset": {"path": "validation"},
        "model": {
            "vocab_size": 32, "n_blocks": 1, "embed_dim": 16,
            "attn_heads": 4, "ffn_dim": 32, "seq_len": 8, "dropout": dropout,
        },
        "optimizer": {
            "kind": optimizer,
            "adamw": {"fused": False},
            "schedule": {"kind": "cosine", "warmup_steps": 1},
        },
        "training": {
            "batch_size": batch_size,
            "grad_accum_steps": grad_accum_steps,
            "epochs": 4,
            "max_steps": max_steps,
            "z_loss_coefficient": 0.01,
            "max_grad_norm": 1.0,
            "seed": 42,
        },
        "evaluation": {"interval_steps": 2, "steps": 6},
        "runtime": {
            "dataset_dir": str(root / "datasets"),
            "output_dir": str(root / "runs"),
            "runs_csv": str(root / "results.csv"),
            "num_workers": 0,
            "pin_memory": False,
            "compile_model": False,
        },
        "logging": {"console": False, "diagnostics_interval": 2},
        "checkpoint": {"interval_steps": 0, "keep_last": 2, "save_training_state": True},
        "distributed": {"strategy": strategy, "backend": "gloo", "timeout_seconds": 60},
    }


def _ddp_parity_worker(rank: int, world_size: int, port: int, config_dict: dict, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = PretrainingConfig.from_dict(config_dict)
    with PretrainingTrainer(config) as trainer:
        trainer.train()
        if rank == 0:
            torch.save({
                "model": {k: v.cpu() for k, v in trainer.model.state_dict().items()},
                "train_loss": trainer.train_loss,
                "validation_loss": trainer.validation_loss,
                "global_step": trainer.global_step,
                "epoch": trainer.epoch,
                "next_batch": trainer.next_batch,
                "tokens_seen": trainer.tokens_seen,
                "checkpoint": str(trainer.checkpoints.latest_checkpoint),
            }, out_path)


def _ddp_stop_worker(rank: int, world_size: int, port: int, config_dict: dict,
                     out_path: str, stop_on_rank: int | None, stop_step: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = PretrainingConfig.from_dict(config_dict)

    if stop_on_rank is None:
        with PretrainingTrainer(config) as trainer:
            trainer.train()
            state = trainer.state_dict()
            if rank == 0:
                torch.save(state, out_path)
        return

    with PretrainingTrainer(config) as trainer:
        original_update = trainer._update

        def hooked_update(iterator):
            metrics = original_update(iterator)
            if rank == stop_on_rank and trainer.global_step == stop_step:
                trainer.request_stop()
            return metrics

        trainer._update = hooked_update
        trainer.train()
        assert trainer.global_step == stop_step, f"rank {rank} stopped at {trainer.global_step}"
        if rank == 0:
            Path(out_path).write_text(str(trainer.checkpoints.latest_checkpoint))


def _ddp_stop_in_validate_worker(
    rank: int, world_size: int, port: int, config_dict: dict, out_dir: str, stop_step: int,
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = PretrainingConfig.from_dict(config_dict)
    save_steps: list[int] = []

    with PretrainingTrainer(config) as trainer:
        original_validate = trainer.validate
        original_save = trainer.save_checkpoint

        def hooked_validate():
            result = original_validate()
            if rank == 0 and trainer.global_step == stop_step:
                trainer.request_stop()
            return result

        def hooked_save():
            save_steps.append(trainer.global_step)
            return original_save()

        trainer.validate = hooked_validate
        trainer.save_checkpoint = hooked_save
        trainer.train()
        assert trainer.global_step == stop_step, f"rank {rank} stopped at {trainer.global_step}"
        ckpt = trainer.checkpoints.latest_checkpoint if rank == 0 else None
    (Path(out_dir) / f"rank_{rank}.json").write_text(json.dumps({
        "global_step": stop_step,
        "save_steps": save_steps,
        "checkpoint": str(ckpt) if ckpt is not None else None,
    }))


def _ddp_resume_worker(rank: int, world_size: int, port: int, checkpoint_path: str, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    with PretrainingTrainer.from_checkpoint(checkpoint_path) as restored:
        restored.train()
        state = restored.state_dict()
        if rank == 0:
            torch.save(state, out_path)


def _ddp_nonfinite_worker(rank: int, world_size: int, port: int, config_dict: dict, out_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = PretrainingConfig.from_dict(config_dict)
    raised = ""
    with PretrainingTrainer(config) as trainer:
        if rank == 1:
            trainer.model.register_forward_hook(lambda _mod, _inp, out: out + float("nan"))
        try:
            trainer.train()
        except FloatingPointError as error:
            raised = str(error)
    (Path(out_dir) / f"rank_{rank}.txt").write_text(raised)


class DistributedConfigAndSamplerTests(unittest.TestCase):
    def test_distributed_config_defaults_validation_and_preset(self):
        config = PretrainingConfig(name="test")
        self.assertEqual(config.distributed.strategy, "none")
        self.assertEqual(config.distributed.backend, "nccl")
        self.assertEqual(config.distributed.timeout_seconds, 1800)

        composed = pretrain.prepare_config(
            "300m_tuned_config.toml", None, {"name": "ddp-trial"}, extends=["ddp_config"],
        )
        self.assertEqual(composed.distributed.strategy, "ddp")
        self.assertEqual(composed.optimizer.kind, "muon_adamw")

        for invalid in (
            {"strategy": "fsdp"},
            {"backend": "mpi"},
            {"timeout_seconds": 0},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                DistributedConfig.from_dict(invalid)

    def test_init_distributed_rejects_mismatched_env(self):
        with patch.dict(os.environ, {"WORLD_SIZE": "2"}, clear=True):
            with self.assertRaisesRegex(ValueError, "distributed.strategy is 'none'"):
                init_distributed(DistributedConfig(strategy="none"), device_selector=lambda _: torch.device("cpu"))
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "torchrun"):
                init_distributed(DistributedConfig(strategy="ddp", backend="gloo"), device_selector=lambda _: torch.device("cpu"))

    def test_epoch_batch_sampler_sharding_matches_global_batch_and_cursor(self):
        for world_size in (2, 4):
            with self.subTest(world_size=world_size):
                global_sampler = EpochBatchSampler(43, 2 * world_size, seed=17)
                rank_samplers = [
                    EpochBatchSampler(43, 2, seed=17, rank=rank, world_size=world_size)
                    for rank in range(world_size)
                ]
                for sampler in rank_samplers:
                    self.assertEqual(len(sampler), len(global_sampler))
                combined = [
                    [idx for part in parts for idx in part]
                    for parts in zip(*(list(s) for s in rank_samplers))
                ]
                self.assertEqual(combined, list(global_sampler))

                global_sampler.set_epoch(1, 2)
                for sampler in rank_samplers:
                    sampler.set_epoch(1, 2)
                combined_resumed = [
                    [idx for part in parts for idx in part]
                    for parts in zip(*(list(s) for s in rank_samplers))
                ]
                self.assertEqual(combined_resumed, list(global_sampler))

    def test_validation_batch_sampler_covers_partial_tail_without_overlap(self):
        dataset_size, batch_size = 11, 3  # Global batches: [0,1,2], [3,4,5], [6,7,8], [9,10]
        for world_size in (1, 2, 4, 6):
            with self.subTest(world_size=world_size):
                samplers = [
                    ValidationBatchSampler(dataset_size, batch_size, rank=rank, world_size=world_size)
                    for rank in range(world_size)
                ]
                seen = [idx for sampler in samplers for batch in sampler for idx in batch]
                self.assertEqual(sorted(seen), list(range(dataset_size)))
                self.assertEqual(sum(len(s) for s in samplers), 4)


class MultiProcessDDPTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        _write_artifact(self.root, "train", 257)       # 32 blocks
        _write_artifact(self.root, "validation", 89)   # 11 blocks (partial final batch)
        self.addCleanup(self.directory.cleanup)

    def test_ddp_matches_single_process_for_adamw_and_muon(self):
        for optimizer in ("adamw", "muon_adamw"):
            with self.subTest(optimizer=optimizer):
                single_root = self.root / f"single-{optimizer}"
                ddp_root = self.root / f"ddp-{optimizer}"
                _write_artifact(single_root, "train", 257)
                _write_artifact(single_root, "validation", 89)
                _write_artifact(ddp_root, "train", 257)
                _write_artifact(ddp_root, "validation", 89)

                single_cfg = PretrainingConfig.from_dict(_base_config_dict(
                    single_root, name="parity", batch_size=4, grad_accum_steps=2,
                    optimizer=optimizer, dropout=0.0, max_steps=4, strategy="none",
                ))
                with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
                    with PretrainingTrainer(single_cfg) as single:
                        single.train()
                        expected = {
                            "model": copy.deepcopy(single.model.state_dict()),
                            "train_loss": single.train_loss,
                            "validation_loss": single.validation_loss,
                            "global_step": single.global_step,
                            "epoch": single.epoch,
                            "next_batch": single.next_batch,
                            "tokens_seen": single.tokens_seen,
                        }

                ddp_cfg_dict = _base_config_dict(
                    ddp_root, name="parity", batch_size=2, grad_accum_steps=2,
                    optimizer=optimizer, dropout=0.0, max_steps=4, strategy="ddp",
                )
                out_path = str(ddp_root / "ddp_out.pt")
                mp.spawn(
                    _ddp_parity_worker,
                    args=(2, _free_port(), ddp_cfg_dict, out_path),
                    nprocs=2,
                    join=True,
                )
                actual = torch.load(out_path, map_location="cpu", weights_only=False)
                self.assertEqual(actual["global_step"], expected["global_step"])
                self.assertEqual(actual["epoch"], expected["epoch"])
                self.assertEqual(actual["next_batch"], expected["next_batch"])
                self.assertEqual(actual["tokens_seen"], expected["tokens_seen"])
                self.assertAlmostEqual(actual["train_loss"], expected["train_loss"], places=5)
                self.assertAlmostEqual(actual["validation_loss"], expected["validation_loss"], places=5)
                for name, tensor in expected["model"].items():
                    torch.testing.assert_close(actual["model"][name], tensor, rtol=1e-5, atol=1e-6)

                # Rank 0 writes exactly one CSV row and an unwrapped checkpoint usable by generation.
                with (ddp_root / "results.csv").open(newline="") as file:
                    rows = list(csv.DictReader(file))
                self.assertEqual(len(rows), 1)
                payload = CheckpointManager.read(actual["checkpoint"])
                weights = model_state_from_checkpoint(payload)
                self.assertFalse(any(key.startswith("module.") for key in weights))

                # Resuming a 2-rank DDP checkpoint as single-process must be rejected.
                with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
                    with self.assertRaisesRegex(ValueError, "distributed topology"):
                        PretrainingTrainer.from_checkpoint(
                            actual["checkpoint"], overrides={"distributed.strategy": "none"},
                        )

    def test_ddp_graceful_stop_sync_and_resume_match_uninterrupted_with_dropout(self):
        base_root = self.root / "base"
        resumed_root = self.root / "resumed"
        for target in (base_root, resumed_root):
            _write_artifact(target, "train", 257)
            _write_artifact(target, "validation", 89)

        base_cfg = _base_config_dict(
            base_root, name="resume-test", batch_size=2, grad_accum_steps=2,
            optimizer="muon_adamw", dropout=0.2, max_steps=4, strategy="ddp",
        )
        resumed_cfg = _base_config_dict(
            resumed_root, name="resume-test", batch_size=2, grad_accum_steps=2,
            optimizer="muon_adamw", dropout=0.2, max_steps=4, strategy="ddp",
        )
        base_out = str(base_root / "state.pt")
        checkpoint_ref = resumed_root / "checkpoint_path.txt"
        resumed_out = str(resumed_root / "state.pt")

        mp.spawn(
            _ddp_stop_worker,
            args=(2, _free_port(), base_cfg, base_out, None, 2),
            nprocs=2,
            join=True,
        )
        # Trigger stop on rank 1 only to verify cross-rank stop synchronization.
        mp.spawn(
            _ddp_stop_worker,
            args=(2, _free_port(), resumed_cfg, str(checkpoint_ref), 1, 2),
            nprocs=2,
            join=True,
        )
        checkpoint_path = checkpoint_ref.read_text().strip()
        mp.spawn(
            _ddp_resume_worker,
            args=(2, _free_port(), checkpoint_path, resumed_out),
            nprocs=2,
            join=True,
        )
        expected = torch.load(base_out, map_location="cpu", weights_only=True)
        actual = torch.load(resumed_out, map_location="cpu", weights_only=True)
        self.assertEqual(actual["progress"], expected["progress"])
        for name, tensor in expected["model"].items():
            torch.testing.assert_close(actual["model"][name], tensor, rtol=0, atol=0)

    def test_ddp_single_rank_nonfinite_loss_aborts_all_ranks_without_hanging(self):
        nan_root = self.root / "nan"
        _write_artifact(nan_root, "train", 257)
        _write_artifact(nan_root, "validation", 89)
        out_dir = nan_root / "errors"
        out_dir.mkdir(parents=True)
        cfg = _base_config_dict(
            nan_root, name="nan-test", batch_size=2, grad_accum_steps=2,
            optimizer="adamw", dropout=0.0, max_steps=2, strategy="ddp",
        )
        mp.spawn(
            _ddp_nonfinite_worker,
            args=(2, _free_port(), cfg, str(out_dir)),
            nprocs=2,
            join=True,
        )
        for rank in (0, 1):
            text = (out_dir / f"rank_{rank}.txt").read_text()
            self.assertIn("non-finite training objective", text)

    def test_ddp_batched_muon_sharded_non_divisible_buckets_matches_single_process(self):
        single_root = self.root / "gqa-single"
        ddp_root = self.root / "gqa-ddp"
        resumed_root = self.root / "gqa-resumed"
        for target in (single_root, ddp_root, resumed_root):
            _write_artifact(target, "train", 257)
            _write_artifact(target, "validation", 89)

        model_overrides = {
            "vocab_size": 32,
            "n_blocks": 3,
            "embed_dim": 16,
            "attn_heads": 4,
            "num_kv_heads": 2,
            "split_qkv_projections": True,
            "ffn_dim": 32,
            "seq_len": 8,
            "dropout": 0.0,
        }
        single_cfg_dict = _base_config_dict(
            single_root,
            name="gqa-muon",
            batch_size=4,
            grad_accum_steps=1,
            optimizer="muon_adamw",
            max_steps=4,
            strategy="none",
        )
        single_cfg_dict["model"] = model_overrides
        with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
            with PretrainingTrainer(PretrainingConfig.from_dict(single_cfg_dict)) as single:
                single.train()
                expected_model = copy.deepcopy(single.model.state_dict())
                expected_train = single.train_loss
                expected_val = single.validation_loss

        ddp_cfg_dict = _base_config_dict(
            ddp_root,
            name="gqa-muon",
            batch_size=2,
            grad_accum_steps=1,
            optimizer="muon_adamw",
            max_steps=4,
            strategy="ddp",
        )
        ddp_cfg_dict["model"] = model_overrides
        out_path = str(ddp_root / "ddp_out.pt")
        mp.spawn(
            _ddp_parity_worker,
            args=(2, _free_port(), ddp_cfg_dict, out_path),
            nprocs=2,
            join=True,
        )
        actual = torch.load(out_path, map_location="cpu", weights_only=False)
        self.assertAlmostEqual(actual["train_loss"], expected_train, places=5)
        self.assertAlmostEqual(actual["validation_loss"], expected_val, places=5)
        for name, tensor in expected_model.items():
            torch.testing.assert_close(actual["model"][name], tensor, rtol=1e-5, atol=1e-6)

        # Also verify interrupted stop + checkpoint resume with sharded BatchedMuon.
        resumed_cfg_dict = _base_config_dict(
            resumed_root,
            name="gqa-muon",
            batch_size=2,
            grad_accum_steps=1,
            optimizer="muon_adamw",
            max_steps=4,
            strategy="ddp",
        )
        resumed_cfg_dict["model"] = model_overrides
        checkpoint_ref = resumed_root / "checkpoint_path.txt"
        resumed_out = str(resumed_root / "resumed_state.pt")
        mp.spawn(
            _ddp_stop_worker,
            args=(2, _free_port(), resumed_cfg_dict, str(checkpoint_ref), 0, 2),
            nprocs=2,
            join=True,
        )
        checkpoint_path = checkpoint_ref.read_text().strip()
        mp.spawn(
            _ddp_resume_worker,
            args=(2, _free_port(), checkpoint_path, resumed_out),
            nprocs=2,
            join=True,
        )
        resumed_state = torch.load(resumed_out, map_location="cpu", weights_only=True)
        for name, tensor in expected_model.items():
            torch.testing.assert_close(resumed_state["model"][name], tensor, rtol=1e-5, atol=1e-6)

    def test_ddp_stop_inside_validate_synchronizes_and_avoids_duplicate_save(self):
        stop_root = self.root / "stop-in-validate"
        _write_artifact(stop_root, "train", 257)
        _write_artifact(stop_root, "validation", 89)
        out_dir = stop_root / "results"
        out_dir.mkdir(parents=True)

        cfg = _base_config_dict(
            stop_root, name="stop-val", batch_size=2, grad_accum_steps=1,
            optimizer="adamw", dropout=0.0, max_steps=6, strategy="ddp",
        )
        cfg["evaluation"]["interval_steps"] = 2
        cfg["checkpoint"]["interval_steps"] = 2
        cfg["distributed"]["timeout_seconds"] = 15

        mp.spawn(
            _ddp_stop_in_validate_worker,
            args=(2, _free_port(), cfg, str(out_dir), 2),
            nprocs=2,
            join=True,
        )
        for rank in (0, 1):
            info = json.loads((out_dir / f"rank_{rank}.json").read_text())
            self.assertEqual(info["global_step"], 2)
            self.assertEqual(info["save_steps"], [2])
        rank0 = json.loads((out_dir / "rank_0.json").read_text())
        self.assertTrue(Path(rank0["checkpoint"]).is_file())

    def test_stop_on_checkpoint_interval_during_update_saves_once(self):
        stop_root = self.root / "stop-interval-update"
        _write_artifact(stop_root, "train", 257)
        _write_artifact(stop_root, "validation", 89)
        cfg = _base_config_dict(
            stop_root, name="stop-update-interval", batch_size=4, grad_accum_steps=1,
            optimizer="adamw", dropout=0.0, max_steps=6, strategy="none",
        )
        cfg["evaluation"]["interval_steps"] = 2
        cfg["checkpoint"]["interval_steps"] = 2

        with patch("components.generic_trainer._select_device", return_value=torch.device("cpu")):
            with PretrainingTrainer(PretrainingConfig.from_dict(cfg)) as trainer:
                original_update = trainer._update
                original_save = trainer.save_checkpoint
                save_steps: list[int] = []

                def hooked_update(iterator):
                    metrics = original_update(iterator)
                    if trainer.global_step == 2:
                        trainer.request_stop()
                    return metrics

                def hooked_save():
                    save_steps.append(trainer.global_step)
                    return original_save()

                trainer._update = hooked_update
                trainer.save_checkpoint = hooked_save
                trainer.train()
                self.assertEqual(trainer.global_step, 2)
                self.assertEqual(save_steps, [2])
                self.assertTrue(trainer.checkpoints.latest_checkpoint.is_file())

    def test_ddp_eos_momentum_and_hessian_probes_sync_across_ranks(self):
        import math
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        ddp_root = self.root / "ddp-eos-probes"
        _write_artifact(ddp_root, "train", 257)
        _write_artifact(ddp_root, "validation", 89)
        cfg = _base_config_dict(
            ddp_root, name="ddp-eos", batch_size=2, grad_accum_steps=1,
            optimizer="muon_adamw", dropout=0.0, max_steps=4, strategy="ddp",
        )
        cfg["logging"].update({
            "diagnostics_interval": 2,
            "eos_probe_interval": 2,
            "hessian_probe_interval": 2,
            "hessian_power_iters": 4,
            "hessian_probe_batch_size": 2,
        })
        out_path = str(ddp_root / "rank0.pt")
        mp.spawn(
            _ddp_parity_worker,
            args=(2, _free_port(), cfg, out_path),
            nprocs=2,
            join=True,
        )
        events = EventAccumulator(str(ddp_root / "runs/ddp-eos/tensorboard"), size_guidance={"scalars": 0}).Reload()
        tags = set(events.Tags()["scalars"])
        for tag in (
            "optimizer/muon/angular_step",
            "momentum/muon/grad_momentum_cosine",
            "diagnostics/consecutive_grad_cosine",
            "eos/taylor_overshoot_ratio",
            "eos/optimizers/muon/directional_sharpness",
            "eos/hessian_lambda_max",
            "eos/hessian_muon_lambda_max",
            "eos/hessian_adamw_precond_lambda_max",
        ):
            self.assertIn(tag, tags)
            vals = [e.value for e in events.Scalars(tag)]
            self.assertTrue(vals and all(math.isfinite(v) for v in vals), tag)


def _ddp_cuda_nccl_worker(rank: int, world_size: int, port: int, config_dict: dict, out_path: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    config = PretrainingConfig.from_dict(config_dict)
    with PretrainingTrainer(config) as trainer:
        original_update = trainer._update

        def stop_at_two(iterator):
            metrics = original_update(iterator)
            if trainer.global_step == 2:
                trainer.request_stop()
            return metrics

        trainer._update = stop_at_two
        trainer.train()
        assert trainer.global_step == 2
        if rank == 0:
            Path(out_path).write_text(str(trainer.checkpoints.latest_checkpoint))


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "requires BF16 CUDA")
class CudaDDPTests(unittest.TestCase):
    def test_cuda_nccl_compiled_ddp_with_grad_accum_and_resume(self):
        world_size = min(2, torch.cuda.device_count())
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _write_artifact(root, "train", 257)
            _write_artifact(root, "validation", 89)
            cfg = _base_config_dict(
                root, name="cuda-ddp", batch_size=2, grad_accum_steps=2,
                optimizer="muon_adamw", dropout=0.1, max_steps=4, strategy="ddp",
            )
            cfg["optimizer"]["adamw"]["fused"] = True
            cfg["runtime"]["compile_model"] = True
            cfg["runtime"]["compile_mode"] = "default"
            cfg["distributed"]["backend"] = "nccl"

            checkpoint_ref = root / "checkpoint_path.txt"
            resumed_out = str(root / "resumed_state.pt")
            mp.spawn(
                _ddp_cuda_nccl_worker,
                args=(world_size, _free_port(), cfg, str(checkpoint_ref)),
                nprocs=world_size,
                join=True,
            )
            checkpoint_path = checkpoint_ref.read_text().strip()
            mp.spawn(
                _ddp_resume_worker,
                args=(world_size, _free_port(), checkpoint_path, resumed_out),
                nprocs=world_size,
                join=True,
            )
            state = torch.load(resumed_out, map_location="cpu", weights_only=True)
            self.assertEqual(state["progress"]["global_step"], 4)
            self.assertEqual(state["execution"]["strategy"], "ddp")
            self.assertEqual(state["execution"]["world_size"], world_size)
            self.assertEqual(len(state["rng"]["ranks"]), world_size)
            for entry in state["rng"]["ranks"]:
                self.assertEqual(len(entry["cuda"]), 1)


if __name__ == "__main__":
    unittest.main()
