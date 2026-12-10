"""Single-GPU and DDP supervised fine-tuning extending GenericTrainer."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import signal
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path
from typing import Any, Self

import torch
import torch.nn.functional as F
from loguru import logger
from pydantic import BaseModel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from config import CheckpointConfig, ConfigSFT, ModelConfig, TrainerConfig, configure_logging
from config.serialization import dump_toml, parse_toml

from .checkpoint import CheckpointManager, model_state_from_checkpoint, optimizer_parameter_names
from .diagnostics import gradient_group_name, norm_subgroup_name
from .generic_trainer import GenericTrainer
from .profiling import (
    cuda_profiler_start,
    cuda_profiler_stop,
    nvtx_enabled,
    nvtx_range,
    parse_profile_step_window,
)
from .sft_data import SFTDataset, SFTEvalDataLoader, SFTTrainDataLoader


_STRUCTURAL_MODEL_FIELDS = (
    "vocab_size",
    "n_blocks",
    "embed_dim",
    "attn_heads",
    "num_kv_heads",
    "ffn_dim",
    "seq_len",
    "rope_base",
    "qk_norm",
    "split_qkv_projections",
    "canon_layers",
    "attn_bias",
    "canon_kernel_size",
    "residual_kind",
    "attnres_blocks",
    "mhc_streams",
    "mhc_sinkhorn_iters",
)


def _known_settings(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return {name: _known_settings(getattr(value, name)) for name in type(value).model_fields}
    if isinstance(value, list):
        return [_known_settings(item) for item in value]
    return value


def _training_signature(config: ConfigSFT) -> dict[str, Any]:
    signature = {
        name: _known_settings(getattr(config, name))
        for name in ("model", "optimizer", "training", "evaluation", "sft")
    }
    # Base checkpoint weights are already captured in the checkpoint state dict,
    # allowing mount paths to change on resume without breaking continuity.
    signature["sft"] = {
        key: value for key, value in signature["sft"].items() if key != "base_checkpoint"
    }
    return signature


def _sft_dataset_identity(dataset: SFTDataset) -> str:
    metadata = dataset.metadata
    tokenizer = metadata.get("tokenizer", {})
    if not isinstance(tokenizer.get("sha256"), str) or not tokenizer["sha256"]:
        raise ValueError("SFT dataset metadata must contain a tokenizer SHA256")
    shards = []
    for key in ("shards", "mask_shards"):
        entries = []
        for shard in metadata[key]:
            if not isinstance(shard.get("sha256"), str) or not shard["sha256"]:
                raise ValueError(f"SFT dataset metadata must contain a SHA256 for every {key} entry")
            entries.append({"tokens": shard["tokens"], "sha256": shard["sha256"]})
        shards.append((key, entries))
    offsets = metadata.get("offsets", {})
    if not isinstance(offsets.get("sha256"), str) or not offsets["sha256"]:
        raise ValueError("SFT dataset metadata must contain an offsets SHA256")
    identity = {
        "dataset_kind": metadata["dataset_kind"],
        "format_version": metadata["format_version"],
        "storage": metadata["storage"],
        "token_count": dataset.total_tokens,
        "example_count": dataset.example_count,
        "tokenizer": {
            "sha256": tokenizer["sha256"],
            "vocab_size": tokenizer.get("vocab_size"),
            "special_token_ids": tokenizer.get("special_token_ids"),
        },
        "shards": dict(shards),
        "offsets": {"count": offsets.get("count"), "sha256": offsets["sha256"]},
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _resolve_base_checkpoint(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"base checkpoint not found: {path}")
    directory = path / "checkpoints"
    if not directory.is_dir():
        directory = path
    manager = CheckpointManager(CheckpointConfig(), directory)
    try:
        return manager.latest_checkpoint
    except FileNotFoundError:
        candidates = sorted(item for item in directory.glob("*.pt") if item.is_file())
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise FileNotFoundError(f"no checkpoints found in {directory}") from None
        raise ValueError(f"multiple checkpoints in {directory}; specify a file path") from None


def _validate_base_checkpoint_model(payload: dict[str, Any], model_config: ModelConfig) -> None:
    saved_model: ModelConfig | None = None
    if "trainer_state" in payload:
        text = payload.get("config_toml")
        if not isinstance(text, str):
            raise ValueError("base checkpoint is missing its TOML configuration")
        data = parse_toml(text)
        if not isinstance(data.get("model"), dict):
            raise ValueError("base checkpoint configuration must contain a [model] section")
        saved_model = ModelConfig.from_dict(data["model"])
    elif isinstance(payload.get("hyperparameters"), dict):
        hp = payload["hyperparameters"]
        raw = {
            "vocab_size": int(hp["VOCAB_SIZE"]),
            "n_blocks": int(hp["N_BLOCKS"]),
            "embed_dim": int(hp["EMBED_DIM"]),
            "attn_heads": int(hp["ATTN_HEADS"]),
            "num_kv_heads": int(hp.get("NUM_KV_HEADS", 0)),
            "ffn_dim": int(hp["FFN_DIM"]),
            "seq_len": int(hp["SEQ_LEN"]),
            "rope_base": float(hp["ROPE_BASE"]),
            "qk_norm": bool(hp.get("QK_NORM", False)),
            "split_qkv_projections": bool(hp.get("SPLIT_QKV_PROJECTIONS", False)),
            "canon_layers": bool(hp.get("CANON_LAYERS", False)),
            "attn_bias": bool(hp.get("ATTN_BIAS", False)),
            "canon_kernel_size": int(hp.get("CANON_KERNEL_SIZE", 4)),
            "residual_kind": str(hp.get("RESIDUAL_KIND", "standard")),
            "attnres_blocks": int(hp.get("ATTNRES_BLOCKS", 6)),
            "mhc_streams": int(hp.get("MHC_STREAMS", 4)),
            "mhc_sinkhorn_iters": int(hp.get("MHC_SINKHORN_ITERS", 20)),
        }
        saved_model = ModelConfig.from_dict(raw)

    if saved_model is None:
        return

    mismatches = [
        f"model.{field} ({getattr(saved_model, field)!r} != {getattr(model_config, field)!r})"
        for field in _STRUCTURAL_MODEL_FIELDS
        if getattr(saved_model, field) != getattr(model_config, field)
    ]
    if mismatches:
        raise ValueError(
            "base checkpoint architecture does not match config: " + ", ".join(mismatches)
        )


class SFTTrainer(GenericTrainer[ConfigSFT]):
    """Own datasets, assistant-masked loss, DDP scaling, evaluation, and resume for SFT."""

    def __init__(
        self,
        config: ConfigSFT,
        *,
        _defer_run_artifacts: bool = False,
        _load_base_checkpoint: bool = True,
    ) -> None:
        self.config = ConfigSFT.model_validate(
            config.to_dict(), context={"warn_unknown_config": False},
        )
        profile_window = parse_profile_step_window()
        distributed = self._create_distributed(self.config.distributed)
        try:
            configure_logging(
                self.config.logging,
                rank=distributed.rank,
                world_size=distributed.world_size,
            )
            self.dataset_dir = Path(self.config.runtime.dataset_dir).expanduser().resolve()
            self.runs_csv = Path(self.config.runtime.runs_csv).expanduser().resolve()
            self.train_loader = SFTTrainDataLoader(
                self.dataset_dir / self.config.train_dataset.path,
                self.config,
                rank=distributed.rank,
                world_size=distributed.world_size,
            )
            self.validation_loader = SFTEvalDataLoader(
                self.dataset_dir / self.config.validation_dataset.path,
                self.config,
                rank=distributed.rank,
                world_size=distributed.world_size,
                split_name="validation",
            )
            self.test_loader = SFTEvalDataLoader(
                self.dataset_dir / self.config.test_dataset.path,
                self.config,
                rank=distributed.rank,
                world_size=distributed.world_size,
                split_name="test",
            )
            loaders = (self.train_loader, self.validation_loader, self.test_loader)
            for loader in loaders:
                vocabulary = loader.dataset.metadata.get("tokenizer", {}).get("vocab_size")  # type: ignore[attr-defined]
                if vocabulary != self.config.model.vocab_size:
                    raise ValueError("SFT dataset tokenizer vocabulary must match model.vocab_size")
            tokenizer_hashes = {
                loader.dataset.metadata["tokenizer"].get("sha256") for loader in loaders  # type: ignore[attr-defined]
            }
            if len(tokenizer_hashes) != 1:
                raise ValueError("SFT train, validation, and test artifacts must use the same tokenizer")

            self.dataset_identities = {
                "train": _sft_dataset_identity(self.train_loader.dataset),  # type: ignore[arg-type]
                "validation": _sft_dataset_identity(self.validation_loader.dataset),  # type: ignore[arg-type]
                "test": _sft_dataset_identity(self.test_loader.dataset),  # type: ignore[arg-type]
            }

            self.optimizer_steps_per_epoch = (
                len(self.train_loader) // self.config.training.grad_accum_steps
            )
            available = self.optimizer_steps_per_epoch * self.config.training.epochs
            self.total_steps = (
                min(available, self.config.training.max_steps)
                if self.config.training.max_steps
                else available
            )
            super().__init__(
                self.config,
                total_steps=self.total_steps,
                seed=self.config.training.seed,
                distributed=distributed,
                _defer_run_artifacts=_defer_run_artifacts,
            )
        except BaseException:
            distributed.destroy()
            raise

        self.source_checkpoint = ""
        if _load_base_checkpoint and self.config.sft.base_checkpoint:
            base_path = _resolve_base_checkpoint(self.config.sft.base_checkpoint)
            payload = torch.load(base_path, map_location="cpu", weights_only=True)
            _validate_base_checkpoint_model(payload, self.config.model)
            state_dict = model_state_from_checkpoint(payload)
            self.model.load_state_dict(state_dict, strict=True)
            self.source_checkpoint = str(base_path)
            logger.info("Loaded SFT base checkpoint {}", self.source_checkpoint)

        self.global_step = 0
        self.epoch = 0
        self.next_batch = 0
        self.tokens_seen = 0
        self.examples_seen = 0
        self.clipped_steps = 0
        self.train_loss: float | None = None
        self.validation_loss: float | None = None
        self.best_validation_loss: float | None = None
        self.test_loss: float | None = None
        self.last_validation_step = 0
        self._at_update_boundary = True
        self._running = False
        self._stop_requested = False
        self._epoch_loader_rng: torch.Tensor | None = None
        self._nvtx = nvtx_enabled() and self.device.type == "cuda"
        self._profile_window = profile_window

        for name, value in self.config.to_dict().items():
            if name not in TrainerConfig.model_fields:
                logger.info(
                    "SFTTrainer config.{}: {}",
                    name,
                    dump_toml({name: value}, compact=True),
                )
        logger.info(
            "Configured SFTTrainer '{}' for {} optimizer steps (mask_prompt_tokens={}, pad_to_max_length={})",
            self.config.name,
            self.total_steps,
            self.config.sft.mask_prompt_tokens,
            self.config.sft.pad_to_max_length,
        )

    def _assert_update_boundary(self) -> None:
        accumulation = self.config.training.grad_accum_steps
        if (
            not self._at_update_boundary
            or not 0 <= self.global_step <= self.total_steps
            or self.next_batch % accumulation
            or not 0 <= self.next_batch < self.optimizer_steps_per_epoch * accumulation
            or self.global_step != self.epoch * self.optimizer_steps_per_epoch + self.next_batch // accumulation
            or any(
                scheduler.last_epoch != self.global_step
                for scheduler in self.optimizer.schedulers.values()
            )
        ):
            raise RuntimeError(
                "SFTTrainer requires a completed optimizer and scheduler update; restore a checkpoint after a failed update"
            )

    @staticmethod
    def _iterator(loader: Any, start_rng: torch.Tensor | None = None):
        current = loader.generator.get_state()
        if start_rng is None:
            start_rng = current
            torch.empty((), dtype=torch.int64).random_(generator=loader.generator)
            current = loader.generator.get_state()
        loader.generator.set_state(start_rng)
        try:
            return iter(loader)
        finally:
            loader.generator.set_state(current)

    def _train_iterator(self):
        self.train_loader.set_epoch(self.epoch, self.next_batch)
        if self._epoch_loader_rng is None:
            self._epoch_loader_rng = self.train_loader.generator.get_state()
            torch.empty((), dtype=torch.int64).random_(generator=self.train_loader.generator)
        return self._iterator(self.train_loader, self._epoch_loader_rng)

    def request_stop(self) -> None:
        """Ask train() to save and return after its current complete update."""
        self._stop_requested = True

    @contextmanager
    def _stop_signals(self):
        previous = {}
        if threading.current_thread() is threading.main_thread():
            def stop(signum, frame):
                self.request_stop()

            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, stop)
        try:
            yield
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)

    def _diagnostics(self) -> dict[str, float]:
        groups: dict[str, torch.Tensor] = {}
        for name, parameter in self.model.named_parameters():
            if parameter.grad is None:
                continue
            group = gradient_group_name(name)
            squared = parameter.grad.detach().float().norm().square()
            groups[group] = groups.get(group, 0) + squared
            if group in {"attention_query", "attention_key", "attention_value"}:
                groups["attention_qkv"] = groups.get("attention_qkv", 0) + squared
            if group == "norms":
                subgroup = norm_subgroup_name(name)
                if subgroup is not None:
                    groups[subgroup] = groups.get(subgroup, 0) + squared
        values = {
            f"gradient_groups/{name}": value.sqrt().item() for name, value in groups.items()
        }
        parameters = list(self.model.parameters())
        norm = torch.stack([parameter.detach().norm() for parameter in parameters]).norm().item()
        values["diagnostics/parameter_norm"] = norm
        values["diagnostics/parameter_rms"] = norm / math.sqrt(sum(p.numel() for p in parameters))
        values["diagnostics/embedding_norm"] = self.model.embeddings.weight.detach().norm().item()
        return values

    def compute_loss(
        self,
        logits: torch.Tensor,
        *,
        labels: torch.Tensor,
        loss_scale: float,
        metrics: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Assistant-masked cross-entropy + optional masked z-loss, scaled for global tokens."""
        training = self.config.training
        flat_logits = logits.flatten(0, 1)
        flat_labels = labels.flatten()
        active_mask = flat_labels != -100
        ce_sum = F.cross_entropy(flat_logits, flat_labels, ignore_index=-100, reduction="sum")
        if training.z_loss_coefficient:
            z_loss_sum = (
                flat_logits.float().logsumexp(dim=-1).square()
                * active_mask.to(dtype=torch.float32)
            ).sum()
        else:
            z_loss_sum = ce_sum.new_zeros(())
        objective_sum = ce_sum + training.z_loss_coefficient * z_loss_sum
        detached_objective = objective_sum.detach()
        metrics["ce_sum"] = ce_sum.detach()
        metrics["objective_sum"] = detached_objective
        metrics["z_loss_sum"] = z_loss_sum.detach()
        metrics["nonfinite"] = (~torch.isfinite(detached_objective)).to(dtype=torch.float64)
        return objective_sum * loss_scale

    def _is_scheduled_diag_step(self, step: int, interval: int) -> bool:
        return bool(interval > 0 and (step == 1 or step == self.total_steps or step % interval == 0))

    def _update(self, iterator: Any) -> dict[str, float]:
        """Consume one accumulation group with token-weighted DDP gradient scaling."""
        self._at_update_boundary = False
        with nvtx_range("train_step", enabled=self._nvtx):
            self.model.zero_grad(set_to_none=True)
            training = self.config.training
            logging_cfg = self.config.logging
            next_step = self.global_step + 1
            run_diag = self._is_scheduled_diag_step(next_step, logging_cfg.diagnostics_interval)

            step_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            local_active_tokens = 0
            local_examples = 0
            for _ in range(training.grad_accum_steps):
                with nvtx_range("data_h2d", enabled=self._nvtx):
                    inputs, labels = next(iterator)
                    inputs = inputs.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                local_active_tokens += int((labels != -100).sum().item())
                local_examples += int(labels.size(0))
                step_batches.append((inputs, labels))

            active_t = torch.tensor(
                [float(local_active_tokens), float(local_examples)],
                dtype=torch.float64,
                device=self.device,
            )
            if self.distributed.enabled:
                active_t = self.distributed.all_reduce_sum(active_t)
            global_active_tokens = float(active_t[0].item())
            global_examples = int(round(active_t[1].item()))
            if global_active_tokens <= 0.0:
                raise RuntimeError(f"SFT training step {next_step} produced zero supervised tokens")

            # DDP averages gradients by 1 / world_size, so scaling each local sum by
            # world_size / global_active_tokens yields the exact global token-mean gradient.
            loss_scale = float(self.distributed.world_size) / global_active_tokens

            ce_tensors: list[torch.Tensor] = []
            objective_tensors: list[torch.Tensor] = []
            z_loss_tensors: list[torch.Tensor] = []
            nonfinite_tensors: list[torch.Tensor] = []
            for microbatch, (inputs, labels) in enumerate(step_batches):
                loss_metrics: dict[str, torch.Tensor] = {}
                with nvtx_range("forward_backward", enabled=self._nvtx):
                    self.forward_backward(
                        inputs,
                        self.compute_loss,
                        loss_kwargs={
                            "labels": labels,
                            "loss_scale": loss_scale,
                            "metrics": loss_metrics,
                        },
                        sync_gradients=microbatch == training.grad_accum_steps - 1,
                    )
                ce_tensors.append(loss_metrics["ce_sum"])
                objective_tensors.append(loss_metrics["objective_sum"])
                z_loss_tensors.append(loss_metrics["z_loss_sum"])
                nonfinite_tensors.append(loss_metrics["nonfinite"])
                if (
                    self.config.runtime.compile_model
                    and training.grad_accum_steps > 1
                    and microbatch == 0
                    and not self.distributed.enabled
                ):
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            parameter.grad = parameter.grad.clone()

            step_stats = torch.stack([
                torch.stack(ce_tensors).to(dtype=torch.float64).sum(),
                torch.stack(objective_tensors).to(dtype=torch.float64).sum(),
                torch.stack(z_loss_tensors).to(dtype=torch.float64).sum(),
                torch.stack(nonfinite_tensors).to(dtype=torch.float64).sum(),
            ])
            if self.distributed.enabled:
                with nvtx_range("ddp_metrics_allreduce", enabled=self._nvtx):
                    step_stats = self.distributed.all_reduce_sum(step_stats)

            metrics = self._diagnostics() if (self.distributed.is_main and run_diag) else {}
            with nvtx_range("grad_clip", enabled=self._nvtx):
                gradient_norm_t = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), training.max_grad_norm, error_if_nonfinite=False,
                )
            with nvtx_range("step_stats_sync", enabled=self._nvtx):
                host_stats = torch.cat([
                    step_stats,
                    gradient_norm_t.detach().to(device=self.device, dtype=torch.float64).reshape(1),
                ]).tolist()

            ce_sum, objective_sum, z_loss_sum, nonfinite, gradient_norm = host_stats
            if nonfinite > 0.0:
                raise FloatingPointError(f"non-finite SFT objective at step {next_step}")
            if not math.isfinite(gradient_norm):
                raise RuntimeError(
                    "The total norm of order 2.0 for gradients from `parameters` is "
                    "non-finite, so it cannot be clipped."
                )

            for name, optimizer in self.optimizer.optimizers.items():
                for index, group in enumerate(optimizer.param_groups):
                    metrics[f"learning_rates/{name}/group_{index}"] = group["lr"]
            metrics["train/learning_rate"] = self.optimizer.optimizers["adamw"].param_groups[0]["lr"]
            metrics["train/norm_learning_rate"] = self.optimizer.optimizers["adamw"].param_groups[2]["lr"]
            if "muon" in self.optimizer.optimizers:
                metrics["train/muon_learning_rate"] = self.optimizer.optimizers["muon"].param_groups[0]["lr"]

            with nvtx_range("optimizer_step", enabled=self._nvtx):
                self.optimizer.step_optimizer(nvtx=self._nvtx)
            self.model.zero_grad(set_to_none=True)
            with nvtx_range("schedule_step", enabled=self._nvtx):
                self.optimizer.step_schedule()

            active_tokens_int = int(round(global_active_tokens))
            self.global_step = next_step
            self.next_batch += training.grad_accum_steps
            self.tokens_seen += active_tokens_int
            self.examples_seen += global_examples
            self.clipped_steps += int(gradient_norm > training.max_grad_norm)
            self.train_loss = ce_sum / global_active_tokens
            if self.next_batch == self.optimizer_steps_per_epoch * training.grad_accum_steps:
                self.epoch += 1
                self.next_batch = 0
                self._epoch_loader_rng = None
            self._at_update_boundary = True

            z_loss_mean = z_loss_sum / global_active_tokens
            metrics.update({
                "train/loss": self.train_loss,
                "train/objective": objective_sum / global_active_tokens,
                "train/z_loss": z_loss_mean,
                "train/z_loss_contribution": training.z_loss_coefficient * z_loss_mean,
                "train/gradient_norm": gradient_norm,
                "train/clip_fraction": self.clipped_steps / self.global_step,
                "train/gradient_clipped": float(gradient_norm > training.max_grad_norm),
                "train/tokens_seen": self.tokens_seen,
                "train/examples_seen": self.examples_seen,
                "train/active_tokens_per_step": active_tokens_int,
            })
            return metrics

    @torch.no_grad()
    def _evaluate(self, loader: SFTEvalDataLoader, *, max_steps: int, split_name: str) -> float:
        """Evaluate ordered batches, weighting cross-entropy by supervised tokens."""
        self._assert_update_boundary()
        was_training = self.model.training
        self.model.eval()
        loss_sum = 0.0
        active_tokens = 0
        total_batches = loader.batch_sampler.total_batches  # type: ignore[attr-defined]
        steps = min(max_steps, total_batches) if max_steps > 0 else total_batches
        rank, world_size = self.distributed.rank, self.distributed.world_size
        rank_steps = (steps - rank + world_size - 1) // world_size if rank < steps else 0
        try:
            if rank_steps:
                iterator = self._iterator(loader)
                for inputs, labels in islice(iterator, rank_steps):
                    inputs = inputs.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)
                    with torch.autocast(
                        self.device.type,
                        dtype=torch.bfloat16,
                        enabled=self.device.type == "cuda",
                    ):
                        logits = self.model(inputs)
                        loss = F.cross_entropy(
                            logits.flatten(0, 1),
                            labels.flatten(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    loss_sum += loss.item()
                    active_tokens += int((labels != -100).sum().item())
        finally:
            self.model.train(was_training)

        if self.distributed.enabled:
            reduced = self.distributed.all_reduce_sum(
                torch.tensor([loss_sum, float(active_tokens)], dtype=torch.float64, device=self.device)
            )
            loss_sum = reduced[0].item()
            active_tokens = int(round(reduced[1].item()))
        if not active_tokens:
            raise RuntimeError(f"SFT {split_name} loader did not produce any supervised tokens")
        value = loss_sum / active_tokens
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite SFT {split_name} loss at step {self.global_step}")
        return value

    def validate(self) -> float:
        value = self._evaluate(
            self.validation_loader,
            max_steps=self.config.evaluation.steps,
            split_name="validation",
        )
        self.validation_loss = value
        self.best_validation_loss = (
            min(self.best_validation_loss, value)
            if self.best_validation_loss is not None
            else value
        )
        self.last_validation_step = self.global_step
        self.writer.add_scalar("validation/loss", value, self.global_step)
        self.writer.flush()
        logger.info("step={}/{} validation_loss={:.6f}", self.global_step, self.total_steps, value)
        return value

    def test(self) -> float:
        value = self._evaluate(self.test_loader, max_steps=0, split_name="test")
        self.test_loss = value
        self.writer.add_scalar("test/loss", value, self.global_step)
        self.writer.flush()
        logger.info("step={}/{} test_loss={:.6f}", self.global_step, self.total_steps, value)
        return value

    def _append_result(self, checkpoint: Path) -> None:
        path = self.runs_csv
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
        row = dict(zip(fields, [
            self.config.name,
            self.config.train_dataset.path,
            format(self.train_loss, ".10g") if self.train_loss is not None else "",
            format(self.validation_loss, ".10g") if self.validation_loss is not None else "",
            format(self.test_loss, ".10g") if self.test_loss is not None else "",
            "components.sft_trainer.SFTTrainer",
            str(checkpoint),
            self.config.to_string(),
        ]))
        existing = path.exists() and path.stat().st_size > 0
        if existing:
            with path.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != fields:
                    raise ValueError(f"SFT run registry columns differ: {path}")
                config_strings = {row["config"], self.config.to_toml()}
                if any(
                    item["model_path"] == row["model_path"] and item["config"] in config_strings
                    for item in reader
                ):
                    return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if not existing:
                writer.writeheader()
            writer.writerow(row)
        logger.info("Recorded completed SFT run in {}", path)

    def train(self) -> None:
        """Run SFT to horizon or graceful stop; validate and optionally test on completion."""
        if self._running:
            raise RuntimeError("SFTTrainer.train() is already running")
        self._assert_update_boundary()
        self._running = True
        self.train_model.train()
        iterator = None
        started = None
        window_step = self.global_step
        window_tokens = self.tokens_seen

        def log_throughput() -> None:
            nonlocal started, window_step, window_tokens
            if started is None:
                return
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            if elapsed > 0:
                self.writer.add_scalar(
                    "train/tokens_per_second",
                    (self.tokens_seen - window_tokens) / elapsed,
                    self.global_step,
                )
            started = None
            window_step = self.global_step
            window_tokens = self.tokens_seen

        def sync_stop_requested() -> bool:
            if self.distributed.enabled:
                flag = self.distributed.all_reduce_max(
                    torch.tensor([int(self._stop_requested)], dtype=torch.int32, device=self.device)
                )
                self._stop_requested = bool(flag.item())
            return self._stop_requested

        profiler_active = False
        last_saved_step: int | None = None
        try:
            with self._stop_signals():
                if self.device.type == "cuda" and self.global_step < self.total_steps:
                    torch.cuda.synchronize(self.device)
                while self.global_step < self.total_steps:
                    if sync_stop_requested():
                        break
                    if started is None:
                        started = time.perf_counter()
                    if iterator is None:
                        iterator = self._train_iterator()
                    next_step = self.global_step + 1
                    if (
                        self._profile_window is not None
                        and not profiler_active
                        and next_step == self._profile_window[0]
                    ):
                        cuda_profiler_start(self.device)
                        profiler_active = True
                    metrics = self._update(iterator)
                    if (
                        profiler_active
                        and self._profile_window is not None
                        and self.global_step >= self._profile_window[1]
                    ):
                        cuda_profiler_stop(self.device)
                        profiler_active = False
                    if self.next_batch == 0:
                        iterator = None
                    if self.device.type == "cuda":
                        metrics["runtime/cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(
                            self.device
                        )
                    for name, value in metrics.items():
                        if math.isfinite(value):
                            self.writer.add_scalar(name, value, self.global_step)
                    logger.info(
                        "step={}/{} train_loss={:.6f} gradient_norm={:.6f} lr={:.6g}",
                        self.global_step,
                        self.total_steps,
                        self.train_loss,
                        metrics["train/gradient_norm"],
                        metrics["train/learning_rate"],
                    )
                    stop_now = sync_stop_requested()
                    validate = (
                        self.global_step % self.config.evaluation.interval_steps == 0
                        or self.global_step == self.total_steps
                    )
                    interval = self.config.checkpoint.interval_steps
                    periodic_checkpoint = bool(
                        interval
                        and self.global_step % interval == 0
                        and self.global_step < self.total_steps
                    )
                    if (
                        self.global_step - window_step >= self.config.logging.throughput_interval_steps
                        or validate
                        or periodic_checkpoint
                        or stop_now
                    ):
                        log_throughput()
                    if validate:
                        self.validate()
                        stop_now = sync_stop_requested()
                    if periodic_checkpoint and not stop_now:
                        self.save_checkpoint()
                        last_saved_step = self.global_step
                    if stop_now:
                        break
                log_throughput()
                if self.global_step == self.total_steps:
                    if self.validation_loss is None or self.last_validation_step != self.global_step:
                        self.validate()
                    if self.config.sft.evaluate_test:
                        self.test()
                    path = self.save_checkpoint()
                    if self.distributed.is_main:
                        self._append_result(path)
                    self.distributed.barrier()
                    logger.success(
                        "Completed SFT '{}' after {} optimizer steps",
                        self.config.name,
                        self.global_step,
                    )
                else:
                    if last_saved_step != self.global_step:
                        self.save_checkpoint()
                    logger.info(
                        "Stopped SFT '{}' at step {}; checkpoint can resume this run",
                        self.config.name,
                        self.global_step,
                    )
        except BaseException:
            logger.exception(
                "SFT '{}' failed at step {}; resume from a saved checkpoint",
                self.config.name,
                self.global_step,
            )
            raise
        finally:
            if profiler_active:
                cuda_profiler_stop(self.device)
                profiler_active = False
            self._running = False
            self._stop_requested = False
            self.writer.flush()

    def _local_rng_state(self) -> dict[str, Any]:
        if self.device.type == "cuda":
            cuda_rng = (
                [torch.cuda.get_rng_state(self.device)]
                if self.distributed.enabled
                else torch.cuda.get_rng_state_all()
            )
        else:
            cuda_rng = []
        return {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": cuda_rng,
            "train_loader": self.train_loader.generator.get_state(),
            "validation_loader": self.validation_loader.generator.get_state(),
            "test_loader": self.test_loader.generator.get_state(),
            "epoch_iterator": self._epoch_loader_rng,
        }

    @staticmethod
    def _validate_rng_entry(entry: Any, next_batch: int, expected_cuda: int) -> None:
        required_keys = {"python", "torch", "cuda", "train_loader", "validation_loader", "test_loader"}
        if not isinstance(entry, dict) or not required_keys <= entry.keys():
            raise ValueError("checkpoint RNG state is incomplete")
        probe = random.Random(0)
        probe.setstate(entry["python"])
        for name in ("torch", "train_loader", "validation_loader", "test_loader"):
            torch.Generator().set_state(entry[name])
        if entry.get("epoch_iterator") is not None:
            torch.Generator().set_state(entry["epoch_iterator"])
            if next_batch == 0:
                raise ValueError("checkpoint iterator state must belong to an in-progress epoch")
        if not isinstance(entry["cuda"], list) or len(entry["cuda"]) != expected_cuda:
            raise ValueError("checkpoint CUDA RNG device count differs")
        for value in entry["cuda"]:
            if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8 or value.ndim != 1:
                raise ValueError("checkpoint CUDA RNG state is invalid")

    def state_dict(self) -> dict[str, Any]:
        """Capture trainer state without Python instances or compiled wrappers."""
        self._assert_update_boundary()
        local_rng = self._local_rng_state()
        rng_state: dict[str, Any] = (
            {"ranks": self.distributed.all_gather_object(local_rng)}
            if self.distributed.enabled
            else local_rng
        )
        execution: dict[str, Any] = {
            "device_type": self.device.type,
            "torch_version": str(torch.__version__),
        }
        if self.distributed.enabled:
            execution["strategy"] = self.distributed.strategy
            execution["world_size"] = self.distributed.world_size
        return {
            "model": self.model.state_dict(),
            "model_training": self.model.training,
            "optimizers": {name: opt.state_dict() for name, opt in self.optimizer.optimizers.items()},
            "schedulers": {
                name: scheduler.state_dict() for name, scheduler in self.optimizer.schedulers.items()
            },
            "optimizer_parameter_names": optimizer_parameter_names(self.model, self.optimizer.optimizers),
            "training_signature": _training_signature(self.config),
            "dataset_identities": dict(self.dataset_identities),
            "execution": execution,
            "progress": {
                "global_step": self.global_step,
                "epoch": self.epoch,
                "next_batch": self.next_batch,
                "tokens_seen": self.tokens_seen,
                "examples_seen": self.examples_seen,
                "clipped_steps": self.clipped_steps,
                "train_loss": self.train_loss,
                "validation_loss": self.validation_loss,
                "best_validation_loss": self.best_validation_loss,
                "test_loss": self.test_loss,
                "last_validation_step": self.last_validation_step,
                "total_steps": self.total_steps,
                "optimizer_steps_per_epoch": self.optimizer_steps_per_epoch,
            },
            "rng": rng_state,
        }

    def _validate_state(self, state: dict[str, Any]) -> None:
        required = {
            "model",
            "model_training",
            "optimizers",
            "schedulers",
            "optimizer_parameter_names",
            "training_signature",
            "dataset_identities",
            "execution",
            "progress",
            "rng",
        }
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError("checkpoint trainer state is incomplete")
        if state["training_signature"] != _training_signature(self.config):
            raise ValueError("resume training settings differ from the checkpoint")
        if state["dataset_identities"] != self.dataset_identities:
            raise ValueError("resume SFT dataset identities differ from the checkpoint")

        saved_execution = state["execution"]
        if not isinstance(saved_execution, dict):
            raise ValueError("checkpoint execution metadata is invalid")
        normalized_execution = {
            **saved_execution,
            "strategy": saved_execution.get("strategy", "none"),
            "world_size": saved_execution.get("world_size", 1),
        }
        expected_execution = {
            "device_type": self.device.type,
            "torch_version": str(torch.__version__),
            "strategy": self.distributed.strategy,
            "world_size": self.distributed.world_size,
        }
        if normalized_execution != expected_execution:
            raise ValueError(
                "resume requires the same device type, PyTorch version and distributed topology"
            )

        expected_names = optimizer_parameter_names(self.model, self.optimizer.optimizers)
        if state["optimizer_parameter_names"] != expected_names:
            raise ValueError("resume optimizer parameter assignments differ from the checkpoint")
        if (
            set(state["optimizers"]) != set(self.optimizer.optimizers)
            or set(state["schedulers"]) != set(self.optimizer.schedulers)
        ):
            raise ValueError("checkpoint optimizer/scheduler state is incomplete")
        for name, optimizer in self.optimizer.optimizers.items():
            saved = state["optimizers"][name]
            if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict):
                raise ValueError(f"checkpoint optimizer state is invalid: {name}")
            groups = saved.get("param_groups", [])
            if len(groups) != len(optimizer.param_groups):
                raise ValueError(f"checkpoint optimizer groups differ: {name}")
            for previous, current in zip(groups, optimizer.param_groups):
                if len(previous.get("params", [])) != len(current["params"]):
                    raise ValueError(f"checkpoint optimizer groups differ: {name}")
                for index, parameter in zip(previous["params"], current["params"]):
                    for buffer_name in ("exp_avg", "exp_avg_sq", "momentum_buffer"):
                        buffer = saved["state"].get(index, {}).get(buffer_name)
                        if buffer is not None and (
                            not isinstance(buffer, torch.Tensor)
                            or buffer.shape != parameter.shape
                            or buffer.dtype != parameter.dtype
                        ):
                            raise ValueError(
                                f"checkpoint optimizer buffer differs: {name}.{buffer_name}"
                            )
            scheduler = state["schedulers"][name]
            if not isinstance(scheduler, dict) or type(scheduler.get("last_epoch")) is not int:
                raise ValueError(f"checkpoint scheduler state is invalid: {name}")

        model_state = self.model.state_dict()
        if set(state["model"]) != set(model_state):
            raise ValueError("checkpoint model parameters differ")
        for name, value in state["model"].items():
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != model_state[name].shape
                or value.dtype != model_state[name].dtype
            ):
                raise ValueError(f"checkpoint tensor shape/dtype differs for {name}")
        if type(state["model_training"]) is not bool:
            raise ValueError("checkpoint model training mode is invalid")

        progress = state["progress"]
        if not isinstance(progress, dict):
            raise ValueError("checkpoint progress is invalid")
        for name in ("global_step", "epoch", "next_batch", "tokens_seen", "examples_seen", "clipped_steps"):
            if type(progress.get(name)) is not int or progress[name] < 0:
                raise ValueError(f"invalid checkpoint progress: {name}")
        if (
            progress.get("total_steps") != self.total_steps
            or progress.get("optimizer_steps_per_epoch") != self.optimizer_steps_per_epoch
        ):
            raise ValueError("checkpoint training duration differs")
        if progress["global_step"] > self.total_steps or progress["epoch"] > self.config.training.epochs:
            raise ValueError("checkpoint progress exceeds the training duration")

        world_size = self.distributed.world_size
        if progress["next_batch"] > len(self.train_loader.dataset) // (
            self.config.training.batch_size * world_size
        ):
            raise ValueError("checkpoint data cursor exceeds the epoch")
        accumulation = self.config.training.grad_accum_steps
        if (
            progress["next_batch"] % accumulation
            or progress["next_batch"] >= self.optimizer_steps_per_epoch * accumulation
            or progress["global_step"]
            != progress["epoch"] * self.optimizer_steps_per_epoch + progress["next_batch"] // accumulation
            or progress["clipped_steps"] > progress["global_step"]
            or progress["examples_seen"]
            != progress["global_step"] * self.config.training.batch_size * world_size * accumulation
            or progress["tokens_seen"] < progress["global_step"]
        ):
            raise ValueError("checkpoint progress does not describe a completed update")
        if any(
            saved["last_epoch"] != progress["global_step"]
            for saved in state["schedulers"].values()
        ):
            raise ValueError("checkpoint schedulers do not match the completed step")
        validation_step = progress.get("last_validation_step", 0)
        if type(validation_step) is not int or not 0 <= validation_step <= progress["global_step"]:
            raise ValueError("invalid checkpoint last validation step")
        for name in ("train_loss", "validation_loss", "best_validation_loss", "test_loss"):
            if name not in progress or (
                progress[name] is not None
                and (type(progress[name]) not in (float, int) or not math.isfinite(progress[name]))
            ):
                raise ValueError(f"invalid checkpoint metric: {name}")
        if progress["global_step"] and progress["train_loss"] is None:
            raise ValueError("checkpoint is missing the completed update's loss")

        rng = state["rng"]
        if self.distributed.enabled:
            if (
                not isinstance(rng, dict)
                or not isinstance(rng.get("ranks"), list)
                or len(rng["ranks"]) != world_size
            ):
                raise ValueError("checkpoint distributed RNG state is incomplete")
            expected_cuda = 1 if self.device.type == "cuda" else 0
            for entry in rng["ranks"]:
                self._validate_rng_entry(entry, progress["next_batch"], expected_cuda)
        else:
            expected_cuda = torch.cuda.device_count() if self.device.type == "cuda" else 0
            self._validate_rng_entry(rng, progress["next_batch"], expected_cuda)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a run's trajectory after constructing its configured objects."""
        if self._running:
            raise RuntimeError("cannot load a checkpoint while training is running")
        self._validate_state(state)
        self.model.load_state_dict(state["model"], strict=True)
        for name, optimizer in self.optimizer.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
            self.optimizer.schedulers[name].load_state_dict(state["schedulers"][name])
        self.model.zero_grad(set_to_none=True)
        self.train_model.train(state["model_training"])
        for name in (
            "global_step",
            "epoch",
            "next_batch",
            "tokens_seen",
            "examples_seen",
            "clipped_steps",
            "train_loss",
            "validation_loss",
            "best_validation_loss",
            "test_loss",
        ):
            setattr(self, name, state["progress"][name])
        self.last_validation_step = state["progress"].get("last_validation_step", 0)

        rng = (
            state["rng"]["ranks"][self.distributed.rank]
            if self.distributed.enabled
            else state["rng"]
        )
        self._epoch_loader_rng = rng.get("epoch_iterator")
        self._at_update_boundary = True
        self._stop_requested = False
        self.train_loader.set_epoch(self.epoch, self.next_batch)
        if self.distributed.is_main:
            self.config.save(self.run_dir / "config.toml")
            self.writer.close()
            self.writer = SummaryWriter(
                log_dir=self.run_dir / "tensorboard",
                purge_step=self.global_step + 1,
                flush_secs=self.config.logging.tensorboard_flush_secs,
            )
        # Restore RNG last so construction and logging do not perturb continuation.
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if self.device.type == "cuda":
            if self.distributed.enabled:
                torch.cuda.set_rng_state(rng["cuda"][0], self.device)
            else:
                torch.cuda.set_rng_state_all(rng["cuda"])
        self.train_loader.generator.set_state(rng["train_loader"])
        self.validation_loader.generator.set_state(rng["validation_loader"])
        self.test_loader.generator.set_state(rng["test_loader"])

    def save_checkpoint(self) -> Path:
        self.writer.flush()
        if not self.distributed.enabled:
            return self.checkpoints.save(self)
        state = self.state_dict()
        path_str: str | None = None
        error: str | None = None
        saved_exception: BaseException | None = None
        if self.distributed.is_main:
            try:
                path_str = str(self.checkpoints.save(self, state=state))
            except BaseException as exc:
                saved_exception = exc
                error = f"{type(exc).__name__}: {exc}"
        path_str, error = self.distributed.broadcast_object((path_str, error), src=0)
        if error is not None:
            if saved_exception is not None:
                raise saved_exception
            raise RuntimeError(f"rank 0 failed to save checkpoint: {error}")
        assert path_str is not None
        return Path(path_str)

    def load_checkpoint(self, path: str | Path | None = None) -> None:
        self.checkpoints.load(self, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        overrides: Mapping[str, Any] | None = None,
    ) -> Self:
        payload = CheckpointManager.read(path)
        if not payload["full_state"]:
            raise ValueError(
                "resuming requires a full checkpoint saved with checkpoint.save_training_state=true"
            )
        config = ConfigSFT.from_toml(payload["config_toml"])
        if overrides:
            config = config.with_overrides(overrides)
        if payload["trainer_state"].get("training_signature") != _training_signature(config):
            raise ValueError("resume training settings differ from the checkpoint")
        trainer = cls(config, _defer_run_artifacts=True, _load_base_checkpoint=False)
        try:
            trainer.load_state_dict(payload["trainer_state"])
        except BaseException:
            trainer.close()
            raise
        trainer.source_checkpoint = str(Path(path).expanduser().resolve())
        logger.info("Resumed SFTTrainer '{}' at step {}", trainer.config.name, trainer.global_step)
        return trainer
