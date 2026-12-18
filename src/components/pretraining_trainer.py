"""Single-GPU and single-node DDP pretraining with complete state restoration."""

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
from torch.utils.checkpoint import checkpoint
from loguru import logger
from pydantic import BaseModel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from config import PretrainingConfig, TrainerConfig, configure_logging
from config.serialization import dump_toml
from model.model import build_intra_doc_mask, compute_doc_ids_and_positions

from .checkpoint import (
    CheckpointManager, matches_training_signature, optimizer_parameter_names, read_base_weights,
)
from .data import TokenBlockDataset, TrainDataLoader, ValidationDataLoader
from .diagnostics import (
    all_reduce_tensors_avg,
    compute_activation_and_sink_diagnostics,
    compute_consecutive_cosines,
    compute_directional_eos_metrics,
    compute_hessian_sharpness,
    compute_momentum_diagnostics,
    compute_update_diagnostics,
    gradient_group_name,
    norm_subgroup_name,
    optimizer_name_by_parameter,
)
from .generic_trainer import GenericTrainer
from .profiling import (
    cuda_profiler_start,
    cuda_profiler_stop,
    nvtx_enabled,
    nvtx_range,
    parse_profile_step_window,
)


LM_HEAD_LOSS_CHUNK_SIZE = 2048


def _chunk_ce_and_z_loss(
    hidden_chunk: torch.Tensor,
    weight: torch.Tensor,
    targets_chunk: torch.Tensor,
    z_loss_coefficient: float,
    has_target_masking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits = F.linear(hidden_chunk, weight, bias=None)
    if has_target_masking:
        ce_sum = F.cross_entropy(logits, targets_chunk, ignore_index=-100, reduction="sum")
        if z_loss_coefficient:
            active = (targets_chunk != -100).to(dtype=torch.float32)
            z_sum = (logits.float().logsumexp(dim=-1).square() * active).sum()
        else:
            z_sum = ce_sum.new_zeros(())
    else:
        ce_sum = F.cross_entropy(logits, targets_chunk, reduction="sum")
        if z_loss_coefficient:
            z_sum = logits.float().logsumexp(dim=-1).square().sum()
        else:
            z_sum = ce_sum.new_zeros(())
    return ce_sum, z_sum


def _chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_loss_coefficient: float = 0.0,
    has_target_masking: bool = False,
    chunk_size: int = LM_HEAD_LOSS_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat_hidden = hidden.reshape(-1, hidden.size(-1))
    flat_targets = targets.reshape(-1)
    num_tokens = flat_targets.numel()
    denom: int | torch.Tensor = (
        (flat_targets != -100).sum().clamp_min(1) if has_target_masking else num_tokens
    )
    if num_tokens <= chunk_size:
        ce_sum, z_sum = _chunk_ce_and_z_loss(
            flat_hidden, weight, flat_targets, z_loss_coefficient, has_target_masking,
        )
        return ce_sum / denom, z_sum / denom

    total_ce = flat_hidden.new_zeros((), dtype=torch.float32)
    total_z = flat_hidden.new_zeros((), dtype=torch.float32)
    use_ckpt = torch.is_grad_enabled()
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        h_chunk = flat_hidden[start:end]
        t_chunk = flat_targets[start:end]
        if use_ckpt:
            ce_sum, z_sum = checkpoint(
                _chunk_ce_and_z_loss,
                h_chunk,
                weight,
                t_chunk,
                z_loss_coefficient,
                has_target_masking,
                use_reentrant=False,
            )
        else:
            ce_sum, z_sum = _chunk_ce_and_z_loss(
                h_chunk, weight, t_chunk, z_loss_coefficient, has_target_masking,
            )
        total_ce = total_ce + ce_sum
        total_z = total_z + z_sum
    return total_ce / denom, total_z / denom


def _compute_loss_tensors(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    z_loss_coefficient: float,
    grad_accum_steps: int,
    has_target_masking: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    loss, z_loss = _chunked_linear_cross_entropy(
        hidden,
        weight,
        targets,
        z_loss_coefficient=z_loss_coefficient,
        has_target_masking=has_target_masking,
    )
    if z_loss_coefficient:
        objective = loss + z_loss_coefficient * z_loss
    else:
        objective = loss
    detached_objective = objective.detach()
    nonfinite = (~torch.isfinite(detached_objective)).to(dtype=torch.float64)
    return objective / grad_accum_steps, loss.detach(), detached_objective, z_loss.detach(), nonfinite


def _known_settings(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return {name: _known_settings(getattr(value, name)) for name in type(value).model_fields}
    if isinstance(value, list):
        return [_known_settings(item) for item in value]
    return value


def _training_signature(config: PretrainingConfig) -> dict[str, Any]:
    # Paths are checked through artifact identities, independently of mounts.
    # Runtime, logging, checkpoint retention and the label may change on resume.
    return {name: _known_settings(getattr(config, name))
            for name in ("model", "optimizer", "training", "evaluation")}


def _matches_training_signature(saved: Any, config: PretrainingConfig) -> bool:
    # Older refactor checkpoints duplicated the computed horizon in the config
    # signature. It remains checked independently through progress.total_steps.
    if isinstance(saved, dict):
        optimizer = saved.get("optimizer")
        if isinstance(optimizer, dict):
            updated_optimizer = dict(optimizer)
            if isinstance(optimizer.get("schedule"), dict):
                updated_optimizer["schedule"] = {
                    name: value
                    for name, value in optimizer["schedule"].items()
                    if name != "total_steps"
                }
            if isinstance(optimizer.get("adamw"), dict) and "decay_embeddings" not in optimizer["adamw"]:
                updated_optimizer["adamw"] = {
                    **optimizer["adamw"],
                    "decay_embeddings": False,
                }
            if isinstance(optimizer.get("muon"), dict) and "hyperball" in optimizer["muon"]:
                updated_optimizer["muon"] = {
                    name: value
                    for name, value in optimizer["muon"].items()
                    if name != "hyperball"
                }
            saved = {**saved, "optimizer": updated_optimizer}
    # Refactor checkpoints from older branches may have removed/added model fields.
    if isinstance(saved, dict) and isinstance(saved.get("model"), dict):
        model_patch = dict(saved["model"])
        model_patch.setdefault("num_kv_heads", 0)
        for legacy_key in (
            "canon_layers",
            "canon_kernel_size",
            "residual_kind",
            "attnres_blocks",
            "mhc_streams",
            "mhc_sinkhorn_iters",
        ):
            model_patch.pop(legacy_key, None)
        saved = {**saved, "model": model_patch}
    return matches_training_signature(saved, _training_signature(config))


def _dataset_identity(dataset: TokenBlockDataset) -> str:
    metadata = dataset.metadata
    tokenizer = metadata.get("tokenizer", {})
    if not isinstance(tokenizer.get("sha256"), str) or not tokenizer["sha256"]:
        raise ValueError("dataset metadata must contain a tokenizer SHA256")
    shards = []
    for shard in metadata["shards"]:
        if not isinstance(shard.get("sha256"), str) or not shard["sha256"]:
            raise ValueError("dataset metadata must contain a SHA256 for every shard")
        shards.append({"tokens": shard["tokens"], "sha256": shard["sha256"]})
    identity = {
        "storage": metadata["storage"], "token_count": dataset.total_tokens,
        "tokenizer_sha256": tokenizer["sha256"], "vocab_size": tokenizer.get("vocab_size"),
        "shards": shards, "fixed_evaluation_sample": metadata.get("fixed_evaluation_sample"),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


class PretrainingTrainer(GenericTrainer[PretrainingConfig]):
    """Own the components, training loop and mutable progress of one run."""

    def __init__(
        self, config: PretrainingConfig, *, _defer_run_artifacts: bool = False,
        _load_base_checkpoint: bool = True,
    ):
        self.config = PretrainingConfig.model_validate(
            config.to_dict(), context={"warn_unknown_config": False},
        )
        profile_window = parse_profile_step_window()
        # Initialize distributed context before loaders so epoch sharding and
        # the computed optimizer horizon agree across ranks.
        distributed = self._create_distributed(self.config.distributed)
        try:
            configure_logging(
                self.config.logging,
                rank=distributed.rank,
                world_size=distributed.world_size,
            )
            self.dataset_dir = Path(self.config.runtime.dataset_dir).expanduser().resolve()
            self.runs_csv = Path(self.config.runtime.runs_csv).expanduser().resolve()
            self.train_loader = TrainDataLoader(
                self.dataset_dir / self.config.train_dataset.path,
                self.config,
                rank=distributed.rank,
                world_size=distributed.world_size,
                compact=True,
            )
            self.validation_loader = ValidationDataLoader(
                self.dataset_dir / self.config.validation_dataset.path,
                self.config,
                rank=distributed.rank,
                world_size=distributed.world_size,
                compact=True,
            )
            for loader in (self.train_loader, self.validation_loader):
                vocabulary = loader.dataset.metadata.get("tokenizer", {}).get("vocab_size")
                if vocabulary != self.config.model.vocab_size:
                    raise ValueError("dataset tokenizer vocabulary must match model.vocab_size")
            train_tokenizer = self.train_loader.dataset.metadata["tokenizer"].get("sha256")
            validation_tokenizer = self.validation_loader.dataset.metadata["tokenizer"].get("sha256")
            if train_tokenizer != validation_tokenizer:
                raise ValueError("training and validation artifacts must use the same tokenizer")
            self.dataset_identities = {
                "train": _dataset_identity(self.train_loader.dataset),
                "validation": _dataset_identity(self.validation_loader.dataset),
            }
            special_ids = (
                self.train_loader.dataset.metadata.get("tokenizer", {}).get("special_token_ids") or {}
            )
            self.bos_id = int(special_ids.get("bos", 1))
            self.eos_id = int(special_ids.get("eos", 2))
            self.pad_id = int(special_ids.get("pad", 3))
            self._has_target_masking = bool(
                self.config.training.intra_doc_masking or self.config.training.ignore_pad_tokens
            )

            self.optimizer_steps_per_epoch = len(self.train_loader) // self.config.training.grad_accum_steps
            available = self.optimizer_steps_per_epoch * self.config.training.epochs
            self.total_steps = min(available, self.config.training.max_steps) if self.config.training.max_steps else available
            self.source_checkpoint, weights = read_base_weights(
                self.config.init.base_checkpoint if _load_base_checkpoint else "",
                self.config, allow_context_change=True,
            )
            super().__init__(
                self.config,
                total_steps=self.total_steps,
                seed=self.config.training.seed,
                distributed=distributed,
                initial_weights=weights,
                _defer_run_artifacts=_defer_run_artifacts,
            )
        except BaseException:
            distributed.destroy()
            raise
        self.global_step = 0
        self.epoch = 0
        self.next_batch = 0
        self.tokens_seen = 0
        self.clipped_steps = 0
        self.train_loss: float | None = None
        self.validation_loss: float | None = None
        self.best_validation_loss: float | None = None
        self.last_validation_step = 0
        self._at_update_boundary = True
        self._running = False
        self._stop_requested = False
        self._epoch_loader_rng: torch.Tensor | None = None
        self._nvtx = nvtx_enabled() and self.device.type == "cuda"
        self._profile_window = profile_window
        self._optimizer_by_param = optimizer_name_by_parameter(self.optimizer.optimizers)
        self._prev_step_cache: dict[str, Any] | None = None
        self._hessian_probe_batch: tuple[torch.Tensor, torch.Tensor] | None = None
        self._hessian_vecs: dict[str, list[torch.Tensor]] = {}
        self._activation_probe_batch: tuple[torch.Tensor, torch.Tensor] | None = None
        self._coord_init_hidden: list[torch.Tensor] | None = None
        self._coord_prev_hidden: list[torch.Tensor] | None = None
        self._pending_step_stats: list[tuple[int, torch.Tensor, dict[str, float], int]] = []
        self._flushed_step_metrics: list[tuple[int, dict[str, float]]] = []
        self._loss_fn = (
            torch.compile(
                _compute_loss_tensors,
                mode=self.config.runtime.compile_mode,
                dynamic=False,
            )
            if self.config.runtime.compile_model
            else _compute_loss_tensors
        )

        for name, value in self.config.to_dict().items():
            if name not in TrainerConfig.model_fields:
                logger.info("PretrainingTrainer config.{}: {}", name,
                            dump_toml({name: value}, compact=True))
        logger.info("Configured PretrainingTrainer '{}' for {} optimizer steps", self.config.name, self.total_steps)
        if self.config.training.intra_doc_masking or self.config.training.ignore_pad_tokens:
            logger.info(
                "Pretraining masking enabled (intra_doc_masking={}, ignore_pad_tokens={}, bos={}, eos={}, pad={})",
                self.config.training.intra_doc_masking,
                self.config.training.ignore_pad_tokens,
                self.bos_id,
                self.eos_id,
                self.pad_id,
            )

    def _assert_update_boundary(self) -> None:
        accumulation = self.config.training.grad_accum_steps
        if (not self._at_update_boundary
                or not 0 <= self.global_step <= self.total_steps
                or self.next_batch % accumulation
                or not 0 <= self.next_batch < self.optimizer_steps_per_epoch * accumulation
                or self.global_step != self.epoch * self.optimizer_steps_per_epoch + self.next_batch // accumulation
                or any(scheduler.last_epoch != self.global_step for scheduler in self.optimizer.schedulers.values())):
            raise RuntimeError("PretrainingTrainer requires a completed optimizer and scheduler update; restore a checkpoint after a failed update")

    @staticmethod
    def _iterator(loader, start_rng: torch.Tensor | None = None):
        """Advance the loader RNG once per logical iterator, even with persistent workers.

        Rebuilding an iterator uses its original worker seed without consuming
        the saved RNG stream again. Token-shard reads themselves are deterministic.
        """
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
        # Signal handlers can only be installed by the main thread. Wrappers
        # running training in a worker thread can call request_stop() instead.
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
        grad_names: list[str] = []
        grad_tensors: list[torch.Tensor] = []
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                grad_names.append(name)
                grad_tensors.append(parameter.grad.detach())
        parameters = [p.detach() for p in self.model.parameters()]
        grad_norms_t = list(torch._foreach_norm(grad_tensors)) if grad_tensors else []
        param_norms_t = list(torch._foreach_norm(parameters)) if parameters else []
        all_norms = torch.stack([*grad_norms_t, *param_norms_t]).tolist() if (grad_norms_t or param_norms_t) else []
        n_grads = len(grad_norms_t)
        grad_norms = all_norms[:n_grads]
        param_norms = all_norms[n_grads:]

        groups: dict[str, float] = {}
        for name, norm_val in zip(grad_names, grad_norms):
            group = gradient_group_name(name)
            squared = norm_val * norm_val
            groups[group] = groups.get(group, 0.0) + squared
            if group in {"attention_query", "attention_key", "attention_value"}:
                groups["attention_qkv"] = groups.get("attention_qkv", 0.0) + squared
            if group == "norms":
                subgroup = norm_subgroup_name(name)
                if subgroup is not None:
                    groups[subgroup] = groups.get(subgroup, 0.0) + squared
        values = {f"gradient_groups/{name}": math.sqrt(value) for name, value in groups.items()}
        total_param_norm = math.sqrt(sum(v * v for v in param_norms))
        emb_idx = next(i for i, p in enumerate(self.model.parameters()) if p is self.model.embeddings.weight)
        values["diagnostics/parameter_norm"] = total_param_norm
        values["diagnostics/parameter_rms"] = total_param_norm / math.sqrt(sum(p.numel() for p in parameters))
        values["diagnostics/embedding_norm"] = param_norms[emb_idx]
        return values

    def _prepare_model_inputs(
        self, inputs: torch.Tensor, *, training: bool, return_hidden: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        if not self.config.training.intra_doc_masking:
            return {"x": inputs, "return_hidden": True} if return_hidden else inputs
        doc_ids, position_ids = compute_doc_ids_and_positions(inputs, self.bos_id)
        use_flex = self.device.type == "cuda" and (not training or self.config.model.dropout == 0.0)
        block_mask, attn_mask = build_intra_doc_mask(doc_ids, use_flex=use_flex)
        model_in: dict[str, Any] = {
            "x": inputs,
            "position_ids": position_ids,
            "block_mask": block_mask,
            "attn_mask": attn_mask,
        }
        if return_hidden:
            model_in["return_hidden"] = True
        return model_in

    def _mask_targets(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if not self._has_target_masking:
            return targets
        ignore = torch.zeros_like(targets, dtype=torch.bool)
        if self.config.training.intra_doc_masking:
            # Keep predicting EOS supervised (targets == eos_id), but ignore the
            # cross-document transition after EOS (inputs == eos_id -> next BOS).
            ignore = ignore | (inputs == self.eos_id)
        if self.config.training.ignore_pad_tokens:
            ignore = ignore | (targets == self.pad_id) | (inputs == self.pad_id)
        return torch.where(ignore, -100, targets)

    def _objective_components(
        self, logits: torch.Tensor, targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        training = self.config.training
        flat_logits = logits.flatten(0, 1)
        flat_targets = targets.flatten()
        if self._has_target_masking:
            loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=-100)
            if training.z_loss_coefficient:
                active = flat_targets != -100
                z_loss = (
                    flat_logits.float().logsumexp(dim=-1).square()
                    * active.to(dtype=torch.float32)
                ).sum() / active.sum().clamp_min(1)
            else:
                z_loss = loss.new_zeros(())
        else:
            loss = F.cross_entropy(flat_logits, flat_targets)
            z_loss = (
                flat_logits.float().logsumexp(dim=-1).square().mean()
                if training.z_loss_coefficient
                else loss.new_zeros(())
            )
        objective = loss + training.z_loss_coefficient * z_loss
        return loss, z_loss, objective

    def compute_loss(
        self, hidden: torch.Tensor, *, targets: torch.Tensor, metrics: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Pretraining objective, scaled for this trainer's accumulation group."""
        training = self.config.training
        scaled_objective, loss, objective, z_loss, nonfinite = self._loss_fn(
            hidden,
            self.model.embeddings.weight,
            targets,
            training.z_loss_coefficient,
            training.grad_accum_steps,
            self._has_target_masking,
        )
        metrics["loss"] = loss.clone()
        metrics["objective"] = objective.clone()
        metrics["z_loss"] = z_loss.clone()
        metrics["nonfinite"] = nonfinite.clone()
        return scaled_objective

    def _is_scheduled_diag_step(self, step: int, interval: int) -> bool:
        return bool(interval > 0 and (step == 1 or step == self.total_steps or step % interval == 0))

    def _should_sync_step(
        self,
        step: int,
        *,
        run_diag: bool,
        run_eos: bool,
        run_hessian: bool = False,
        run_act: bool = False,
    ) -> bool:
        sync_interval = self.config.logging.sync_interval_steps
        validate_step = (
            step % self.config.evaluation.interval_steps == 0
            or step == self.total_steps
        )
        ckpt_interval = self.config.checkpoint.interval_steps
        checkpoint_step = bool(
            ckpt_interval and step % ckpt_interval == 0 and step < self.total_steps
        )
        throughput_interval = self.config.logging.throughput_interval_steps
        throughput_step = bool(throughput_interval and step % throughput_interval == 0)
        return bool(
            sync_interval <= 1
            or step == 1
            or step == self.total_steps
            or step % sync_interval == 0
            or run_diag
            or run_eos
            or run_hessian
            or run_act
            or validate_step
            or checkpoint_step
            or throughput_step
            or (not self.distributed.enabled and self._stop_requested)
        )

    def _flush_pending_step_stats(self) -> list[tuple[int, dict[str, float], float, float]]:
        """Resolve buffered GPU step stats in one batched collective and host transfer."""
        if not self._pending_step_stats:
            return []
        pending = self._pending_step_stats
        self._pending_step_stats = []
        stacked = torch.stack([entry[1] for entry in pending])  # [K, 5]
        if self.distributed.enabled:
            with nvtx_range("ddp_metrics_allreduce", enabled=self._nvtx):
                reduced_4 = self.distributed.all_reduce_sum(stacked[:, :4].contiguous())
            stacked = torch.cat([reduced_4, stacked[:, 4:5]], dim=1)
        with nvtx_range("step_stats_sync", enabled=self._nvtx):
            rows = stacked.tolist()

        training = self.config.training
        divisor = self.distributed.world_size if self.distributed.enabled else 1
        resolved: list[tuple[int, dict[str, float], float, float]] = []
        for (step, _tensor, lr_metrics, tokens_seen), row in zip(pending, rows):
            loss_sum = row[0] / divisor
            objective_sum = row[1] / divisor
            z_loss_sum = row[2] / divisor
            nonfinite = row[3]
            gradient_norm = row[4]
            if nonfinite > 0.0:
                raise FloatingPointError(f"non-finite training objective at step {step}")
            if not math.isfinite(gradient_norm):
                raise RuntimeError(
                    "The total norm of order 2.0 for gradients from `parameters` is "
                    "non-finite, so it cannot be clipped."
                )
            clipped = gradient_norm > training.max_grad_norm
            self.clipped_steps += int(clipped)
            self.train_loss = loss_sum / training.grad_accum_steps
            step_metrics = dict(lr_metrics)
            step_metrics.update({
                "train/loss": self.train_loss,
                "train/objective": objective_sum / training.grad_accum_steps,
                "train/z_loss": z_loss_sum / training.grad_accum_steps,
                "train/z_loss_contribution": training.z_loss_coefficient * z_loss_sum / training.grad_accum_steps,
                "train/gradient_norm": gradient_norm,
                "train/clip_fraction": self.clipped_steps / step,
                "train/gradient_clipped": float(clipped),
                "train/tokens_seen": tokens_seen,
            })
            resolved.append((step, step_metrics, objective_sum, gradient_norm))
        return resolved

    def _unpack_batch(
        self, batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(batch, torch.Tensor):
            tokens = batch.to(self.device, non_blocking=True).to(dtype=torch.long)
            return tokens[:, :-1], tokens[:, 1:]
        inputs, targets = batch
        return (
            inputs.to(self.device, non_blocking=True),
            targets.to(self.device, non_blocking=True),
        )

    def _sample_probe_batch(
        self, batch_size: int, *, rank_offset: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dataset = self.train_loader.dataset
        n_blocks = len(dataset)
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        for index in range(batch_size):
            item = dataset[(rank_offset + index) % n_blocks]
            if isinstance(item, torch.Tensor):
                item_long = item.to(torch.long)
                x, y = item_long[:-1], item_long[1:]
            else:
                x, y = item
            xs.append(x)
            ys.append(y)
        return torch.stack(xs).to(self.device), torch.stack(ys).to(self.device)

    def _get_hessian_probe_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._hessian_probe_batch is None:
            batch_size = self.config.logging.hessian_probe_batch_size
            self._hessian_probe_batch = self._sample_probe_batch(
                batch_size, rank_offset=self.distributed.rank * batch_size,
            )
        return self._hessian_probe_batch

    def _get_activation_probe_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._activation_probe_batch is None:
            self._activation_probe_batch = self._sample_probe_batch(
                self.config.logging.activation_probe_batch_size, rank_offset=0,
            )
        return self._activation_probe_batch

    def _evaluate_eager_batch_objective_and_grads(
        self,
        stashed_batches: list[tuple[torch.Tensor, torch.Tensor]],
        *,
        use_autograd_grad: bool,
    ) -> tuple[float, dict[str, torch.Tensor]]:
        """Evaluate eager objective and averaged gradients on the exact stashed step batches."""
        trainable_named = [
            (name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad
        ]
        trainable_params = [parameter for _, parameter in trainable_named]
        training = self.config.training
        grad_accum = training.grad_accum_steps
        was_training = self.model.training
        self.model.eval()
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=self.device)
        try:
            if use_autograd_grad:
                accum_grads = [torch.zeros_like(parameter) for parameter in trainable_params]
                for inputs, targets in stashed_batches:
                    inputs_dev = inputs.to(self.device, non_blocking=True)
                    targets_dev = self._mask_targets(inputs_dev, targets.to(self.device, non_blocking=True))
                    model_in = self._prepare_model_inputs(inputs_dev, training=False)
                    with torch.autocast(
                        self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda",
                    ):
                        logits = self.model(**model_in) if isinstance(model_in, Mapping) else self.model(model_in)
                        _, _, objective = self._objective_components(logits, targets_dev)
                    loss_sum_t = loss_sum_t + objective.detach().to(dtype=torch.float64)
                    grads_mb = torch.autograd.grad(
                        objective / grad_accum, trainable_params, allow_unused=True,
                    )
                    for acc, grad in zip(accum_grads, grads_mb):
                        if grad is not None:
                            acc.add_(grad.detach())
                if self.distributed.enabled:
                    loss_sum_t = self.distributed.all_reduce_sum(loss_sum_t)
                all_reduce_tensors_avg(accum_grads, self.distributed)
                avg_loss = float(loss_sum_t.item()) / (grad_accum * self.distributed.world_size)
                return avg_loss, {name: grad for (name, _), grad in zip(trainable_named, accum_grads)}

            self.model.zero_grad(set_to_none=True)
            ddp_no_sync = (
                self.ddp_model.no_sync()
                if isinstance(self.ddp_model, DistributedDataParallel)
                else nullcontext()
            )
            with ddp_no_sync:
                for inputs, targets in stashed_batches:
                    inputs_dev = inputs.to(self.device, non_blocking=True)
                    targets_dev = self._mask_targets(inputs_dev, targets.to(self.device, non_blocking=True))
                    model_in = self._prepare_model_inputs(inputs_dev, training=False)
                    with torch.autocast(
                        self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda",
                    ):
                        logits = self.model(**model_in) if isinstance(model_in, Mapping) else self.model(model_in)
                        _, _, objective = self._objective_components(logits, targets_dev)
                    loss_sum_t = loss_sum_t + objective.detach().to(dtype=torch.float64)
                    (objective / grad_accum).backward()
            if self.distributed.enabled:
                loss_sum_t = self.distributed.all_reduce_sum(loss_sum_t)
            grads = [
                (parameter.grad.detach() if parameter.grad is not None else torch.zeros_like(parameter))
                for parameter in trainable_params
            ]
            all_reduce_tensors_avg(grads, self.distributed)
            avg_loss = float(loss_sum_t.item()) / (grad_accum * self.distributed.world_size)
            return avg_loss, {name: grad for (name, _), grad in zip(trainable_named, grads)}
        finally:
            self.model.train(was_training)

    def _update(self, iterator) -> dict[str, float]:
        """Consume one complete accumulation group and commit its progress."""
        self._at_update_boundary = False
        with nvtx_range("train_step", enabled=self._nvtx):
            self.model.zero_grad(set_to_none=True)
            training = self.config.training
            logging_cfg = self.config.logging
            next_step = self.global_step + 1
            run_diag = self._is_scheduled_diag_step(next_step, logging_cfg.diagnostics_interval)
            run_eos = self._is_scheduled_diag_step(next_step, logging_cfg.eos_probe_interval)
            run_hessian = self._is_scheduled_diag_step(next_step, logging_cfg.hessian_probe_interval)
            run_act = bool(
                logging_cfg.activation_probe_interval > 0
                and (
                    next_step in (1, 2, 10)
                    or next_step == self.total_steps
                    or next_step % logging_cfg.activation_probe_interval == 0
                )
            )
            need_next_prev = (
                next_step < self.total_steps
                and self._is_scheduled_diag_step(next_step + 1, logging_cfg.diagnostics_interval)
            )
            need_deltas = self.distributed.is_main and (run_diag or run_eos or need_next_prev)

            loss_tensors: list[torch.Tensor] = []
            objective_tensors: list[torch.Tensor] = []
            z_loss_tensors: list[torch.Tensor] = []
            nonfinite_tensors: list[torch.Tensor] = []
            stashed_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
            tokens = 0
            for microbatch in range(training.grad_accum_steps):
                with nvtx_range("data_h2d", enabled=self._nvtx):
                    inputs, targets = self._unpack_batch(next(iterator))
                if run_eos:
                    if training.grad_accum_steps == 1:
                        stashed_batches.append((inputs, targets))
                    else:
                        stashed_batches.append((inputs.detach().cpu(), targets.detach().cpu()))
                loss_metrics: dict[str, torch.Tensor] = {}
                model_in = self._prepare_model_inputs(inputs, training=True, return_hidden=True)
                masked_targets = self._mask_targets(inputs, targets)
                with nvtx_range("forward_backward", enabled=self._nvtx):
                    self.forward_backward(
                        model_in, self.compute_loss,
                        loss_kwargs={"targets": masked_targets, "metrics": loss_metrics},
                        sync_gradients=microbatch == training.grad_accum_steps - 1,
                    )
                loss_tensors.append(loss_metrics["loss"])
                objective_tensors.append(loss_metrics["objective"])
                z_loss_tensors.append(loss_metrics["z_loss"])
                nonfinite_tensors.append(loss_metrics["nonfinite"])
                tokens += targets.numel()
                if (
                    self.config.runtime.compile_model
                    and self.config.runtime.compile_mode in {"reduce-overhead", "max-autotune"}
                    and training.grad_accum_steps > 1
                    and microbatch == 0
                    and not self.distributed.enabled
                ):
                    # Compiled backward can return gradients backed by CUDA-graph
                    # storage. Own the accumulation buffers before the next replay.
                    for parameter in self.model.parameters():
                        if parameter.grad is not None:
                            parameter.grad = parameter.grad.clone()

            step_stats_5 = torch.stack([
                torch.stack(loss_tensors).to(dtype=torch.float64).sum(),
                torch.stack(objective_tensors).to(dtype=torch.float64).sum(),
                torch.stack(z_loss_tensors).to(dtype=torch.float64).sum(),
                torch.stack(nonfinite_tensors).to(dtype=torch.float64).sum(),
                torch.zeros((), dtype=torch.float64, device=self.device),
            ])
            tokens_global = tokens * (self.distributed.world_size if self.distributed.enabled else 1)

            metrics = self._diagnostics() if (self.distributed.is_main and run_diag) else {}
            with nvtx_range("grad_clip", enabled=self._nvtx):
                gradient_norm_t = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), training.max_grad_norm, error_if_nonfinite=False,
                )
            step_stats_5 = torch.cat([
                step_stats_5[:4],
                gradient_norm_t.detach().to(device=self.device, dtype=torch.float64).reshape(1),
            ])

            lr_metrics: dict[str, float] = {}
            for name, optimizer in self.optimizer.optimizers.items():
                for index, group in enumerate(optimizer.param_groups):
                    lr_metrics[f"learning_rates/{name}/group_{index}"] = group["lr"]
            lr_metrics["train/learning_rate"] = self.optimizer.optimizers["adamw"].param_groups[0]["lr"]
            lr_metrics["train/norm_learning_rate"] = self.optimizer.optimizers["adamw"].param_groups[2]["lr"]
            if "muon" in self.optimizer.optimizers:
                lr_metrics["train/muon_learning_rate"] = self.optimizer.optimizers["muon"].param_groups[0]["lr"]

            self._pending_step_stats.append(
                (next_step, step_stats_5, lr_metrics, self.tokens_seen + tokens_global)
            )
            sync_now = self._should_sync_step(
                next_step,
                run_diag=run_diag,
                run_eos=run_eos,
                run_hessian=run_hessian,
                run_act=run_act,
            )
            objective_sum = 0.0
            gradient_norm = 0.0
            unclip_scale = 1.0
            if sync_now:
                resolved = self._flush_pending_step_stats()
                for past_step, past_metrics, _past_obj, _past_gn in resolved[:-1]:
                    self._flushed_step_metrics.append((past_step, past_metrics))
                _curr_step, curr_metrics, objective_sum, gradient_norm = resolved[-1]
                metrics.update(curr_metrics)
                unclip_scale = (
                    (gradient_norm + 1e-6) / training.max_grad_norm
                    if gradient_norm > training.max_grad_norm
                    else 1.0
                )

            before_params = (
                {
                    name: parameter.detach().clone()
                    for name, parameter in self.model.named_parameters()
                    if parameter.requires_grad
                }
                if need_deltas
                else None
            )
            loss_before_eos = 0.0
            g_before_eos: dict[str, torch.Tensor] | None = None
            if run_eos and self.config.model.dropout > 0.0:
                with nvtx_range("eos_probe_before", enabled=self._nvtx):
                    loss_before_eos, g_before_raw = self._evaluate_eager_batch_objective_and_grads(
                        stashed_batches, use_autograd_grad=True,
                    )
                    if self.distributed.is_main:
                        g_before_eos = g_before_raw
                    del g_before_raw

            with nvtx_range("optimizer_step", enabled=self._nvtx):
                self.optimizer.step_optimizer(nvtx=self._nvtx)

            trainable_named = (
                [
                    (name, parameter)
                    for name, parameter in self.model.named_parameters()
                    if parameter.requires_grad
                ]
                if (need_deltas or run_eos)
                else []
            )
            deltas = (
                {name: parameter.detach() - before_params[name] for name, parameter in trainable_named}
                if before_params is not None
                else None
            )
            if self.distributed.is_main and run_diag:
                assert before_params is not None and deltas is not None
                with nvtx_range("diagnostics_update", enabled=self._nvtx):
                    metrics.update(compute_update_diagnostics(
                        trainable_named,
                        before_params=before_params,
                        deltas=deltas,
                        optimizer_by_param=self._optimizer_by_param,
                        unclip_scale=unclip_scale,
                    ))
                    metrics.update(compute_momentum_diagnostics(
                        self.model, self.optimizer.optimizers, self._optimizer_by_param,
                    ))
                    if self._prev_step_cache is not None and self._prev_step_cache["step"] == next_step - 1:
                        curr_grads = {
                            name: parameter.grad.detach()
                            for name, parameter in trainable_named
                            if parameter.grad is not None
                        }
                        metrics.update(compute_consecutive_cosines(
                            self._prev_step_cache["grads"],
                            curr_grads,
                            self._prev_step_cache["updates"],
                            deltas,
                            self._optimizer_by_param,
                            trainable_named,
                        ))
            if self.distributed.is_main and need_next_prev:
                assert deltas is not None
                cache_dtype = torch.bfloat16 if self.device.type == "cuda" else None
                self._prev_step_cache = {
                    "step": next_step,
                    "grads": {
                        name: (
                            parameter.grad.detach().to(dtype=cache_dtype)
                            if cache_dtype is not None
                            else parameter.grad.detach().clone()
                        )
                        for name, parameter in trainable_named
                        if parameter.grad is not None
                    },
                    "updates": (
                        {name: delta.to(dtype=cache_dtype) for name, delta in deltas.items()}
                        if cache_dtype is not None
                        else deltas
                    ),
                }
            else:
                self._prev_step_cache = None

            del before_params

            if run_eos:
                with nvtx_range("eos_probe", enabled=self._nvtx):
                    if self.config.model.dropout > 0.0:
                        loss_before = loss_before_eos
                        g_before = g_before_eos
                    else:
                        loss_before = objective_sum / training.grad_accum_steps
                        g_before = (
                            {
                                name: parameter.grad.detach().clone().mul_(unclip_scale)
                                for name, parameter in trainable_named
                                if parameter.grad is not None
                            }
                            if self.distributed.is_main
                            else None
                        )
                    loss_after, g_after = self._evaluate_eager_batch_objective_and_grads(
                        stashed_batches,
                        use_autograd_grad=isinstance(self.ddp_model, DistributedDataParallel),
                    )
                    if self.distributed.is_main:
                        assert g_before is not None and deltas is not None
                        metrics.update(compute_directional_eos_metrics(
                            loss_before=loss_before,
                            loss_after=loss_after,
                            g_before=g_before,
                            g_after=g_after,
                            deltas=deltas,
                            optimizer_by_param=self._optimizer_by_param,
                            named_parameters=trainable_named,
                        ))
                    del g_before, g_after
            del deltas, stashed_batches, g_before_eos

            self.model.zero_grad(set_to_none=True)
            if run_hessian:
                with nvtx_range("hessian_probe", enabled=self._nvtx):
                    hessian_metrics = compute_hessian_sharpness(
                        self.model,
                        self.optimizer.optimizers,
                        self._optimizer_by_param,
                        self._get_hessian_probe_batch(),
                        distributed=self.distributed,
                        power_iters=logging_cfg.hessian_power_iters,
                        seed=training.seed,
                        warm_vecs=self._hessian_vecs,
                        z_loss_coefficient=training.z_loss_coefficient,
                    )
                    if self.distributed.is_main:
                        metrics.update(hessian_metrics)

            if self.distributed.is_main and run_act:
                with nvtx_range("activation_probe", enabled=self._nvtx):
                    act_metrics, act_hidden = compute_activation_and_sink_diagnostics(
                        self.model,
                        self._get_activation_probe_batch(),
                        prev_hidden=self._coord_prev_hidden,
                        init_hidden=self._coord_init_hidden,
                    )
                    metrics.update(act_metrics)
                    if self._coord_init_hidden is None and act_hidden:
                        self._coord_init_hidden = act_hidden
                    self._coord_prev_hidden = act_hidden

            with nvtx_range("schedule_step", enabled=self._nvtx):
                self.optimizer.step_schedule()
            self.global_step = next_step
            self.next_batch += training.grad_accum_steps
            self.tokens_seen += tokens_global
            if self.next_batch == self.optimizer_steps_per_epoch * training.grad_accum_steps:
                self.epoch += 1
                self.next_batch = 0
                self._epoch_loader_rng = None
            self._at_update_boundary = True
            return metrics

    @torch.no_grad()
    def validate(self) -> float:
        """Evaluate ordered batches, weighting cross-entropy by target tokens."""
        self._assert_update_boundary()
        was_training = self.model.training
        self.model.eval()
        loss_sum_t = torch.zeros((), dtype=torch.float64, device=self.device)
        tokens = 0
        steps = self.config.evaluation.steps
        rank, world_size = self.distributed.rank, self.distributed.world_size
        rank_steps = (steps - rank + world_size - 1) // world_size if rank < steps else 0
        try:
            if rank_steps:
                iterator = self._iterator(self.validation_loader)
                for batch in islice(iterator, rank_steps):
                    inputs, targets = self._unpack_batch(batch)
                    targets = self._mask_targets(inputs, targets)
                    model_in = self._prepare_model_inputs(inputs, training=False, return_hidden=True)
                    # Eager evaluation handles the partial final batch without a
                    # second compiled graph or disturbing training CUDA graphs.
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        hidden = self.model(**model_in) if isinstance(model_in, Mapping) else self.model(model_in)
                        batch_loss, _ = _chunked_linear_cross_entropy(
                            hidden,
                            self.model.embeddings.weight,
                            targets,
                            has_target_masking=self._has_target_masking,
                        )
                    if self._has_target_masking:
                        active_tokens = int((targets != -100).sum().item())
                        if active_tokens:
                            loss_sum_t = loss_sum_t + batch_loss.detach().to(dtype=torch.float64) * active_tokens
                            tokens += active_tokens
                    else:
                        loss_sum_t = loss_sum_t + batch_loss.detach().to(dtype=torch.float64) * targets.numel()
                        tokens += targets.numel()
        finally:
            self.model.train(was_training)
        loss_sum = float(loss_sum_t.item())
        if self.distributed.enabled:
            reduced = self.distributed.all_reduce_sum(
                torch.tensor([loss_sum, float(tokens)], dtype=torch.float64, device=self.device)
            )
            loss_sum = reduced[0].item()
            tokens = int(round(reduced[1].item()))
        if not tokens:
            raise RuntimeError("validation loader did not produce any tokens")
        value = loss_sum / tokens
        if not math.isfinite(value):
            raise FloatingPointError(f"non-finite validation loss at step {self.global_step}")
        self.validation_loss = value
        self.best_validation_loss = min(self.best_validation_loss, value) if self.best_validation_loss is not None else value
        self.last_validation_step = self.global_step
        self.writer.add_scalar("validation/loss", value, self.global_step)
        self.writer.flush()
        logger.info("step={}/{} validation_loss={:.6f}", self.global_step, self.total_steps, value)
        return value

    def _append_result(self, checkpoint: Path) -> None:
        # Retain the historical registry columns. dataset_variant now holds
        # the explicit training artifact path; config contains single-line TOML.
        path = self.runs_csv
        fields = ["experiment_name", "dataset_variant", "train_loss", "validation_loss", "train_script", "model_path", "config"]
        row = dict(zip(fields, [self.config.name, self.config.train_dataset.path, format(self.train_loss, ".10g"),
                               format(self.validation_loss, ".10g"), "components.pretraining_trainer.PretrainingTrainer",
                               str(checkpoint), self.config.to_string()]))
        existing = path.exists() and path.stat().st_size > 0
        if existing:
            with path.open(encoding="utf-8", newline="") as file:
                reader = csv.DictReader(file)
                if reader.fieldnames != fields:
                    raise ValueError(f"run registry columns differ: {path}")
                # Avoid appending a duplicate when completing a run whose row
                # was written before compact config strings were introduced.
                config_strings = {row["config"], self.config.to_toml()}
                if any(item["model_path"] == row["model_path"] and item["config"] in config_strings for item in reader):
                    return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if not existing:
                writer.writeheader()
            writer.writerow(row)
        logger.info("Recorded completed run in {}", path)

    def train(self) -> None:
        """Run to the configured horizon, or save and return on request_stop().

        SIGINT/SIGTERM request a graceful stop when running in the main thread.
        Failed/incomplete updates cannot be saved or continued without restoring.
        The writer stays open until close(), allowing validation and inspection.
        """
        if self._running:
            raise RuntimeError("PretrainingTrainer.train() is already running")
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
            # Drain queued optimizer work only at measurement boundaries.
            # Allocator statistics themselves do not require synchronization.
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed = time.perf_counter() - started
            self.writer.add_scalar("train/tokens_per_second",
                                   (self.tokens_seen - window_tokens) / elapsed, self.global_step)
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
                    # Exclude component setup or checkpoint restoration from timing.
                    torch.cuda.synchronize(self.device)
                if self.global_step < self.total_steps and sync_stop_requested():
                    pass
                else:
                    while self.global_step < self.total_steps:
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
                        if self._flushed_step_metrics:
                            for past_step, past_metrics in self._flushed_step_metrics:
                                for name, value in past_metrics.items():
                                    if math.isfinite(value):
                                        self.writer.add_scalar(name, value, past_step)
                            self._flushed_step_metrics.clear()
                        synced_this_step = "train/gradient_norm" in metrics
                        if metrics:
                            if self.device.type == "cuda":
                                metrics["runtime/cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
                            for name, value in metrics.items():
                                if math.isfinite(value):
                                    self.writer.add_scalar(name, value, self.global_step)
                            if synced_this_step and "train/learning_rate" in metrics:
                                logger.info("step={}/{} train_loss={:.6f} gradient_norm={:.6f} lr={:.6g}",
                                            self.global_step, self.total_steps, self.train_loss,
                                            metrics["train/gradient_norm"], metrics["train/learning_rate"])
                        stop_now = (
                            sync_stop_requested()
                            if (synced_this_step or not self.distributed.enabled)
                            else False
                        )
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
                            if self._pending_step_stats:
                                for past_step, past_metrics, _, _ in self._flush_pending_step_stats():
                                    for name, value in past_metrics.items():
                                        if math.isfinite(value):
                                            self.writer.add_scalar(name, value, past_step)
                            break
                # A stop may arrive between updates rather than during one.
                log_throughput()
                if self.global_step == self.total_steps:
                    if self.validation_loss is None or self.last_validation_step != self.global_step:
                        self.validate()
                    path = self.save_checkpoint()
                    if self.distributed.is_main:
                        self._append_result(path)
                    self.distributed.barrier()
                    logger.success("Completed '{}' after {} optimizer steps", self.config.name, self.global_step)
                else:
                    if last_saved_step != self.global_step:
                        self.save_checkpoint()
                    logger.info("Stopped '{}' at step {}; the checkpoint can resume this run", self.config.name, self.global_step)
        except BaseException:
            logger.exception("Training '{}' failed at step {}; resume from a saved checkpoint", self.config.name, self.global_step)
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
            "epoch_iterator": self._epoch_loader_rng,
        }

    @staticmethod
    def _validate_rng_entry(entry: Any, next_batch: int, expected_cuda: int) -> None:
        if not isinstance(entry, dict) or not {"python", "torch", "cuda", "train_loader", "validation_loader"} <= entry.keys():
            raise ValueError("checkpoint RNG state is incomplete")
        probe = random.Random(0)
        probe.setstate(entry["python"])
        for name in ("torch", "train_loader", "validation_loader"):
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
        """Capture only state, never Python instances or a compiled model."""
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
            "schedulers": {name: scheduler.state_dict() for name, scheduler in self.optimizer.schedulers.items()},
            "optimizer_parameter_names": optimizer_parameter_names(self.model, self.optimizer.optimizers),
            "training_signature": _training_signature(self.config),
            "dataset_identities": dict(self.dataset_identities),
            "execution": execution,
            "progress": {
                "global_step": self.global_step, "epoch": self.epoch, "next_batch": self.next_batch,
                "tokens_seen": self.tokens_seen, "clipped_steps": self.clipped_steps,
                "train_loss": self.train_loss, "validation_loss": self.validation_loss,
                "best_validation_loss": self.best_validation_loss,
                "last_validation_step": self.last_validation_step,
                "total_steps": self.total_steps, "optimizer_steps_per_epoch": self.optimizer_steps_per_epoch,
            },
            "rng": rng_state,
        }

    def _validate_state(self, state: dict[str, Any]) -> None:
        required = {
            "model", "model_training", "optimizers", "schedulers", "optimizer_parameter_names",
            "training_signature", "dataset_identities", "execution", "progress", "rng",
        }
        if not isinstance(state, dict) or not required <= state.keys():
            raise ValueError("checkpoint trainer state is incomplete")
        if not _matches_training_signature(state["training_signature"], self.config):
            raise ValueError("resume training settings differ from the checkpoint")
        if state["dataset_identities"] != self.dataset_identities:
            raise ValueError("resume dataset identities differ from the checkpoint")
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
            raise ValueError("resume requires the same device type, PyTorch version and distributed topology")
        expected_names = optimizer_parameter_names(self.model, self.optimizer.optimizers)
        if state["optimizer_parameter_names"] != expected_names:
            raise ValueError("resume optimizer parameter assignments differ from the checkpoint")
        if set(state["optimizers"]) != set(self.optimizer.optimizers) or set(state["schedulers"]) != set(self.optimizer.schedulers):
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
                        if buffer is not None and (not isinstance(buffer, torch.Tensor)
                                or buffer.shape != parameter.shape or buffer.dtype != parameter.dtype):
                            raise ValueError(f"checkpoint optimizer buffer differs: {name}.{buffer_name}")
            scheduler = state["schedulers"][name]
            if not isinstance(scheduler, dict) or type(scheduler.get("last_epoch")) is not int:
                raise ValueError(f"checkpoint scheduler state is invalid: {name}")
        model_state = self.model.state_dict()
        if set(state["model"]) != set(model_state):
            raise ValueError("checkpoint model parameters differ")
        for name, value in state["model"].items():
            if not isinstance(value, torch.Tensor) or value.shape != model_state[name].shape or value.dtype != model_state[name].dtype:
                raise ValueError(f"checkpoint tensor shape/dtype differs for {name}")
        if type(state["model_training"]) is not bool:
            raise ValueError("checkpoint model training mode is invalid")

        progress = state["progress"]
        if not isinstance(progress, dict):
            raise ValueError("checkpoint progress is invalid")
        for name in ("global_step", "epoch", "next_batch", "tokens_seen", "clipped_steps"):
            if type(progress.get(name)) is not int or progress[name] < 0:
                raise ValueError(f"invalid checkpoint progress: {name}")
        if progress.get("total_steps") != self.total_steps or progress.get("optimizer_steps_per_epoch") != self.optimizer_steps_per_epoch:
            raise ValueError("checkpoint training duration differs")
        if progress["global_step"] > self.total_steps or progress["epoch"] > self.config.training.epochs:
            raise ValueError("checkpoint progress exceeds the training duration")
        world_size = self.distributed.world_size
        if progress["next_batch"] > len(self.train_loader.dataset) // (self.config.training.batch_size * world_size):
            raise ValueError("checkpoint data cursor exceeds the epoch")
        accumulation = self.config.training.grad_accum_steps
        if (progress["next_batch"] % accumulation
                or progress["next_batch"] >= self.optimizer_steps_per_epoch * accumulation
                or progress["global_step"] != progress["epoch"] * self.optimizer_steps_per_epoch + progress["next_batch"] // accumulation
                or progress["clipped_steps"] > progress["global_step"]
                or progress["tokens_seen"] != progress["global_step"] * self.config.training.batch_size * world_size * self.config.model.seq_len * accumulation):
            raise ValueError("checkpoint progress does not describe a completed update")
        if any(saved["last_epoch"] != progress["global_step"] for saved in state["schedulers"].values()):
            raise ValueError("checkpoint schedulers do not match the completed step")
        validation_step = progress.get("last_validation_step", 0)
        if type(validation_step) is not int or not 0 <= validation_step <= progress["global_step"]:
            raise ValueError("invalid checkpoint last validation step")
        for name in ("train_loss", "validation_loss", "best_validation_loss"):
            if name not in progress or (progress[name] is not None and
                    (type(progress[name]) not in (float, int) or not math.isfinite(progress[name]))):
                raise ValueError(f"invalid checkpoint metric: {name}")
        if progress["global_step"] and progress["train_loss"] is None:
            raise ValueError("checkpoint is missing the completed update's loss")
        rng = state["rng"]
        if self.distributed.enabled:
            if not isinstance(rng, dict) or not isinstance(rng.get("ranks"), list) or len(rng["ranks"]) != world_size:
                raise ValueError("checkpoint distributed RNG state is incomplete")
            expected_cuda = 1 if self.device.type == "cuda" else 0
            for entry in rng["ranks"]:
                self._validate_rng_entry(entry, progress["next_batch"], expected_cuda)
        else:
            expected_cuda = torch.cuda.device_count() if self.device.type == "cuda" else 0
            self._validate_rng_entry(rng, progress["next_batch"], expected_cuda)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore a run's trajectory, after constructing its configured objects."""
        if self._running:
            raise RuntimeError("cannot load a checkpoint while training is running")
        self._validate_state(state)
        self.model.load_state_dict(state["model"], strict=True)
        for name, optimizer in self.optimizer.optimizers.items():
            optimizer.load_state_dict(state["optimizers"][name])
            self.optimizer.schedulers[name].load_state_dict(state["schedulers"][name])
        self.model.zero_grad(set_to_none=True)
        self.train_model.train(state["model_training"])
        for name in ("global_step", "epoch", "next_batch", "tokens_seen", "clipped_steps",
                     "train_loss", "validation_loss", "best_validation_loss"):
            setattr(self, name, state["progress"][name])
        self.last_validation_step = state["progress"].get("last_validation_step", 0)
        rng = state["rng"]["ranks"][self.distributed.rank] if self.distributed.enabled else state["rng"]
        self._epoch_loader_rng = rng.get("epoch_iterator")
        self._prev_step_cache = None
        self._hessian_vecs.clear()
        self._coord_prev_hidden = None
        self._coord_init_hidden = None
        self._pending_step_stats.clear()
        self._flushed_step_metrics.clear()
        self._at_update_boundary = True
        self._stop_requested = False
        self.train_loader.set_epoch(self.epoch, self.next_batch)
        if self.distributed.is_main:
            self.config.save(self.run_dir / "config.toml")
            self.writer.close()
            self.writer = SummaryWriter(
                log_dir=self.run_dir / "tensorboard", purge_step=self.global_step + 1,
                flush_secs=self.config.logging.tensorboard_flush_secs,
            )
        # Restore RNG last: construction and logging must not perturb continuation.
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if self.device.type == "cuda":
            if self.distributed.enabled:
                torch.cuda.set_rng_state(rng["cuda"][0], self.device)
            else:
                torch.cuda.set_rng_state_all(rng["cuda"])
        self.train_loader.generator.set_state(rng["train_loader"])
        self.validation_loader.generator.set_state(rng["validation_loader"])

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
        cls, path: str | Path, *, overrides: Mapping[str, Any] | None = None,
    ) -> Self:
        payload = CheckpointManager.read(path)
        if not payload["full_state"]:
            raise ValueError("resuming requires a full checkpoint saved with checkpoint.save_training_state=true")
        config = PretrainingConfig.from_toml(payload["config_toml"])
        if overrides:
            config = config.with_overrides(overrides)
        if not _matches_training_signature(payload["trainer_state"].get("training_signature"), config):
            raise ValueError("resume training settings differ from the checkpoint")
        trainer = cls(config, _defer_run_artifacts=True, _load_base_checkpoint=False)
        try:
            trainer.load_state_dict(payload["trainer_state"])
        except BaseException:
            trainer.close()
            raise
        trainer.source_checkpoint = str(Path(path).expanduser().resolve())
        logger.info("Resumed PretrainingTrainer '{}' at step {}", trainer.config.name, trainer.global_step)
        return trainer

