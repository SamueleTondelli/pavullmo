"""Common component setup and one microbatch's forward/backward operation."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Self

import torch
import torch._functorch.config as aot_config
from loguru import logger
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from config import DistributedConfig, TrainerConfig, configure_logging
from config.serialization import dump_toml
from model import DecoderTransformer

from .checkpoint import CheckpointManager
from .distributed import DistributedContext, NullSummaryWriter, init_distributed
from .optimizer import Optimizer


def _select_device(local_rank: int | None = None) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("BF16 training requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the selected CUDA GPU does not support BF16")
    if local_rank is None:
        return torch.device("cuda")
    if not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError(
            f"LOCAL_RANK={local_rank} is out of range for {torch.cuda.device_count()} CUDA devices"
        )
    return torch.device("cuda", local_rank)


class GenericTrainer[ConfigT: TrainerConfig]:
    """Initialize shared components without defining a training algorithm.

    The specialized trainer supplies its typed config, seed and computed
    optimizer horizon. It owns datasets, losses, accumulation, stepping,
    evaluation, progress, and checkpoint save/load behavior.
    """

    @staticmethod
    def _create_distributed(config: DistributedConfig) -> DistributedContext:
        return init_distributed(
            config,
            device_selector=lambda local_rank: (
                _select_device() if local_rank is None else _select_device(local_rank)
            ),
        )

    def __init__(
        self,
        config: ConfigT,
        *,
        total_steps: int,
        seed: int,
        distributed: DistributedContext | None = None,
        initial_weights: Mapping[str, torch.Tensor] | None = None,
        _defer_run_artifacts: bool = False,
    ):
        self.config = type(config).model_validate(
            config.to_dict(),
            context={"warn_unknown_config": False},
        )
        created_distributed = distributed is None
        if distributed is None:
            distributed = self._create_distributed(self.config.distributed)
        try:
            self.distributed = distributed
            self.device = distributed.device
            configure_logging(
                self.config.logging,
                rank=distributed.rank,
                world_size=distributed.world_size,
            )
            settings = self.config.to_dict()
            for name in TrainerConfig.model_fields:
                logger.info(
                    "GenericTrainer config.{}: {}",
                    name,
                    dump_toml({name: settings[name]}, compact=True),
                )
            if distributed.enabled:
                logger.info(
                    "Distributed {} initialized (backend={}, world_size={})",
                    distributed.strategy,
                    distributed.backend,
                    distributed.world_size,
                )
            random.seed(seed)
            torch.manual_seed(seed)
            if self.distributed.enabled:
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(seed)
            else:
                torch.cuda.manual_seed_all(seed)
            self.total_steps = total_steps
            self.output_dir = Path(self.config.runtime.output_dir).expanduser().resolve()
            self.run_dir = self.output_dir / self.config.name
            self.model = DecoderTransformer(self.config.model).to(
                self.device, dtype=torch.float32
            )
            if initial_weights is not None:
                self.model.load_state_dict(initial_weights, strict=True)
            parameter_count = sum(
                parameter.numel() for parameter in self.model.parameters()
            )
            trainable_parameter_count = sum(
                parameter.numel()
                for parameter in self.model.parameters()
                if parameter.requires_grad
            )
            logger.info(
                "Model parameters: {:,} total, {:,} trainable",
                parameter_count,
                trainable_parameter_count,
            )
            self.optimizer = Optimizer(
                self.config.optimizer,
                self.model,
                total_steps=total_steps,
                distributed=self.distributed,
            )
            if self.distributed.enabled:
                ddp_kwargs: dict[str, Any] = (
                    {
                        "device_ids": [self.distributed.local_rank],
                        "output_device": self.distributed.local_rank,
                    }
                    if self.device.type == "cuda"
                    else {}
                )
                self.ddp_model: torch.nn.Module = DistributedDataParallel(
                    self.model, **ddp_kwargs
                )
                rank_seed = seed + self.distributed.rank
                random.seed(rank_seed)
                torch.manual_seed(rank_seed)
                if self.device.type == "cuda":
                    torch.cuda.manual_seed(rank_seed)
            else:
                self.ddp_model = self.model
            self.train_model = (
                torch.compile(
                    self.ddp_model, mode=self.config.runtime.compile_mode, dynamic=False
                )
                if self.config.runtime.compile_model
                else self.ddp_model
            )
            self.checkpoints = CheckpointManager(
                self.config.checkpoint, self.run_dir / "checkpoints"
            )
            if self.distributed.is_main and not _defer_run_artifacts:
                self.config.save(self.run_dir / "config.toml")
                self.writer: SummaryWriter | NullSummaryWriter = SummaryWriter(
                    log_dir=self.run_dir / "tensorboard",
                    flush_secs=self.config.logging.tensorboard_flush_secs,
                )
                self.writer.add_text(
                    "config/resolved", f"```toml\n{self.config.to_toml()}\n```", 0
                )
                self.writer.add_scalar("model/parameter_count", parameter_count, 0)
            else:
                self.writer = NullSummaryWriter()
        except BaseException:
            if created_distributed:
                distributed.destroy()
            raise

    def forward_backward(
        self,
        microbatch: torch.Tensor | Mapping[str, Any],
        loss_fn: Callable[..., torch.Tensor],
        *,
        loss_kwargs: Mapping[str, Any] | None = None,
        sync_gradients: bool = True,
    ) -> torch.Tensor:
        """Run one forward and backward, returning the detached scalar loss.

        Inputs and loss arguments must already be on the appropriate device.
        A tensor is passed positionally; a mapping is expanded as model kwargs.
        loss_fn(outputs, **loss_kwargs) must supply any required loss weighting
        or accumulation scaling. Gradients are neither cleared nor stepped.
        """
        if isinstance(self.ddp_model, DistributedDataParallel):
            self.ddp_model.require_backward_grad_sync = sync_gradients
        if self.config.runtime.compile_model:
            torch.compiler.cudagraph_mark_step_begin()
        # Compilation is lazy and backward may compile separately. Keep the
        # budget active for both, then restore it for other trainers/callers.
        with aot_config.patch(
            activation_memory_budget=self.config.runtime.act_checkpoint_mem_budget
        ):
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                outputs = (
                    self.train_model(**microbatch)
                    if isinstance(microbatch, Mapping)
                    else self.train_model(microbatch)
                )
                loss = loss_fn(outputs, **(loss_kwargs or {}))
            if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                raise ValueError("loss_fn must return a scalar tensor")
            loss.backward()
        return loss.detach()

    def close(self) -> None:
        self.writer.close()
        self.distributed.destroy()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
