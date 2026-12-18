"""Process-group lifecycle, collectives and no-op rank utilities for DDP."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import torch
import torch.distributed as dist

from config import DistributedConfig


class NullSummaryWriter:
    """No-op TensorBoard writer for non-zero distributed ranks."""

    def add_scalar(self, *args: Any, **kwargs: Any) -> None:
        pass

    def add_text(self, *args: Any, **kwargs: Any) -> None:
        pass

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass


def parse_torchrun_env() -> tuple[int, int, int]:
    """Read and validate RANK, LOCAL_RANK and WORLD_SIZE from torchrun."""
    missing = [name for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE") if name not in os.environ]
    if missing:
        raise RuntimeError(
            "distributed.strategy='ddp' requires torchrun environment variables "
            f"({', '.join(missing)} missing); launch with torchrun"
        )
    try:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
    except ValueError as error:
        raise ValueError("RANK, LOCAL_RANK and WORLD_SIZE must be integers") from error
    if world_size <= 0 or not 0 <= rank < world_size or local_rank < 0:
        raise ValueError(
            f"invalid distributed topology: rank={rank}, local_rank={local_rank}, world_size={world_size}"
        )
    return rank, local_rank, world_size


@dataclass
class DistributedContext:
    """Runtime process topology and collectives; stays outside config classes."""

    strategy: str
    backend: str
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    owns_process_group: bool = False

    @property
    def enabled(self) -> bool:
        return self.strategy != "none"

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.world_size == 1:
            return tensor
        reduced = tensor.to(self.device)
        dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
        return reduced

    def all_reduce_mean(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.world_size == 1:
            return tensor
        reduced = self.all_reduce_sum(tensor)
        return reduced / self.world_size

    def all_reduce_max(self, tensor: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.world_size == 1:
            return tensor
        reduced = tensor.to(self.device)
        dist.all_reduce(reduced, op=dist.ReduceOp.MAX)
        return reduced

    def all_gather_object(self, value: Any) -> list[Any]:
        if not self.enabled or self.world_size == 1:
            return [value]
        gathered: list[Any] = [None] * self.world_size
        dist.all_gather_object(gathered, value)
        return gathered

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        if not self.enabled or self.world_size == 1:
            return value
        objects = [value if self.rank == src else None]
        dist.broadcast_object_list(objects, src=src)
        return objects[0]

    def barrier(self) -> None:
        if self.enabled and self.world_size > 1:
            dist.barrier()

    def destroy(self) -> None:
        if self.owns_process_group and dist.is_initialized():
            dist.destroy_process_group()
        self.owns_process_group = False


def init_distributed(
    config: DistributedConfig,
    *,
    device_selector: Callable[[int | None], torch.device],
) -> DistributedContext:
    """Initialize single-process or DDP execution from config and process env."""
    if config.strategy == "none":
        if "WORLD_SIZE" in os.environ:
            try:
                world_size = int(os.environ["WORLD_SIZE"])
            except ValueError as error:
                raise ValueError("WORLD_SIZE must be an integer") from error
            if world_size > 1:
                raise ValueError(
                    "distributed.strategy is 'none' under WORLD_SIZE > 1; "
                    "set distributed.strategy='ddp' or launch without torchrun"
                )
        return DistributedContext(
            strategy="none",
            backend=config.backend,
            rank=0,
            local_rank=0,
            world_size=1,
            device=device_selector(None),
            owns_process_group=False,
        )

    if config.strategy != "ddp":
        raise ValueError(f"unsupported distributed strategy: {config.strategy!r}")

    rank, local_rank, world_size = parse_torchrun_env()
    if config.backend == "nccl":
        device = device_selector(local_rank)
        torch.cuda.set_device(device)
    elif config.backend == "gloo":
        device = torch.device("cpu")
    else:
        raise ValueError(f"unsupported distributed backend: {config.backend!r}")

    owns_process_group = False
    if dist.is_initialized():
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError(
                "existing process group topology does not match RANK/WORLD_SIZE"
            )
    else:
        init_kwargs: dict[str, Any] = {
            "backend": config.backend,
            "timeout": timedelta(seconds=config.timeout_seconds),
        }
        if config.backend == "nccl":
            init_kwargs["device_id"] = device
        dist.init_process_group(**init_kwargs)
        owns_process_group = True

    return DistributedContext(
        strategy=config.strategy,
        backend=config.backend,
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=device,
        owns_process_group=owns_process_group,
    )
