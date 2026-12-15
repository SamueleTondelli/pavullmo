"""Config-driven AdamW or Muon/AdamW with synchronized LR schedules."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.distributed as dist
from loguru import logger
from torch.optim.lr_scheduler import LambdaLR

from config import OptimizerConfig

from .distributed import DistributedContext
from .profiling import nvtx_range


def _adjust_lr(
    lr: float, adjust_lr_fn: str | None, param_shape: tuple[int, int] | torch.Size,
) -> float:
    """Match torch.optim.Muon learning-rate scaling across matrix shapes."""
    rows, cols = param_shape[:2]
    if adjust_lr_fn is None or adjust_lr_fn == "original":
        adjusted_ratio = math.sqrt(max(1.0, rows / cols))
    elif adjust_lr_fn == "match_rms_adamw":
        adjusted_ratio = 0.2 * math.sqrt(max(rows, cols))
    elif adjust_lr_fn == "spectral_mup":
        adjusted_ratio = math.sqrt(rows / cols)
    else:
        adjusted_ratio = 1.0
    return lr * adjusted_ratio


def _batched_newton_schulz_wide(
    xs: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    """Run batched quintic Newton-Schulz on wide-or-square BF16 matrices [K, r, c]."""
    if ns_steps >= 100:
        raise ValueError("Number of steps must be less than 100 for computational efficiency")
    if xs.ndim != 3:
        raise ValueError("Input tensor must have shape [batch, rows, cols]")
    if len(ns_coefficients) != 3:
        raise ValueError("Coefficients must be a tuple of exactly 3 values")

    a, b, c = ns_coefficients
    norms = xs.norm(dim=(-2, -1), keepdim=True).clamp_(min=eps)
    ortho = xs / norms
    for _ in range(ns_steps):
        gram = torch.bmm(ortho, ortho.transpose(-2, -1))
        gram_update = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        ortho = torch.baddbmm(ortho, gram_update, ortho, beta=a)
    return ortho if ortho.is_contiguous() else ortho.contiguous()


def _update_momentum_buffers(
    params: list[torch.Tensor],
    grads: list[torch.Tensor],
    bufs: list[torch.Tensor],
    *,
    momentum: float,
    nesterov: bool,
) -> list[torch.Tensor]:
    """Update Muon momentum buffers and return Nesterov or standard updates."""
    updates: list[torch.Tensor] = [torch.empty(0)] * len(params)
    by_device_dtype: dict[tuple[torch.device, torch.dtype], list[int]] = {}
    for index, (param, grad) in enumerate(zip(params, grads)):
        if grad.ndim != 2:
            raise ValueError("Param gradient must be a 2D matrix")
        by_device_dtype.setdefault((param.device, param.dtype), []).append(index)

    for indices in by_device_dtype.values():
        device_grads = [grads[i] for i in indices]
        device_bufs = [bufs[i] for i in indices]
        torch._foreach_lerp_(device_bufs, device_grads, 1.0 - momentum)
        device_updates = (
            torch._foreach_lerp(device_grads, device_bufs, momentum)
            if nesterov
            else device_bufs
        )
        for idx, update in zip(indices, device_updates):
            updates[idx] = update
    return updates


_COMPILED_NS_WIDE = None
_COMPILED_MUON_UPDATE = None


def _run_newton_schulz_wide(
    xs: torch.Tensor,
    ns_coefficients: tuple[float, float, float],
    ns_steps: int,
    eps: float,
) -> torch.Tensor:
    global _COMPILED_NS_WIDE
    if xs.is_cuda:
        if _COMPILED_NS_WIDE is None:
            _COMPILED_NS_WIDE = torch.compile(_batched_newton_schulz_wide, dynamic=True)
        return _COMPILED_NS_WIDE(xs, ns_coefficients, ns_steps, eps)
    return _batched_newton_schulz_wide(xs, ns_coefficients, ns_steps, eps)


def _muon_bucket_update_impl(
    params: list[torch.Tensor],
    ortho: torch.Tensor,
    decay_scale: float,
    step_scale: float,
) -> None:
    if decay_scale != 1.0:
        torch._foreach_mul_(params, decay_scale)
    torch._foreach_add_(params, list(ortho.unbind(0)), alpha=step_scale)


def _apply_muon_bucket_update(
    params: list[torch.Tensor],
    ortho_wide: torch.Tensor,
    *,
    shape: tuple[int, int],
    tall: bool,
    lr: float,
    weight_decay: float,
    adjust_lr_fn: str | None,
) -> None:
    """Apply decoupled weight decay and batched orthogonalized updates in-place."""
    global _COMPILED_MUON_UPDATE
    ortho = ortho_wide.transpose(-2, -1) if tall else ortho_wide
    decay_scale = 1.0 - lr * weight_decay if (weight_decay != 0.0 and lr != 0.0) else 1.0
    step_scale = -_adjust_lr(lr, adjust_lr_fn, shape)
    if params and params[0].is_cuda:
        if _COMPILED_MUON_UPDATE is None:
            _COMPILED_MUON_UPDATE = torch.compile(_muon_bucket_update_impl, dynamic=True)
        _COMPILED_MUON_UPDATE(params, ortho, decay_scale, step_scale)
    else:
        _muon_bucket_update_impl(params, ortho, decay_scale, step_scale)


class BatchedMuon(torch.optim.Muon):
    """Shape-batched and optionally DDP-sharded Muon with checkpoint parity.

    Preserves torch.optim.Muon's exact param_groups and per-parameter
    `momentum_buffer` state dictionary schema while replacing the eager
    per-parameter loop with shape-bucketed bmm/baddbmm Newton-Schulz. Under DDP,
    every rank maintains local momentum buffers and shards only the batched
    orthogonalization step across ranks via async `all_gather_into_tensor`.
    """

    def __init__(
        self,
        params: Any,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        eps: float = 1e-7,
        ns_steps: int = 5,
        adjust_lr_fn: str | None = None,
        *,
        distributed: DistributedContext | None = None,
    ) -> None:
        base_adjust_lr_fn = (
            adjust_lr_fn
            if adjust_lr_fn in (None, "original", "match_rms_adamw")
            else "match_rms_adamw"
        )
        super().__init__(
            params,
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_coefficients=ns_coefficients,
            eps=eps,
            ns_steps=ns_steps,
            adjust_lr_fn=base_adjust_lr_fn,
        )
        self.defaults["adjust_lr_fn"] = adjust_lr_fn
        for group in self.param_groups:
            group["adjust_lr_fn"] = adjust_lr_fn
        self._distributed = distributed

    def _should_shard_ddp(self) -> bool:
        return (
            self._distributed is not None
            and self._distributed.enabled
            and self._distributed.world_size > 1
            and dist.is_initialized()
        )

    @staticmethod
    def _sorted_buckets(
        params: list[torch.Tensor], updates: list[torch.Tensor],
    ) -> list[tuple[tuple[int, int], list[torch.Tensor], list[torch.Tensor]]]:
        buckets: dict[
            tuple[tuple[int, int], torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for param, update in zip(params, updates):
            key = ((int(param.shape[0]), int(param.shape[1])), param.device, param.dtype)
            entry = buckets.get(key)
            if entry is None:
                buckets[key] = ([param], [update])
            else:
                entry[0].append(param)
                entry[1].append(update)
        ordered = sorted(
            buckets.items(),
            key=lambda kv: (
                -kv[0][0][0] * kv[0][0][1] * len(kv[1][0]),
                kv[0][0][0],
                kv[0][0][1],
                str(kv[0][1]),
                str(kv[0][2]),
            ),
        )
        return [(key[0], p_list, u_list) for key, (p_list, u_list) in ordered]

    @torch.no_grad()
    def start_ddp_step(
        self,
    ) -> list[tuple[Any, torch.Tensor, torch.Tensor, int, bool, tuple[int, int], list[torch.Tensor], float, float, str | None]]:
        """Launch momentum updates, sharded Newton-Schulz, and async all-gathers under DDP."""
        assert self._distributed is not None
        rank = self._distributed.rank
        world_size = self._distributed.world_size
        pending: list[
            tuple[Any, torch.Tensor, torch.Tensor, int, bool, tuple[int, int], list[torch.Tensor], float, float, str | None]
        ] = []
        for group in self.param_groups:
            params_with_grad: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            muon_momentum_bufs: list[torch.Tensor] = []
            has_complex = self._init_group(
                group, params_with_grad, grads, muon_momentum_bufs,
            )
            if has_complex:
                raise ValueError("Complex parameters are not supported")
            if not params_with_grad:
                continue

            raw_lr = group["lr"]
            lr = float(raw_lr.item()) if isinstance(raw_lr, torch.Tensor) else float(raw_lr)
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = tuple(group["ns_coefficients"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            adjust_lr_fn = group["adjust_lr_fn"]

            updates = _update_momentum_buffers(
                params_with_grad,
                grads,
                muon_momentum_bufs,
                momentum=momentum,
                nesterov=nesterov,
            )
            ordered_buckets = self._sorted_buckets(params_with_grad, updates)
            for (rows, cols), bucket_params, bucket_updates in ordered_buckets:
                count = len(bucket_params)
                per_rank = math.ceil(count / world_size)
                start = rank * per_rank
                end = min(start + per_rank, count)
                local_count = max(0, end - start)
                tall = rows > cols
                wide_rows, wide_cols = (cols, rows) if tall else (rows, cols)
                device = bucket_params[0].device

                if local_count > 0:
                    xs = torch.stack(bucket_updates[start:end]).bfloat16()
                    if tall:
                        xs = xs.transpose(-2, -1)
                    local_ortho = _run_newton_schulz_wide(
                        xs, ns_coefficients, ns_steps, eps,
                    )
                    if local_count == per_rank:
                        send_buf = local_ortho
                    else:
                        send_buf = torch.zeros(
                            (per_rank, wide_rows, wide_cols),
                            device=device,
                            dtype=torch.bfloat16,
                        )
                        send_buf[:local_count].copy_(local_ortho)
                else:
                    send_buf = torch.zeros(
                        (per_rank, wide_rows, wide_cols),
                        device=device,
                        dtype=torch.bfloat16,
                    )

                recv_buf = torch.empty(
                    (world_size * per_rank, wide_rows, wide_cols),
                    device=device,
                    dtype=torch.bfloat16,
                )
                work = dist.all_gather_into_tensor(recv_buf, send_buf, async_op=True)
                # Keep send_buf referenced alongside work until wait() completes.
                pending.append(
                    (work, recv_buf, send_buf, count, tall, (rows, cols), bucket_params, lr, weight_decay, adjust_lr_fn)
                )
        return pending

    @torch.no_grad()
    def finish_ddp_step(
        self,
        pending: list[tuple[Any, torch.Tensor, torch.Tensor, int, bool, tuple[int, int], list[torch.Tensor], float, float, str | None]],
    ) -> None:
        """Wait on async all-gathers and apply orthogonalized bucket updates."""
        for work, recv_buf, _send_buf, count, tall, shape, bucket_params, lr, weight_decay, adjust_lr_fn in pending:
            if work is not None:
                work.wait()
            ortho = recv_buf[:count]
            _apply_muon_bucket_update(
                bucket_params,
                ortho,
                shape=shape,
                tall=tall,
                lr=lr,
                weight_decay=weight_decay,
                adjust_lr_fn=adjust_lr_fn,
            )

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        if self._should_shard_ddp():
            self.finish_ddp_step(self.start_ddp_step())
            return loss

        for group in self.param_groups:
            params_with_grad: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            muon_momentum_bufs: list[torch.Tensor] = []
            has_complex = self._init_group(
                group, params_with_grad, grads, muon_momentum_bufs,
            )
            if has_complex:
                raise ValueError("Complex parameters are not supported")
            if not params_with_grad:
                continue

            raw_lr = group["lr"]
            lr = float(raw_lr.item()) if isinstance(raw_lr, torch.Tensor) else float(raw_lr)
            weight_decay = float(group["weight_decay"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_coefficients = tuple(group["ns_coefficients"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            adjust_lr_fn = group["adjust_lr_fn"]

            updates = _update_momentum_buffers(
                params_with_grad,
                grads,
                muon_momentum_bufs,
                momentum=momentum,
                nesterov=nesterov,
            )
            ordered_buckets = self._sorted_buckets(params_with_grad, updates)
            for (rows, cols), bucket_params, bucket_updates in ordered_buckets:
                tall = rows > cols
                xs = torch.stack(bucket_updates).bfloat16()
                if tall:
                    xs = xs.transpose(-2, -1)
                ortho = _run_newton_schulz_wide(xs, ns_coefficients, ns_steps, eps)
                _apply_muon_bucket_update(
                    bucket_params,
                    ortho,
                    shape=(rows, cols),
                    tall=tall,
                    lr=lr,
                    weight_decay=weight_decay,
                    adjust_lr_fn=adjust_lr_fn,
                )
        return loss


class Optimizer:
    """Construct optimizers and schedules without reading process settings.

    The trainer passes the computed step horizon separately. Named
    optimizers/schedulers remain accessible for diagnostics and checkpoints.
    Gradient clearing, accumulation and clipping belong to the training loop.
    """

    def __init__(
        self,
        config: OptimizerConfig,
        model: torch.nn.Module,
        *,
        total_steps: int,
        distributed: DistributedContext | None = None,
    ):
        self.config = OptimizerConfig.model_validate(
            config.to_dict(), context={"warn_unknown_config": False},
        )
        config = self.config
        if type(total_steps) is not int or total_steps <= 0:
            raise ValueError("total_steps must be a positive integer")
        if config.schedule.warmup_steps >= total_steps:
            raise ValueError("schedule.warmup_steps must be smaller than total_steps")
        self.total_steps = total_steps

        self.parameter_groups = _parameter_groups(config, model)
        self.optimizers: dict[str, torch.optim.Optimizer] = {
            "adamw": torch.optim.AdamW(
                self.parameter_groups["adamw"], lr=config.lr,
                betas=(config.adamw.beta1, config.adamw.beta2),
                eps=config.adamw.eps, weight_decay=0.0, fused=config.adamw.fused,
            ),
        }
        if config.kind == "muon_adamw":
            muon = config.muon
            self.optimizers["muon"] = BatchedMuon(
                self.parameter_groups["muon"],
                lr=config.lr * muon.lr_multiplier,
                weight_decay=muon.weight_decay, momentum=muon.momentum,
                nesterov=muon.nesterov, eps=muon.eps,
                ns_steps=muon.ns_iters, ns_coefficients=tuple(muon.ns_coefficients),
                adjust_lr_fn=muon.adjust_lr_fn,
                distributed=distributed,
            )
        self.schedulers = {
            name: _build_schedule(optimizer, config, total_steps)
            for name, optimizer in self.optimizers.items()
        }
        for opt_name, entries in self.parameter_groups.items():
            for group_index, group in enumerate(entries):
                params = group["params"]
                param_elements = sum(p.numel() for p in params)
                logger.info(
                    "Optimizer {}/group_{}: {} tensors ({:,} params, weight_decay={})",
                    opt_name,
                    group_index,
                    len(params),
                    param_elements,
                    group.get("weight_decay", 0.0),
                )
        if config.adamw.weight_decay > 0.0 and not self.parameter_groups["adamw"][0]["params"]:
            logger.warning(
                "optimizer.adamw.weight_decay={} has no target parameters (adamw/group_0 is empty: "
                "embeddings, norms and biases use zero decay and 2D hidden matrices are owned by Muon); "
                "set optimizer.adamw.decay_embeddings=true to decay tied embeddings.",
                config.adamw.weight_decay,
            )
        logger.info(
            "Configured {} for {} optimizer steps", config.kind, total_steps,
        )

    def step_optimizer(self, *, nvtx: bool = False) -> None:
        """Apply the current gradients to all assigned parameter groups."""
        muon = self.optimizers.get("muon")
        if isinstance(muon, BatchedMuon) and muon._should_shard_ddp():
            with nvtx_range("optimizer/muon_launch", enabled=nvtx):
                pending = muon.start_ddp_step()
            for name, optimizer in self.optimizers.items():
                if name == "muon":
                    continue
                with nvtx_range(f"optimizer/{name}", enabled=nvtx):
                    optimizer.step()
            with nvtx_range("optimizer/muon_finish", enabled=nvtx):
                muon.finish_ddp_step(pending)
            return
        for name, optimizer in self.optimizers.items():
            with nvtx_range(f"optimizer/{name}", enabled=nvtx):
                optimizer.step()

    def step_schedule(self) -> None:
        """Advance every scheduler after the completed optimizer update."""
        for scheduler in self.schedulers.values():
            scheduler.step()


def _parameter_groups(
    config: OptimizerConfig, model: torch.nn.Module,
) -> dict[str, list[dict[str, Any]]]:
    embeddings = {
        id(parameter) for module in model.modules() if isinstance(module, torch.nn.Embedding)
        for parameter in module.parameters(recurse=False)
    }
    norms = {
        id(parameter) for module in model.modules()
        if isinstance(module, (torch.nn.RMSNorm, torch.nn.LayerNorm))
        for parameter in module.parameters(recurse=False)
    }
    decay, no_decay, norm, muon = [], [], [], []
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise ValueError("the model has no trainable parameters")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_embedding = id(parameter) in embeddings or name == "embeddings.weight"
        if id(parameter) in norms or "_norm." in name or name == "norm.weight":
            norm.append(parameter)
        elif is_embedding:
            if config.adamw.decay_embeddings:
                decay.append(parameter)
            else:
                no_decay.append(parameter)
        elif config.kind == "muon_adamw" and parameter.ndim == 2:
            muon.append(parameter)
        elif parameter.ndim >= 2:
            decay.append(parameter)
        else:
            no_decay.append(parameter)
    groups = {
        "adamw": [
            {"params": decay, "weight_decay": config.adamw.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
            {"params": norm, "weight_decay": 0.0, "lr": config.lr * config.norm_lr_multiplier},
        ],
    }
    if config.kind == "muon_adamw":
        if not muon:
            raise ValueError("muon_adamw requires at least one eligible hidden weight matrix")
        groups["muon"] = [{"params": muon, "weight_decay": config.muon.weight_decay}]
    assigned = [id(parameter) for entries in groups.values()
                for group in entries for parameter in group["params"]]
    if len(assigned) != len(set(assigned)) or set(assigned) != {id(p) for p in trainable}:
        raise RuntimeError("each trainable parameter must belong to exactly one optimizer group")
    return groups


def _build_schedule(optimizer: torch.optim.Optimizer, config: OptimizerConfig, total_steps: int) -> LambdaLR:
    schedule = config.schedule
    post_warmup_steps = total_steps - schedule.warmup_steps
    minimum_ratio = schedule.min_lr / config.lr
    decay_steps = 0 if schedule.decay_fraction == 0.0 else max(1, math.ceil(post_warmup_steps * schedule.decay_fraction))
    stable_steps = post_warmup_steps - decay_steps

    def multiplier(step: int) -> float:
        if schedule.warmup_steps and step < schedule.warmup_steps:
            return (step + 1) / schedule.warmup_steps
        if schedule.kind == "cosine":
            progress = (step - schedule.warmup_steps) / max(1, post_warmup_steps - 1)
            progress = min(max(progress, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return minimum_ratio + (1.0 - minimum_ratio) * cosine
        if decay_steps == 0:
            return 1.0
        decay_start = schedule.warmup_steps + stable_steps
        if step < decay_start:
            return 1.0
        if decay_steps == 1:
            return minimum_ratio
        progress = (step - decay_start) / (decay_steps - 1)
        progress = min(max(progress, 0.0), 1.0)
        return 1.0 - (1.0 - minimum_ratio) * progress

    return LambdaLR(optimizer, lr_lambda=multiplier)
