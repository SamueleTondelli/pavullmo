"""Shared parameter grouping, update/momentum telemetry, and EoS sharpness probes."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .distributed import DistributedContext


def gradient_group_name(parameter_name: str) -> str:
    if parameter_name == "embeddings.weight":
        return "embeddings"
    for pattern, group in (
        (".attn.c_attn.", "attention_qkv"),
        (".attn.q_proj.", "attention_query"),
        (".attn.k_proj.", "attention_key"),
        (".attn.v_proj.", "attention_value"),
        (".attn.c_proj.", "attention_output"),
        (".ffn.w1.", "ffn_input_gate"),
        (".ffn.w3.", "ffn_input_gate"),
        (".ffn.w2.", "ffn_output"),
    ):
        if pattern in parameter_name:
            return group
    if "_norm." in parameter_name or parameter_name == "norm.weight":
        return "norms"
    return "other"


def norm_subgroup_name(parameter_name: str) -> str | None:
    """Split RMSNorm parameters into qk_norm, block_norm, or final_norm."""
    if ".q_norm." in parameter_name or ".k_norm." in parameter_name:
        return "qk_norm"
    if (
        ".attn_norm." in parameter_name
        or ".ffn_norm." in parameter_name
        or ".post_attn_norm." in parameter_name
        or ".post_ffn_norm." in parameter_name
    ):
        return "block_norm"
    if parameter_name == "norm.weight":
        return "final_norm"
    return None


def parameter_functional_groups(parameter_name: str) -> tuple[str, ...]:
    """Return disjoint group plus QKV and norm subtype rollups."""
    group = gradient_group_name(parameter_name)
    if group in {"attention_query", "attention_key", "attention_value"}:
        return (group, "attention_qkv")
    if group == "norms":
        subgroup = norm_subgroup_name(parameter_name)
        if subgroup is not None:
            return (group, subgroup)
    return (group,)


def optimizer_name_by_parameter(
    optimizers: Mapping[str, torch.optim.Optimizer],
) -> dict[int, str]:
    """Map parameter object identity to its owning optimizer name."""
    mapping: dict[int, str] = {}
    for opt_name, optimizer in optimizers.items():
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                mapping[id(parameter)] = opt_name
    return mapping


def _as_float(value: float | torch.Tensor) -> float:
    return float(value.item()) if isinstance(value, torch.Tensor) else float(value)


def _clamp_cos(dot: float, left_norm: float, right_norm: float) -> float:
    denom = left_norm * right_norm
    if denom <= 0.0 or not math.isfinite(denom) or not math.isfinite(dot):
        return 0.0
    return min(max(dot / denom, -1.0), 1.0)


class _DeviceScalarTable:
    """Accumulate scalar reductions on-device and transfer once via stack().tolist()."""

    def __init__(self) -> None:
        self._buckets: dict[str, dict[str, torch.Tensor]] = {}
        self._counts: dict[str, int] = {}

    def add(self, bucket: str, *, count: int = 0, **scalars: torch.Tensor) -> None:
        if count:
            self._counts[bucket] = self._counts.get(bucket, 0) + count
        entries = self._buckets.setdefault(bucket, {})
        for key, value in scalars.items():
            scalar = value.detach().to(dtype=torch.float64).reshape(())
            if key in entries:
                entries[key] = entries[key] + scalar
            else:
                entries[key] = scalar

    def counts(self, bucket: str) -> int:
        return self._counts.get(bucket, 0)

    def resolve(self) -> dict[str, dict[str, float]]:
        keys: list[tuple[str, str]] = []
        tensors: list[torch.Tensor] = []
        for bucket, entries in self._buckets.items():
            for key, tensor in entries.items():
                keys.append((bucket, key))
                tensors.append(tensor)
        if not tensors:
            return {}
        host_values = torch.stack([t.cpu() if t.device != tensors[0].device else t for t in tensors]).tolist()
        resolved: dict[str, dict[str, float]] = {}
        for (bucket, key), val in zip(keys, host_values):
            resolved.setdefault(bucket, {})[key] = float(val)
        return resolved


@torch.no_grad()
def all_reduce_tensors_avg(
    tensors: Sequence[torch.Tensor],
    distributed: DistributedContext,
    *,
    chunk_elems: int = 16_777_216,
) -> None:
    """Average a sequence of tensors in-place across DDP ranks in bounded chunks."""
    if not distributed.enabled or distributed.world_size <= 1 or not tensors:
        return
    device = distributed.device
    dtype = tensors[0].dtype
    total_elems = sum(t.numel() for t in tensors)
    if total_elems == 0:
        return
    buf = torch.empty(min(total_elems, chunk_elems), dtype=dtype, device=device)
    inv_world = 1.0 / distributed.world_size

    def flush(chunk: list[tuple[torch.Tensor, int]]) -> None:
        if not chunk:
            return
        offset = 0
        for tensor, n in chunk:
            buf[offset : offset + n].copy_(tensor.reshape(-1))
            offset += n
        view = buf[:offset]
        dist.all_reduce(view, op=dist.ReduceOp.SUM)
        view.mul_(inv_world)
        offset = 0
        for tensor, n in chunk:
            tensor.reshape(-1).copy_(buf[offset : offset + n])
            offset += n

    pending: list[tuple[torch.Tensor, int]] = []
    used = 0
    for tensor in tensors:
        n = tensor.numel()
        if n > chunk_elems:
            flush(pending)
            pending.clear()
            used = 0
            contiguous = tensor.contiguous()
            dist.all_reduce(contiguous, op=dist.ReduceOp.SUM)
            contiguous.mul_(inv_world)
            tensor.copy_(contiguous)
            continue
        if used + n > chunk_elems:
            flush(pending)
            pending.clear()
            used = 0
        pending.append((tensor, n))
        used += n
    flush(pending)


@torch.no_grad()
def compute_update_diagnostics(
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
    *,
    before_params: Mapping[str, torch.Tensor],
    deltas: Mapping[str, torch.Tensor],
    optimizer_by_param: Mapping[int, str],
    unclip_scale: float = 1.0,
) -> dict[str, float]:
    """Compute pre/post-step parameter and update geometry across scopes and groups."""
    table = _DeviceScalarTable()
    for name, parameter in named_parameters:
        if not parameter.requires_grad or name not in before_params or name not in deltas:
            continue
        w64 = before_params[name].detach().reshape(-1).double()
        d64 = deltas[name].detach().reshape(-1).double()
        numel = w64.numel()
        w_sq = torch.dot(w64, w64)
        d_sq = torch.dot(d64, d64)
        w_dot_d = torch.dot(w64, d64)
        if parameter.grad is not None:
            g64 = parameter.grad.detach().reshape(-1).double()
            g_sq = torch.dot(g64, g64)
            g_dot_d = torch.dot(g64, d64)
        else:
            zero = w_sq.new_zeros(())
            g_sq = zero
            g_dot_d = zero

        buckets = ["optimizer/all"]
        opt_name = optimizer_by_param.get(id(parameter))
        if opt_name is not None:
            buckets.append(f"optimizer/{opt_name}")
        for group in parameter_functional_groups(name):
            buckets.append(f"parameter_groups/{group}")

        for bucket in buckets:
            table.add(
                bucket,
                count=numel,
                w_sq=w_sq,
                d_sq=d_sq,
                w_dot_d=w_dot_d,
                g_sq=g_sq,
                g_dot_d=g_dot_d,
            )

    metrics: dict[str, float] = {}
    for bucket, vals in table.resolve().items():
        numel = table.counts(bucket)
        if numel <= 0:
            continue
        w_sq = vals["w_sq"]
        d_sq = vals["d_sq"]
        w_dot_d = vals["w_dot_d"]
        w_norm = math.sqrt(max(0.0, w_sq))
        d_norm = math.sqrt(max(0.0, d_sq))
        g_norm = math.sqrt(max(0.0, vals["g_sq"])) * unclip_scale
        g_true_dot_d = vals["g_dot_d"] * unclip_scale

        radial = w_dot_d / w_norm if w_norm > 0.0 else 0.0
        tangential = math.sqrt(max(0.0, d_sq - radial * radial))
        angular_step = math.atan2(tangential, w_norm + radial) if w_norm > 0.0 else 0.0
        first_order_descent = -g_true_dot_d

        metrics[f"{bucket}/parameter_norm"] = w_norm
        metrics[f"{bucket}/parameter_rms"] = w_norm / math.sqrt(numel)
        metrics[f"{bucket}/update_norm"] = d_norm
        metrics[f"{bucket}/update_rms"] = d_norm / math.sqrt(numel)
        metrics[f"{bucket}/update_to_parameter_norm"] = d_norm / w_norm if w_norm > 0.0 else 0.0
        metrics[f"{bucket}/update_weight_cosine"] = _clamp_cos(w_dot_d, w_norm, d_norm)
        metrics[f"{bucket}/angular_step"] = angular_step
        metrics[f"{bucket}/first_order_descent"] = first_order_descent
        metrics[f"{bucket}/grad_update_cosine"] = _clamp_cos(first_order_descent, g_norm, d_norm)
        if bucket.startswith("parameter_groups/"):
            grp_name = bucket.removeprefix("parameter_groups/")
            metrics[f"invariances/{grp_name}/grad_x_weight_norm"] = g_norm * w_norm
    return metrics


@torch.no_grad()
def compute_momentum_diagnostics(
    model: torch.nn.Module,
    optimizers: Mapping[str, torch.optim.Optimizer],
    optimizer_by_param: Mapping[int, str],
) -> dict[str, float]:
    """Compute Muon momentum and AdamW adaptive moment/SNR telemetry after step."""
    param_names = {id(p): name for name, p in model.named_parameters()}
    table = _DeviceScalarTable()

    muon_opt = optimizers.get("muon")
    if muon_opt is not None:
        for group in muon_opt.param_groups:
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            for p in group["params"]:
                if optimizer_by_param.get(id(p)) != "muon":
                    continue
                state = muon_opt.state.get(p)
                if not state or "momentum_buffer" not in state or p.grad is None:
                    continue
                buf64 = state["momentum_buffer"].detach().reshape(-1).double()
                g64 = p.grad.detach().reshape(-1).double()
                u64 = torch.lerp(g64, buf64, momentum) if nesterov else buf64

                g_sq = torch.dot(g64, g64)
                m_sq = torch.dot(buf64, buf64)
                u_sq = torch.dot(u64, u64)
                g_dot_m = torch.dot(g64, buf64)
                g_dot_u = torch.dot(g64, u64)

                buckets = ["momentum/muon"]
                for grp in parameter_functional_groups(param_names[id(p)]):
                    buckets.append(f"momentum/muon_groups/{grp}")
                for bucket in buckets:
                    table.add(
                        bucket,
                        count=buf64.numel(),
                        g_sq=g_sq,
                        m_sq=m_sq,
                        u_sq=u_sq,
                        g_dot_m=g_dot_m,
                        g_dot_u=g_dot_u,
                    )

    adamw_opt = optimizers.get("adamw")
    if adamw_opt is not None:
        for group in adamw_opt.param_groups:
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            lr_val = _as_float(group["lr"])
            for p in group["params"]:
                if optimizer_by_param.get(id(p)) != "adamw":
                    continue
                state = adamw_opt.state.get(p)
                if not state or "exp_avg" not in state or "exp_avg_sq" not in state or "step" not in state:
                    continue
                exp_avg = state["exp_avg"].detach().reshape(-1)
                exp_avg_sq = state["exp_avg_sq"].detach().reshape(-1)
                step_raw = state["step"]
                step_t = (
                    step_raw.double()
                    if isinstance(step_raw, torch.Tensor)
                    else torch.tensor(float(step_raw), dtype=torch.float64, device=exp_avg.device)
                )
                bc1 = (1.0 - torch.pow(torch.tensor(beta1, dtype=torch.float64, device=exp_avg.device), step_t)).clamp(min=1e-12)
                bc2 = (1.0 - torch.pow(torch.tensor(beta2, dtype=torch.float64, device=exp_avg.device), step_t)).clamp(min=1e-12)

                v_hat = (exp_avg_sq.float() / bc2.float()).clamp(min=0.0)
                denom = v_hat.sqrt() + eps
                inv_denom = 1.0 / denom
                m_hat = exp_avg.float() / bc1.float()
                snr = m_hat * inv_denom

                m64 = exp_avg.double()
                m_sq = torch.dot(m64, m64)
                v_hat_sum = v_hat.sum(dtype=torch.float64)
                inv_denom_sq = inv_denom.square().sum(dtype=torch.float64)
                eff_lr_sq = inv_denom_sq * (lr_val * lr_val)
                snr_sq = snr.square().sum(dtype=torch.float64)
                if p.grad is not None:
                    g64 = p.grad.detach().reshape(-1).double()
                    g_sq = torch.dot(g64, g64)
                    g_dot_m = torch.dot(g64, m64)
                else:
                    zero = m_sq.new_zeros(())
                    g_sq = zero
                    g_dot_m = zero

                buckets = ["momentum/adamw"]
                for grp in parameter_functional_groups(param_names[id(p)]):
                    buckets.append(f"momentum/adamw_groups/{grp}")
                for bucket in buckets:
                    table.add(
                        bucket,
                        count=exp_avg.numel(),
                        m_sq=m_sq,
                        v_hat_sum=v_hat_sum,
                        inv_denom_sq=inv_denom_sq,
                        eff_lr_sq=eff_lr_sq,
                        snr_sq=snr_sq,
                        g_sq=g_sq,
                        g_dot_m=g_dot_m,
                    )

    metrics: dict[str, float] = {}
    for bucket, vals in table.resolve().items():
        numel = table.counts(bucket)
        if numel <= 0:
            continue
        if bucket.startswith("momentum/muon"):
            g_norm = math.sqrt(max(0.0, vals["g_sq"]))
            m_norm = math.sqrt(max(0.0, vals["m_sq"]))
            u_norm = math.sqrt(max(0.0, vals["u_sq"]))
            metrics[f"{bucket}/momentum_norm"] = m_norm
            metrics[f"{bucket}/momentum_to_grad_norm"] = m_norm / g_norm if g_norm > 0.0 else 0.0
            metrics[f"{bucket}/grad_momentum_cosine"] = _clamp_cos(vals["g_dot_m"], g_norm, m_norm)
            metrics[f"{bucket}/grad_nesterov_cosine"] = _clamp_cos(vals["g_dot_u"], g_norm, u_norm)
        elif bucket.startswith("momentum/adamw"):
            m_norm = math.sqrt(max(0.0, vals["m_sq"]))
            g_norm = math.sqrt(max(0.0, vals["g_sq"]))
            metrics[f"{bucket}/exp_avg_norm"] = m_norm
            metrics[f"{bucket}/exp_avg_to_grad_norm"] = m_norm / g_norm if g_norm > 0.0 else 0.0
            metrics[f"{bucket}/grad_exp_avg_cosine"] = _clamp_cos(vals["g_dot_m"], g_norm, m_norm)
            metrics[f"{bucket}/exp_avg_sq_rms"] = math.sqrt(max(0.0, vals["v_hat_sum"] / numel))
            metrics[f"{bucket}/precond_inv_rms"] = math.sqrt(max(0.0, vals["inv_denom_sq"] / numel))
            metrics[f"{bucket}/effective_lr_rms"] = math.sqrt(max(0.0, vals["eff_lr_sq"] / numel))
            metrics[f"{bucket}/snr_rms"] = math.sqrt(max(0.0, vals["snr_sq"] / numel))
    return metrics


@torch.no_grad()
def compute_consecutive_cosines(
    prev_grads: Mapping[str, torch.Tensor],
    curr_grads: Mapping[str, torch.Tensor],
    prev_updates: Mapping[str, torch.Tensor],
    curr_updates: Mapping[str, torch.Tensor],
    optimizer_by_param: Mapping[int, str],
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> dict[str, float]:
    """Compute step-to-step gradient and update cosines across scopes and groups."""
    table = _DeviceScalarTable()
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        has_grads = name in prev_grads and name in curr_grads
        has_updates = name in prev_updates and name in curr_updates
        if not has_grads and not has_updates:
            continue

        device = curr_updates[name].device if has_updates else curr_grads[name].device
        zero = torch.zeros((), dtype=torch.float64, device=device)
        if has_grads:
            pg64 = prev_grads[name].detach().reshape(-1).double()
            cg64 = curr_grads[name].detach().reshape(-1).double()
            pg_sq = torch.dot(pg64, pg64)
            cg_sq = torch.dot(cg64, cg64)
            g_dot = torch.dot(pg64, cg64)
        else:
            pg_sq = cg_sq = g_dot = zero
        if has_updates:
            pu64 = prev_updates[name].detach().reshape(-1).double()
            cu64 = curr_updates[name].detach().reshape(-1).double()
            pu_sq = torch.dot(pu64, pu64)
            cu_sq = torch.dot(cu64, cu64)
            u_dot = torch.dot(pu64, cu64)
        else:
            pu_sq = cu_sq = u_dot = zero

        buckets = ["diagnostics"]
        opt_name = optimizer_by_param.get(id(parameter))
        if opt_name is not None:
            buckets.append(f"momentum/{opt_name}")
        for grp in parameter_functional_groups(name):
            buckets.append(f"parameter_groups/{grp}")

        for bucket in buckets:
            table.add(
                bucket,
                count=parameter.numel(),
                pg_sq=pg_sq,
                cg_sq=cg_sq,
                g_dot=g_dot,
                pu_sq=pu_sq,
                cu_sq=cu_sq,
                u_dot=u_dot,
            )

    metrics: dict[str, float] = {}
    for bucket, vals in table.resolve().items():
        if table.counts(bucket) <= 0:
            continue
        pg_norm = math.sqrt(max(0.0, vals["pg_sq"]))
        cg_norm = math.sqrt(max(0.0, vals["cg_sq"]))
        pu_norm = math.sqrt(max(0.0, vals["pu_sq"]))
        cu_norm = math.sqrt(max(0.0, vals["cu_sq"]))
        metrics[f"{bucket}/consecutive_grad_cosine"] = _clamp_cos(vals["g_dot"], pg_norm, cg_norm)
        metrics[f"{bucket}/consecutive_update_cosine"] = _clamp_cos(vals["u_dot"], pu_norm, cu_norm)
    return metrics


@torch.no_grad()
def compute_directional_eos_metrics(
    *,
    loss_before: float,
    loss_after: float,
    g_before: Mapping[str, torch.Tensor],
    g_after: Mapping[str, torch.Tensor],
    deltas: Mapping[str, torch.Tensor],
    optimizer_by_param: Mapping[int, str],
    named_parameters: Iterable[tuple[str, torch.nn.Parameter]],
) -> dict[str, float]:
    """Compute same-batch directional EoS overshoot and curvature metrics."""
    table = _DeviceScalarTable()
    for name, parameter in named_parameters:
        if not parameter.requires_grad:
            continue
        if name not in g_before or name not in g_after or name not in deltas:
            continue
        gb64 = g_before[name].detach().reshape(-1).double()
        ga64 = g_after[name].detach().reshape(-1).double()
        d64 = deltas[name].detach().reshape(-1).double()
        dg64 = ga64 - gb64

        d_sq = torch.dot(d64, d64)
        gb_sq = torch.dot(gb64, gb64)
        ga_sq = torch.dot(ga64, ga64)
        gb_dot_ga = torch.dot(gb64, ga64)
        gb_dot_d = torch.dot(gb64, d64)
        dg_dot_d = torch.dot(dg64, d64)

        buckets = ["eos"]
        opt_name = optimizer_by_param.get(id(parameter))
        if opt_name is not None:
            buckets.append(f"eos/optimizers/{opt_name}")
        for grp in parameter_functional_groups(name):
            buckets.append(f"eos/groups/{grp}")

        for bucket in buckets:
            table.add(
                bucket,
                count=parameter.numel(),
                d_sq=d_sq,
                gb_sq=gb_sq,
                ga_sq=ga_sq,
                gb_dot_ga=gb_dot_ga,
                gb_dot_d=gb_dot_d,
                dg_dot_d=dg_dot_d,
            )

    resolved = table.resolve()
    metrics: dict[str, float] = {}
    if "eos" in resolved:
        metrics["eos/same_batch_loss_before"] = float(loss_before)
        metrics["eos/same_batch_loss_after"] = float(loss_after)
        metrics["eos/same_batch_loss_delta"] = float(loss_after - loss_before)

    for bucket, vals in resolved.items():
        if table.counts(bucket) <= 0:
            continue
        descent = -vals["gb_dot_d"]
        d_sq = vals["d_sq"]
        dg_dot_d = vals["dg_dot_d"]
        gb_norm = math.sqrt(max(0.0, vals["gb_sq"]))
        ga_norm = math.sqrt(max(0.0, vals["ga_sq"]))

        if math.isfinite(descent):
            metrics[f"{bucket}/first_order_descent"] = descent
        if d_sq > 1e-24 and math.isfinite(dg_dot_d):
            s_dir = dg_dot_d / d_sq
            if math.isfinite(s_dir):
                metrics[f"{bucket}/directional_sharpness"] = s_dir
        if math.isfinite(descent) and abs(descent) > 1e-12:
            if math.isfinite(dg_dot_d):
                s_pre = dg_dot_d / descent
                if math.isfinite(s_pre):
                    metrics[f"{bucket}/preconditioned_directional_sharpness"] = s_pre
            if bucket == "eos":
                kappa = 2.0 * (1.0 - (loss_before - loss_after) / descent)
                if math.isfinite(kappa):
                    metrics["eos/taylor_overshoot_ratio"] = kappa
        metrics[f"{bucket}/same_batch_grad_cosine"] = _clamp_cos(vals["gb_dot_ga"], gb_norm, ga_norm)
    return metrics


def _power_iterate_block(
    *,
    block_name: str,
    indices: list[int],
    trainable: list[torch.nn.Parameter],
    orig_params: list[torch.Tensor],
    g_base: list[torch.Tensor],
    probe_grads_fn: Any,
    device: torch.device,
    power_iters: int,
    seed: int,
    block_offset: int,
    warm_vecs: MutableMapping[str, list[torch.Tensor]] | None,
    precond_inv_sqrt: list[torch.Tensor] | None = None,
) -> float | None:
    if not indices:
        return None
    block_orig = [orig_params[idx] for idx in indices]
    if warm_vecs is not None and block_name in warm_vecs and len(warm_vecs[block_name]) == len(indices):
        u = [
            v.to(device=device, dtype=p.dtype).clone()
            for v, p in zip(warm_vecs[block_name], block_orig)
        ]
    else:
        gen = torch.Generator(device=device).manual_seed(seed + 100003 + block_offset)
        u = [torch.randn(p.shape, generator=gen, device=device, dtype=p.dtype) for p in block_orig]

    with torch.no_grad():
        u_norm_t = torch.stack([v.double().square().sum() for v in u]).sum().sqrt()
        u_norm = float(u_norm_t.item())
        if not math.isfinite(u_norm) or u_norm <= 0.0:
            return None
        for v in u:
            v.div_(u_norm)
        theta_norm = float(
            torch.stack([orig.double().square().sum() for orig in block_orig]).sum().sqrt().item()
        )

    rayleigh: float | None = None
    for _ in range(power_iters):
        with torch.no_grad():
            if precond_inv_sqrt is not None:
                q = [scale * v for scale, v in zip(precond_inv_sqrt, u)]
                q_norm = float(
                    torch.stack([vec.double().square().sum() for vec in q]).sum().sqrt().item()
                )
            else:
                q = u
                q_norm = 1.0
            if not math.isfinite(q_norm) or q_norm <= 0.0:
                return None
            eps = 1e-3 * max(theta_norm, 1e-3) / max(q_norm, 1e-12)
            for idx, q_vec in zip(indices, q):
                trainable[idx].copy_(orig_params[idx] + eps * q_vec)

        g_pert = probe_grads_fn()

        with torch.no_grad():
            for idx in indices:
                trainable[idx].copy_(orig_params[idx])
            hvp: list[torch.Tensor] = []
            for k, idx in enumerate(indices):
                hv = (g_pert[idx] - g_base[idx]) / eps
                if precond_inv_sqrt is not None:
                    hv = precond_inv_sqrt[k] * hv
                hvp.append(hv)
            dot_val = float(
                torch.stack([torch.dot(v.reshape(-1).double(), hv.reshape(-1).double()) for v, hv in zip(u, hvp)]).sum().item()
            )
            h_norm = float(
                torch.stack([hv.double().square().sum() for hv in hvp]).sum().sqrt().item()
            )
            if not math.isfinite(dot_val) or not math.isfinite(h_norm) or h_norm <= 0.0:
                break
            rayleigh = dot_val
            u = [hv / h_norm for hv in hvp]

    if warm_vecs is not None and rayleigh is not None and math.isfinite(rayleigh):
        warm_vecs[block_name] = [v.detach().clone() for v in u]
    return rayleigh if (rayleigh is not None and math.isfinite(rayleigh)) else None


def compute_hessian_sharpness(
    model: torch.nn.Module,
    optimizers: Mapping[str, torch.optim.Optimizer],
    optimizer_by_param: Mapping[int, str],
    probe_batch: tuple[torch.Tensor, torch.Tensor],
    *,
    distributed: DistributedContext,
    power_iters: int = 10,
    seed: int = 42,
    warm_vecs: MutableMapping[str, list[torch.Tensor]] | None = None,
    z_loss_coefficient: float = 0.0,
) -> dict[str, float]:
    """Estimate top Hessian eigenvalues (global, Muon, preconditioned AdamW) via finite-diff HVP."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        return {}
    device = distributed.device
    probe_inputs = probe_batch[0].to(device)
    probe_targets = probe_batch[1].to(device)

    was_training = model.training
    model.eval()
    with torch.no_grad():
        orig_params = [p.detach().clone() for p in trainable]

    def probe_grads() -> list[torch.Tensor]:
        model.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=False):
            logits = model(probe_inputs)
            loss = F.cross_entropy(logits.flatten(0, 1), probe_targets.flatten())
            if z_loss_coefficient:
                z_loss = logits.float().logsumexp(dim=-1).square().mean()
                loss = loss + z_loss_coefficient * z_loss
        loss.backward()
        grads = [
            (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p))
            for p in trainable
        ]
        all_reduce_tensors_avg(grads, distributed)
        return grads

    metrics: dict[str, float] = {}
    try:
        g_base = probe_grads()

        all_indices = list(range(len(trainable)))
        lambda_all = _power_iterate_block(
            block_name="all",
            indices=all_indices,
            trainable=trainable,
            orig_params=orig_params,
            g_base=g_base,
            probe_grads_fn=probe_grads,
            device=device,
            power_iters=power_iters,
            seed=seed,
            block_offset=0,
            warm_vecs=warm_vecs,
        )
        if lambda_all is not None:
            metrics["eos/hessian_lambda_max"] = lambda_all

        if "muon" in optimizers:
            muon_indices = [
                idx for idx, p in enumerate(trainable) if optimizer_by_param.get(id(p)) == "muon"
            ]
            lambda_muon = _power_iterate_block(
                block_name="muon",
                indices=muon_indices,
                trainable=trainable,
                orig_params=orig_params,
                g_base=g_base,
                probe_grads_fn=probe_grads,
                device=device,
                power_iters=power_iters,
                seed=seed,
                block_offset=1,
                warm_vecs=warm_vecs,
            )
            if lambda_muon is not None:
                metrics["eos/hessian_muon_lambda_max"] = lambda_muon

        adamw_opt = optimizers.get("adamw")
        if adamw_opt is not None:
            adamw_indices = [
                idx for idx, p in enumerate(trainable) if optimizer_by_param.get(id(p)) == "adamw"
            ]
            if adamw_indices:
                base_lr = _as_float(adamw_opt.param_groups[0]["lr"])
                base_beta1 = float(adamw_opt.param_groups[0]["betas"][0])
                param_group_map: dict[int, dict[str, Any]] = {
                    id(p): group for group in adamw_opt.param_groups for p in group["params"]
                }
                precond_inv_sqrt: list[torch.Tensor] = []
                with torch.no_grad():
                    for idx in adamw_indices:
                        p = trainable[idx]
                        group = param_group_map[id(p)]
                        state = adamw_opt.state.get(p)
                        if state and "exp_avg_sq" in state and "step" in state:
                            _, beta2 = group["betas"]
                            eps_adam = float(group["eps"])
                            group_lr = _as_float(group["lr"])
                            lr_ratio = (group_lr / base_lr) if base_lr > 0.0 else 1.0
                            step_raw = state["step"]
                            step_t = (
                                step_raw.double()
                                if isinstance(step_raw, torch.Tensor)
                                else torch.tensor(float(step_raw), dtype=torch.float64, device=device)
                            )
                            bc2 = (
                                1.0 - torch.pow(torch.tensor(beta2, dtype=torch.float64, device=device), step_t)
                            ).clamp(min=1e-12)
                            v_hat = (state["exp_avg_sq"].detach().double() / bc2).clamp(min=0.0)
                            precond = v_hat.sqrt() + eps_adam
                            scale = (precond.rsqrt() * math.sqrt(max(lr_ratio, 0.0))).to(dtype=p.dtype)
                            precond_inv_sqrt.append(scale)
                        else:
                            precond_inv_sqrt.append(torch.ones_like(p))

                lambda_adamw_pre = _power_iterate_block(
                    block_name="adamw",
                    indices=adamw_indices,
                    trainable=trainable,
                    orig_params=orig_params,
                    g_base=g_base,
                    probe_grads_fn=probe_grads,
                    device=device,
                    power_iters=power_iters,
                    seed=seed,
                    block_offset=2,
                    warm_vecs=warm_vecs,
                    precond_inv_sqrt=precond_inv_sqrt,
                )
                if lambda_adamw_pre is not None:
                    metrics["eos/hessian_adamw_precond_lambda_max"] = lambda_adamw_pre
                if base_lr > 0.0 and math.isfinite(base_lr) and base_beta1 < 1.0:
                    threshold = 2.0 * (1.0 + base_beta1) / (base_lr * (1.0 - base_beta1))
                    if math.isfinite(threshold) and threshold > 0.0:
                        metrics["eos/adamw_aeos_threshold"] = threshold
                        if lambda_adamw_pre is not None:
                            metrics["eos/adamw_precond_sharpness_ratio"] = lambda_adamw_pre / threshold
    finally:
        with torch.no_grad():
            for p, orig in zip(trainable, orig_params):
                p.copy_(orig)
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    return metrics


@torch.no_grad()
def compute_activation_and_sink_diagnostics(
    model: torch.nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    *,
    prev_hidden: Sequence[torch.Tensor] | None = None,
    init_hidden: Sequence[torch.Tensor] | None = None,
    bos_id: int = 1,
) -> tuple[dict[str, float], list[torch.Tensor]]:
    """Run an eager probe pass for coordinate-check, residual growth, and attention sinks."""
    first_param = next(model.parameters(), None)
    if first_param is None:
        return {}, []
    device = first_param.device
    inputs = batch[0].to(device)
    batch_size, seq_len = inputs.shape
    if batch_size <= 0 or seq_len <= 0:
        return {}, []

    residual_kind = getattr(model, "residual_kind", "standard")
    n_blocks = len(model.layers)
    hidden_slots: list[torch.Tensor | None] = [None] * (n_blocks + 1)
    attn_inputs: list[torch.Tensor | None] = [None] * n_blocks
    attn_outs: list[torch.Tensor | None] = [None] * n_blocks
    ffn_outs: list[torch.Tensor | None] = [None] * n_blocks
    handles: list[Any] = []

    def _capture_hidden(idx: int, reduce_streams: bool = False):
        def _hook(_mod: torch.nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
            tensor = output.detach()
            if reduce_streams and tensor.ndim == 4:
                tensor = tensor.mean(dim=-2)
            hidden_slots[idx] = tensor

        return _hook

    def _capture_sublayer(
        in_list: list[torch.Tensor | None] | None,
        out_list: list[torch.Tensor | None] | None,
        idx: int,
    ):
        def _hook(_mod: torch.nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
            if in_list is not None and args:
                in_list[idx] = args[0].detach()
            if out_list is not None:
                out_list[idx] = output.detach()

        return _hook

    was_training = model.training
    model.eval()
    try:
        handles.append(model.embeddings.register_forward_hook(_capture_hidden(0)))
        for idx, layer in enumerate(model.layers):
            handles.append(layer.attn.register_forward_hook(_capture_sublayer(attn_inputs, None, idx)))
            attn_out_mod = getattr(layer, "post_attn_norm", layer.attn)
            ffn_out_mod = getattr(layer, "post_ffn_norm", layer.ffn)
            handles.append(attn_out_mod.register_forward_hook(_capture_sublayer(None, attn_outs, idx)))
            handles.append(ffn_out_mod.register_forward_hook(_capture_sublayer(None, ffn_outs, idx)))
            if residual_kind == "standard":
                handles.append(layer.register_forward_hook(_capture_hidden(idx + 1)))
            elif residual_kind == "mhc":
                handles.append(model.mhc_ffn_layers[idx].register_forward_hook(_capture_hidden(idx + 1, reduce_streams=True)))
        if residual_kind == "block_attnres":
            for idx in range(1, n_blocks):
                handles.append(model.attnres_attn_gates[idx].register_forward_hook(_capture_hidden(idx)))
            handles.append(model.attnres_final_gate.register_forward_hook(_capture_hidden(n_blocks)))

        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(inputs)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    hidden_states = [slot for slot in hidden_slots if slot is not None]
    metrics: dict[str, float] = {}
    layer_rms: list[float] = []
    spikiness_vals: list[float] = []
    coord_slices: list[torch.Tensor] = []

    slice_b = min(2, batch_size)
    slice_s = min(256, seq_len)
    for idx, h in enumerate(hidden_states):
        h_f = h.float()
        rms_val = float(h_f.square().mean().sqrt().item())
        max_abs = float(h_f.abs().max().item())
        layer_rms.append(rms_val)
        spikiness_vals.append(max_abs / max(rms_val, 1e-12))
        metrics[f"activation/layer_{idx}/rms"] = rms_val
        coord_slices.append(h_f[:slice_b, :slice_s, :].cpu())

    if layer_rms:
        metrics["activation/residual_growth_ratio"] = layer_rms[-1] / max(layer_rms[0], 1e-12)
        metrics["activation/max_spikiness"] = max(spikiness_vals)

    sub_ratios: list[float] = []
    for idx in range(min(n_blocks, len(layer_rms))):
        a_out = attn_outs[idx]
        f_out = ffn_outs[idx]
        if a_out is not None and f_out is not None:
            a_rms = float(a_out.float().square().mean().sqrt().item())
            f_rms = float(f_out.float().square().mean().sqrt().item())
            sub_ratios.append(0.5 * (a_rms + f_rms) / max(layer_rms[idx], 1e-12))
    if sub_ratios:
        metrics["activation/mean_sublayer_ratio"] = sum(sub_ratios) / len(sub_ratios)

    if prev_hidden is not None and len(prev_hidden) == len(coord_slices) and all(
        c.shape == p.shape for c, p in zip(coord_slices, prev_hidden)
    ):
        step_ratios = [
            float((c - p).square().mean().sqrt().item()) / max(float(p.square().mean().sqrt().item()), 1e-12)
            for c, p in zip(coord_slices, prev_hidden)
        ]
        if step_ratios:
            metrics["coord_check/step_delta_h_ratio_mean"] = sum(step_ratios) / len(step_ratios)

    if init_hidden is not None and len(init_hidden) == len(coord_slices) and all(
        c.shape == i0.shape for c, i0 in zip(coord_slices, init_hidden)
    ):
        cum_ratios = [
            float((c - i0).square().mean().sqrt().item()) / max(float(i0.square().mean().sqrt().item()), 1e-12)
            for c, i0 in zip(coord_slices, init_hidden)
        ]
        if cum_ratios:
            metrics["coord_check/cum_delta_h_ratio_mean"] = sum(cum_ratios) / len(cum_ratios)
            metrics["coord_check/layer_0/cum_delta_h_ratio"] = cum_ratios[0]
            metrics["coord_check/layer_mid/cum_delta_h_ratio"] = cum_ratios[len(cum_ratios) // 2]
            metrics["coord_check/layer_last/cum_delta_h_ratio"] = cum_ratios[-1]

    logits_f = logits.float()
    logits_centered = logits_f - logits_f.mean(dim=-1, keepdim=True)
    metrics["activation/logits_rms"] = float(logits_f.square().mean().sqrt().item())
    metrics["activation/logits_centered_rms"] = float(logits_centered.square().mean().sqrt().item())
    metrics["activation/logits_max_abs"] = float(logits_f.abs().max().item())
    metrics["activation/logits_logsumexp_mean"] = float(torch.logsumexp(logits_f, dim=-1).mean().item())

    small_inputs = inputs[:slice_b]
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1,
    )
    bos_positions = [
        (b_idx, k_idx)
        for b_idx in range(slice_b)
        for k_idx in range(1, seq_len - 1)
        if int(small_inputs[b_idx, k_idx].item()) == bos_id
    ]
    layer_max_logits: list[float] = []
    pos0_head_means: list[torch.Tensor] = []
    vnorm_ratios: list[float] = []
    bos_masses: list[float] = []

    model.eval()
    try:
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            for idx, layer in enumerate(model.layers):
                x_attn = attn_inputs[idx]
                if x_attn is None:
                    continue
                attn_mod = layer.attn
                q, k, v = attn_mod.project_qkv(x_attn[:slice_b])
                num_heads = q.size(1)
                num_kv_heads = k.size(1)
                k_exp = k.repeat_interleave(num_heads // num_kv_heads, dim=1) if num_kv_heads != num_heads else k
                scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) / math.sqrt(q.size(-1))
                masked_scores = scores.masked_fill(causal_mask, float("-inf"))
                max_logit = float(scores.masked_fill(causal_mask, 0.0).abs().max().item())
                layer_max_logits.append(max_logit)
                if seq_len >= 2:
                    probs = F.softmax(masked_scores, dim=-1)
                    pos0_head_means.append(probs[:, :, 1:, 0].mean(dim=(0, 2)).cpu())
                    v_norms = v.float().norm(dim=-1)
                    v_pos0 = float(v_norms[:, :, 0].mean().item())
                    v_med = float(v_norms[:, :, 1:].median().item())
                    vnorm_ratios.append(v_pos0 / max(v_med, 1e-12))
                    for b_idx, k_idx in bos_positions:
                        bos_masses.append(float(probs[b_idx, :, k_idx + 1 :, k_idx].mean().item()))
    finally:
        model.train(was_training)

    if layer_max_logits:
        metrics["attention/max_logit_global"] = max(layer_max_logits)
        metrics["attention/max_logit_layer_0"] = layer_max_logits[0]
        metrics["attention/max_logit_layer_mid"] = layer_max_logits[len(layer_max_logits) // 2]
        metrics["attention/max_logit_layer_last"] = layer_max_logits[-1]
    if pos0_head_means:
        all_heads = torch.cat(pos0_head_means, dim=0)
        metrics["attention/sink_pos0_mean"] = float(all_heads.mean().item())
        metrics["attention/sink_head_frac_0.1"] = float((all_heads > 0.1).float().mean().item())
        metrics["attention/sink_head_frac_0.3"] = float((all_heads > 0.3).float().mean().item())
    if vnorm_ratios:
        metrics["attention/sink_vnorm_ratio"] = sum(vnorm_ratios) / len(vnorm_ratios)
    if bos_masses:
        metrics["attention/bos_midseq_mass"] = sum(bos_masses) / len(bos_masses)

    return metrics, coord_slices
