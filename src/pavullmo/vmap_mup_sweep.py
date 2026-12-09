"""Vectorized muP & hyperparameter grid sweeps via torch.func.vmap."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import dataclasses
import gc
import json
import math
from pathlib import Path
import random
import time
import tomllib
from typing import Any

import torch
from torch.func import functional_call, grad_and_value, vmap
import torch.nn.functional as F

from components.data import TokenBlockDataset
from components.optimizer import _adjust_lr, _batched_newton_schulz_wide
from config import ModelConfig, OptimizerConfig, PretrainingConfig, ScheduleConfig
from model import DecoderTransformer
from pavullmo.pretrain import _config_path
from scaling.fit_scaling import exact_flops_per_token

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
SUPPORTED_MODES = ("match_rms_adamw", "original", "spectral_mup", "muon_hyperball", "adamw")


@dataclasses.dataclass(frozen=True)
class SweepPoint:
    """One hyperparameter configuration inside a vectorized sweep ensemble."""

    lr: float
    mwd: float
    mlr: float
    nlm: float
    awd: float


@dataclasses.dataclass(frozen=True)
class ArchitectureSpec:
    """Resolved model architecture plus label for one sweep ladder entry."""

    label: str
    model_config: ModelConfig


def _parse_float_list(raw: str) -> list[float]:
    values = [float(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError(f"expected non-empty float list, got {raw!r}")
    return values


def _parse_int_list(raw: str) -> list[int]:
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError(f"expected non-empty int list, got {raw!r}")
    return values


def _parse_str_list(raw: str) -> list[str]:
    values = [item.strip() for item in raw.split(",") if item.strip()]
    if not values:
        raise ValueError(f"expected non-empty string list, got {raw!r}")
    return values


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run vectorized torch.func.vmap muP and hyperparameter grid sweeps.",
    )
    parser.add_argument(
        "--presets",
        default="",
        help="Optional comma-separated bundled preset names/paths (e.g. olmicro_10m_config,olmicro_25m_config)",
    )
    parser.add_argument(
        "--widths",
        default="256,512,768",
        help="Comma-separated embedding widths when --presets is omitted (default: 256,512,768)",
    )
    parser.add_argument("--n-blocks", type=int, default=4, help="Transformer block count for --widths (default: 4)")
    parser.add_argument("--head-dim", type=int, default=128, help="Attention head dimension for --widths (default: 128)")
    parser.add_argument("--ffn-mult", type=float, default=8.0, help="FFN multiplier rounded to 64 for --widths (default: 8.0)")
    parser.add_argument("--num-kv-ratio", type=int, default=2, help="GQA ratio attn_heads // kv_heads for --widths (default: 2)")
    parser.add_argument("--vocab-size", type=int, default=0, help="Override vocab size (0 = metadata/preset/16384 default)")
    parser.add_argument("--seq-len", type=int, default=1024, help="Sequence length (default: 1024)")
    parser.add_argument(
        "--residual-kind",
        choices=("standard", "block_attnres", "mhc"),
        default="standard",
        help="Residual topology (default: standard)",
    )
    parser.add_argument("--attnres-blocks", type=int, default=6, help="Block AttnRes block count")
    parser.add_argument("--mhc-streams", type=int, default=4, help="mHC stream count")
    parser.add_argument("--mhc-sinkhorn-iters", type=int, default=20, help="mHC Sinkhorn iterations")
    parser.add_argument("--init-std", type=float, default=0.02, help="Initialization std (default: 0.02)")
    parser.add_argument(
        "--lrs",
        default="0.002,0.004,0.008,0.012,0.016,0.024,0.032",
        help="Comma-separated base learning rates",
    )
    parser.add_argument("--adamw-lrs", default="", help="Optional separate LR list for pure adamw mode")
    parser.add_argument("--mwds", default="0.05", help="Comma-separated Muon weight decays")
    parser.add_argument(
        "--eta-lambda-const",
        type=float,
        default=0.0,
        help="If >0, derive mwd = eta_lambda_const / lr per LR instead of Cartesian product with --mwds",
    )
    parser.add_argument("--mlrs", default="1.0", help="Comma-separated muon.lr_multiplier values")
    parser.add_argument("--nlms", default="1.0", help="Comma-separated norm_lr_multiplier values")
    parser.add_argument("--adamw-wd", type=float, default=0.05, help="AdamW decoupled weight decay for pure adamw mode")
    parser.add_argument(
        "--modes",
        default="match_rms_adamw,spectral_mup,muon_hyperball,adamw",
        help="Comma-separated parameterization/optimizer modes",
    )
    parser.add_argument("--steps", type=int, default=200, help="Optimizer steps per ensemble run (default: 200)")
    parser.add_argument("--warmup-steps", type=int, default=0, help="Warmup steps (0 = auto min(20, max(1, steps//10)))")
    parser.add_argument("--decay-fraction", type=float, default=0.2, help="WSD cooldown fraction (default: 0.2)")
    parser.add_argument("--batch-size", type=int, default=8, help="Global microbatch size (default: 8)")
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps (default: 1)")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm (default: 1.0)")
    parser.add_argument("--val-batches", type=int, default=16, help="Validation batches per evaluation (default: 16)")
    parser.add_argument("--vmap-chunk", type=int, default=0, help="Optional vmap chunk_size along sweep dim (0 = all)")
    parser.add_argument("--dataset", type=Path, help="Optional tokenized training artifact directory")
    parser.add_argument("--val-dataset", type=Path, help="Optional tokenized validation artifact directory")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed (default: 42)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="Execution device")
    parser.add_argument("--bf16", choices=("auto", "on", "off"), default="auto", help="BF16 autocast toggle")
    parser.add_argument("--out-csv", type=Path, help="Optional CSV output path")
    parser.add_argument("--out-json", type=Path, help="Optional JSON output path")
    return parser.parse_args(argv)


def _select_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _use_bf16(choice: str, device: torch.device) -> bool:
    if choice == "on":
        return True
    if choice == "off":
        return False
    return device.type == "cuda" and torch.cuda.is_bf16_supported()


def _infer_vocab_size(args: argparse.Namespace) -> int:
    if args.vocab_size > 0:
        return int(args.vocab_size)
    if args.dataset is not None:
        meta = json.loads((args.dataset.expanduser() / "metadata.json").read_text(encoding="utf-8"))
        return int(meta.get("tokenizer", {}).get("vocab_size", 16384))
    return 16384 if args.presets.strip() else 4096


def _resolve_architectures(args: argparse.Namespace, *, vocab_size: int) -> list[ArchitectureSpec]:
    preset_items = [item.strip() for item in args.presets.split(",") if item.strip()]
    specs: list[ArchitectureSpec] = []
    if preset_items:
        for preset in preset_items:
            resolved = _config_path(preset)
            raw_toml = tomllib.loads(resolved.read_text(encoding="utf-8"))
            raw_model = dict(raw_toml.get("model", {}))
            cfg = PretrainingConfig.load(resolved, overrides={"name": "vmap_tmp"})
            m = cfg.model
            model_cfg = ModelConfig(
                vocab_size=args.vocab_size if args.vocab_size > 0 else (
                    m.vocab_size if "vocab_size" in raw_model else vocab_size
                ),
                n_blocks=m.n_blocks,
                embed_dim=m.embed_dim,
                attn_heads=m.attn_heads,
                num_kv_heads=m.num_kv_heads,
                ffn_dim=m.ffn_dim,
                seq_len=args.seq_len if args.seq_len > 0 else m.seq_len,
                dropout=0.0,
                rope_base=m.rope_base,
                initialization="gpt_scaled" if "initialization" not in raw_model else m.initialization,
                initialization_std=args.init_std if "initialization_std" not in raw_model else m.initialization_std,
                qk_norm=True if "qk_norm" not in raw_model else m.qk_norm,
                split_qkv_projections=True if "split_qkv_projections" not in raw_model else m.split_qkv_projections,
                canon_layers=m.canon_layers,
                attn_bias=m.attn_bias,
                canon_kernel_size=m.canon_kernel_size,
                residual_kind=args.residual_kind,
                attnres_blocks=min(args.attnres_blocks, m.n_blocks) if args.residual_kind == "block_attnres" else m.attnres_blocks,
                mhc_streams=args.mhc_streams,
                mhc_sinkhorn_iters=args.mhc_sinkhorn_iters,
            )
            label = resolved.stem.removesuffix("_config")
            specs.append(ArchitectureSpec(label=label, model_config=model_cfg))
        return specs

    for width in _parse_int_list(args.widths):
        if width % args.head_dim != 0:
            raise ValueError(f"width={width} must be divisible by --head-dim={args.head_dim}")
        attn_heads = width // args.head_dim
        if args.num_kv_ratio <= 0 or attn_heads % args.num_kv_ratio != 0:
            raise ValueError(
                f"attn_heads={attn_heads} must divide cleanly by --num-kv-ratio={args.num_kv_ratio}",
            )
        num_kv_heads = attn_heads // args.num_kv_ratio
        ffn_dim = max(64, int(round((width * args.ffn_mult) / 64.0) * 64))
        model_cfg = ModelConfig(
            vocab_size=vocab_size,
            n_blocks=args.n_blocks,
            embed_dim=width,
            attn_heads=attn_heads,
            num_kv_heads=num_kv_heads,
            ffn_dim=ffn_dim,
            seq_len=args.seq_len,
            dropout=0.0,
            initialization="gpt_scaled",
            initialization_std=args.init_std,
            qk_norm=True,
            split_qkv_projections=True,
            canon_layers=False,
            residual_kind=args.residual_kind,
            attnres_blocks=min(args.attnres_blocks, args.n_blocks),
            mhc_streams=args.mhc_streams,
            mhc_sinkhorn_iters=args.mhc_sinkhorn_iters,
        )
        specs.append(ArchitectureSpec(label=f"w{width}", model_config=model_cfg))
    return specs


def _build_grid_points(args: argparse.Namespace, *, mode: str) -> list[SweepPoint]:
    lrs = _parse_float_list(args.adamw_lrs) if (mode == "adamw" and args.adamw_lrs.strip()) else _parse_float_list(args.lrs)
    nlms = _parse_float_list(args.nlms)
    if mode == "adamw":
        points = [
            SweepPoint(lr=lr, mwd=0.0, mlr=1.0, nlm=nlm, awd=float(args.adamw_wd))
            for lr in lrs
            for nlm in nlms
        ]
        return points

    mlrs = _parse_float_list(args.mlrs)
    if mode == "muon_hyperball":
        mwds = [0.0]
        use_const = False
    else:
        mwds = _parse_float_list(args.mwds)
        use_const = args.eta_lambda_const > 0.0

    points = []
    for lr in lrs:
        lr_mwds = [float(args.eta_lambda_const) / lr] if use_const else mwds
        for mwd in lr_mwds:
            for mlr in mlrs:
                for nlm in nlms:
                    points.append(
                        SweepPoint(lr=lr, mwd=float(mwd), mlr=float(mlr), nlm=float(nlm), awd=0.0),
                    )
    return points


def _build_synthetic_batches(
    *,
    vocab_size: int,
    count: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator().manual_seed(seed)
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
    probs = ranks.pow(-1.05)
    probs = probs / probs.sum()
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(count):
        sampled = torch.multinomial(
            probs.expand(batch_size * (seq_len + 1), -1),
            num_samples=1,
            replacement=True,
            generator=gen,
        ).view(batch_size, seq_len + 1)
        sampled[:, 0] = 1
        batches.append((sampled[:, :-1].contiguous(), sampled[:, 1:].contiguous()))
    return batches


def _load_batches(
    *,
    train_dir: Path | None,
    val_dir: Path | None,
    train_steps: int,
    grad_accum_steps: int,
    val_batches: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    total_train_micro = train_steps * grad_accum_steps
    if train_dir is None:
        train_list = _build_synthetic_batches(
            vocab_size=vocab_size, count=total_train_micro, batch_size=batch_size, seq_len=seq_len, seed=seed,
        )
        val_list = _build_synthetic_batches(
            vocab_size=vocab_size, count=max(1, val_batches), batch_size=batch_size, seq_len=seq_len, seed=seed + 10_000,
        )
        return train_list, val_list

    train_ds = TokenBlockDataset(train_dir.expanduser(), seq_len)
    if len(train_ds) <= 0:
        raise RuntimeError(f"training dataset contains zero blocks: {train_dir}")
    if val_dir is not None:
        val_ds = TokenBlockDataset(val_dir.expanduser(), seq_len)
        val_offset = 0
    else:
        val_ds = train_ds
        val_offset = max(0, len(train_ds) - max(1, val_batches) * batch_size)

    def _slice_dataset(ds: TokenBlockDataset, n_batches: int, start_idx: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out: list[tuple[torch.Tensor, torch.Tensor]] = []
        cursor = start_idx
        total = len(ds)
        for _ in range(n_batches):
            xs: list[torch.Tensor] = []
            ys: list[torch.Tensor] = []
            for _b in range(batch_size):
                x, y = ds[cursor % total]
                xs.append(x)
                ys.append(y)
                cursor += 1
            out.append((torch.stack(xs), torch.stack(ys)))
        return out

    return _slice_dataset(train_ds, total_train_micro, 0), _slice_dataset(val_ds, max(1, val_batches), val_offset)


def _classify_parameters(
    model: torch.nn.Module, *, opt_kind: str, decay_embeddings: bool = False,
) -> dict[str, str]:
    """Return param_name -> role matching components.optimizer._parameter_groups."""
    embeddings = {
        id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding)
        for p in m.parameters(recurse=False)
    }
    norms = {
        id(p) for m in model.modules() if isinstance(m, (torch.nn.RMSNorm, torch.nn.LayerNorm))
        for p in m.parameters(recurse=False)
    }
    roles: dict[str, str] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_embedding = id(param) in embeddings or name == "embeddings.weight"
        is_residual_ctrl = (
            "mhc_" in name or ".mhc" in name or "attnres_" in name or ".attnres" in name
        )
        if id(param) in norms or "_norm." in name or name == "norm.weight":
            roles[name] = "adamw_norm"
        elif is_residual_ctrl:
            roles[name] = "adamw_no_decay"
        elif is_embedding:
            roles[name] = "adamw_decay" if decay_embeddings else "adamw_no_decay"
        elif opt_kind == "muon_adamw" and param.ndim == 2:
            roles[name] = "muon"
        elif param.ndim >= 2:
            roles[name] = "adamw_decay"
        else:
            roles[name] = "adamw_no_decay"
    return roles


def _wsd_multiplier(step: int, *, total_steps: int, warmup_steps: int, decay_fraction: float) -> float:
    """Match components.optimizer._build_schedule exact WSD step multiplier."""
    post_warmup = total_steps - warmup_steps
    decay_steps = max(1, math.ceil(post_warmup * decay_fraction))
    stable_steps = post_warmup - decay_steps
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_start = warmup_steps + stable_steps
    if step < decay_start:
        return 1.0
    if decay_steps == 1:
        return 0.0
    progress = (step - decay_start) / (decay_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    return 1.0 - progress


def _eval_ensemble_loss(
    eval_fn: Any,
    params: dict[str, torch.Tensor],
    buffers: dict[str, torch.Tensor],
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
) -> torch.Tensor:
    total: torch.Tensor | None = None
    with torch.no_grad():
        for bx, by in batches:
            x_dev = bx.to(device, non_blocking=True)
            y_dev = by.to(device, non_blocking=True)
            losses = eval_fn(params, buffers, x_dev, y_dev)
            total = losses if total is None else (total + losses)
    assert total is not None
    return total / float(len(batches))


def run_vmap_ensemble(
    *,
    arch: ArchitectureSpec,
    mode: str,
    grid: list[SweepPoint],
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    val_batches: list[tuple[torch.Tensor, torch.Tensor]],
    steps: int,
    warmup_steps: int,
    decay_fraction: float,
    grad_accum_steps: int,
    max_grad_norm: float,
    vmap_chunk: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
) -> list[dict[str, Any]]:
    """Run one vectorized [K, ...] training + eval ensemble and return summary rows."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"unsupported mode {mode!r}; expected one of {SUPPORTED_MODES}")
    if warmup_steps >= steps:
        raise ValueError(f"warmup_steps ({warmup_steps}) must be smaller than steps ({steps})")

    K = len(grid)
    opt_kind = "adamw" if mode == "adamw" else "muon_adamw"
    adjust_lr_fn = "match_rms_adamw" if mode == "muon_hyperball" else mode
    hyperball = mode == "muon_hyperball"

    # Match trainer seeding & single shared model initialization.
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    concrete = DecoderTransformer(arch.model_config).to(device)
    total_params = sum(p.numel() for p in concrete.parameters())
    non_emb_params = total_params - concrete.embeddings.weight.numel()
    roles = _classify_parameters(concrete, opt_kind=opt_kind)
    fpt = exact_flops_per_token(arch.model_config)

    params: dict[str, torch.Tensor] = {
        name: p.detach().float().unsqueeze(0).expand(K, *p.shape).clone()
        for name, p in concrete.named_parameters()
        if p.requires_grad
    }
    buffers: dict[str, torch.Tensor] = {
        name: b.detach().unsqueeze(0).expand(K, *b.shape).clone()
        for name, b in concrete.named_buffers()
    }
    del concrete

    meta_model = DecoderTransformer(arch.model_config).to("meta")
    param_names = list(params.keys())

    # Optimizer states sized [K, ...]
    adamw_names = [n for n in param_names if roles[n] != "muon"]
    muon_names = [n for n in param_names if roles[n] == "muon"]
    adamw_exp_avg = {n: torch.zeros_like(params[n]) for n in adamw_names}
    adamw_exp_avg_sq = {n: torch.zeros_like(params[n]) for n in adamw_names}
    muon_momentum_buf = {n: torch.zeros_like(params[n]) for n in muon_names}
    muon_radii = {
        n: params[n].flatten(1).norm(dim=1)
        for n in muon_names
    } if hyperball else {}

    # Hyperparameter tensors [K]
    lr_vec = torch.tensor([p.lr for p in grid], device=device, dtype=torch.float32)
    mwd_vec = torch.tensor([p.mwd for p in grid], device=device, dtype=torch.float32)
    mlr_vec = torch.tensor([p.mlr for p in grid], device=device, dtype=torch.float32)
    nlm_vec = torch.tensor([p.nlm for p in grid], device=device, dtype=torch.float32)
    awd_vec = torch.tensor([p.awd for p in grid], device=device, dtype=torch.float32)

    beta1, beta2, adamw_eps = 0.9, 0.95, 1e-8
    muon_momentum, muon_eps, ns_steps = 0.95, 1e-7, 5

    chunk_arg = vmap_chunk if vmap_chunk > 0 else None

    def _forward_loss(p: dict[str, torch.Tensor], b: dict[str, torch.Tensor], bx: torch.Tensor, by: torch.Tensor) -> torch.Tensor:
        amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_bf16 else nullcontext()
        with amp_ctx:
            logits = functional_call(meta_model, (p, b), (bx,))
            return F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), by.reshape(-1))

    vmap_grad_val = vmap(grad_and_value(_forward_loss), in_dims=(0, 0, None, None), chunk_size=chunk_arg)
    vmap_eval = vmap(_forward_loss, in_dims=(0, 0, None, None), chunk_size=chunk_arg)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    val_init_vec = _eval_ensemble_loss(vmap_eval, params, buffers, val_batches, device=device)
    val_min_vec = val_init_vec.clone()
    val_pre_cd_vec = val_init_vec.clone()

    post_warmup = steps - warmup_steps
    decay_steps = max(1, math.ceil(post_warmup * decay_fraction))
    decay_start = warmup_steps + (post_warmup - decay_steps)
    pre_cd_step = max(0, decay_start - 1)
    mid_step = max(0, (steps // 2) - 1)
    eval_steps = {mid_step, pre_cd_step, steps - 1}

    diverged = torch.zeros(K, device=device, dtype=torch.bool)
    diverged_step = torch.full((K,), -1, device=device, dtype=torch.int64)
    clip_counts = torch.zeros(K, device=device, dtype=torch.int64)
    last_train_loss = torch.full((K,), float("nan"), device=device, dtype=torch.float32)

    t0 = time.perf_counter()
    micro_idx = 0
    for step in range(steps):
        sched_mult = _wsd_multiplier(
            step, total_steps=steps, warmup_steps=warmup_steps, decay_fraction=decay_fraction,
        )
        accum_grads: dict[str, torch.Tensor] | None = None
        step_loss = torch.zeros(K, device=device, dtype=torch.float32)

        for _ in range(grad_accum_steps):
            bx, by = train_batches[micro_idx]
            micro_idx += 1
            x_dev = bx.to(device, non_blocking=True)
            y_dev = by.to(device, non_blocking=True)
            micro_grads, micro_loss = vmap_grad_val(params, buffers, x_dev, y_dev)
            step_loss = step_loss + (micro_loss.float() / float(grad_accum_steps))
            if accum_grads is None:
                accum_grads = {n: micro_grads[n].float() / float(grad_accum_steps) for n in param_names}
            else:
                for n in param_names:
                    accum_grads[n].add_(micro_grads[n].float(), alpha=1.0 / float(grad_accum_steps))
        assert accum_grads is not None

        # Per-config global L2 norm matching clip_grad_norm_
        total_sq = torch.zeros(K, device=device, dtype=torch.float32)
        for n in param_names:
            g = accum_grads[n]
            total_sq = total_sq + g.reshape(K, -1).pow(2).sum(dim=1)
        grad_norm = total_sq.sqrt()

        finite = torch.isfinite(step_loss) & torch.isfinite(grad_norm)
        newly_div = (~diverged) & (~finite)
        if newly_div.any():
            diverged_step = torch.where(newly_div, torch.full_like(diverged_step, step + 1), diverged_step)
        diverged = diverged | (~finite)
        active = ~diverged
        active_f = active.float()
        last_train_loss = torch.where(active, step_loss, last_train_loss)

        clip_coef = (max_grad_norm / (grad_norm + 1e-6)).clamp(max=1.0)
        clip_counts = clip_counts + ((grad_norm > max_grad_norm) & active).to(torch.int64)
        clip_scale = torch.where(active, clip_coef, torch.zeros_like(clip_coef))

        eff_lr = lr_vec * sched_mult
        t_step = step + 1
        bc1 = 1.0 - (beta1 ** t_step)
        bc2 = 1.0 - (beta2 ** t_step)
        bc2_sqrt = math.sqrt(bc2)

        with torch.no_grad():
            # 1) AdamW tensors across K configs in one vectorized pass per tensor
            for n in adamw_names:
                p = params[n]
                view_shape = (K,) + (1,) * (p.ndim - 1)
                g_safe = torch.where(active.view(view_shape), accum_grads[n], torch.zeros_like(accum_grads[n]))
                g_safe = g_safe * clip_scale.view(view_shape)

                role = roles[n]
                if role == "adamw_norm":
                    grp_lr = eff_lr * nlm_vec
                    grp_wd = torch.zeros_like(eff_lr)
                elif role == "adamw_decay":
                    grp_lr = eff_lr
                    grp_wd = awd_vec
                else:
                    grp_lr = eff_lr
                    grp_wd = torch.zeros_like(eff_lr)

                grp_lr_masked = grp_lr * active_f
                decay_factor = (1.0 - grp_lr_masked * grp_wd).view(view_shape)
                p.mul_(decay_factor)

                m_buf = adamw_exp_avg[n]
                v_buf = adamw_exp_avg_sq[n]
                m_new = torch.lerp(m_buf, g_safe, 1.0 - beta1)
                v_new = beta2 * v_buf + (1.0 - beta2) * (g_safe * g_safe)
                m_buf.copy_(torch.where(active.view(view_shape), m_new, m_buf))
                v_buf.copy_(torch.where(active.view(view_shape), v_new, v_buf))

                step_size = (grp_lr_masked / bc1).view(view_shape)
                denom = (v_buf.sqrt() / bc2_sqrt).add_(adamw_eps)
                p.add_(-step_size * (m_buf / denom))

            # 2) Muon 2D matrices batched along dim 0 [K, rows, cols]
            muon_eff_lr = (eff_lr * mlr_vec) * active_f
            for n in muon_names:
                p = params[n]
                rows, cols = int(p.shape[1]), int(p.shape[2])
                view_shape = (K, 1, 1)
                g_safe = torch.where(active.view(view_shape), accum_grads[n], torch.zeros_like(accum_grads[n]))
                g_safe = g_safe * clip_scale.view(view_shape)

                m_buf = muon_momentum_buf[n]
                m_new = torch.lerp(m_buf, g_safe, 1.0 - muon_momentum)
                u_nesterov = torch.lerp(g_safe, m_new, muon_momentum)
                m_buf.copy_(torch.where(active.view(view_shape), m_new, m_buf))

                tall = rows > cols
                xs = u_nesterov.bfloat16()
                if tall:
                    xs = xs.transpose(-2, -1)
                if vmap_chunk > 0 and K > vmap_chunk:
                    ortho_chunks = [
                        _batched_newton_schulz_wide(xs[s:s + vmap_chunk], NS_COEFFICIENTS, ns_steps, muon_eps)
                        for s in range(0, K, vmap_chunk)
                    ]
                    ortho_wide = torch.cat(ortho_chunks, dim=0)
                else:
                    ortho_wide = _batched_newton_schulz_wide(xs, NS_COEFFICIENTS, ns_steps, muon_eps)
                ortho = ortho_wide.transpose(-2, -1) if tall else ortho_wide

                if hyperball:
                    r_vec = muon_radii[n]
                    ortho_f = ortho.float()
                    u_norms = ortho_f.flatten(1).norm(dim=1).clamp_min(muon_eps)
                    step_mult = (muon_eff_lr * r_vec / u_norms).view(K, 1, 1)
                    w_new = p - step_mult * ortho_f
                    w_new_norms = w_new.flatten(1).norm(dim=1).clamp_min(muon_eps)
                    proj_scale = torch.where(r_vec > 0.0, r_vec / w_new_norms, torch.ones_like(r_vec)).view(K, 1, 1)
                    w_proj = w_new * proj_scale
                    upd_mask = active & (muon_eff_lr > 0.0)
                    p.copy_(torch.where(upd_mask.view(view_shape), w_proj, p))
                else:
                    p.mul_((1.0 - muon_eff_lr * mwd_vec).view(view_shape))
                    shape_scale = _adjust_lr(1.0, adjust_lr_fn, (rows, cols))
                    p.add_((-muon_eff_lr * shape_scale).view(view_shape) * ortho.float())

        if step in eval_steps:
            val_vec = _eval_ensemble_loss(vmap_eval, params, buffers, val_batches, device=device)
            val_valid = active & torch.isfinite(val_vec)
            val_min_vec = torch.where(val_valid & (val_vec < val_min_vec), val_vec, val_min_vec)
            if step == pre_cd_step:
                val_pre_cd_vec = torch.where(val_valid, val_vec, torch.full_like(val_vec, float("nan")))
            if step == steps - 1:
                val_end_vec = torch.where(val_valid, val_vec, torch.full_like(val_vec, float("nan")))

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    peak_mem_gb = float(torch.cuda.max_memory_allocated(device) / 1e9) if device.type == "cuda" else 0.0

    # Compute parameter norms & embedding norms per ensemble entry
    pnorm_sq = torch.zeros(K, device=device, dtype=torch.float32)
    for n in param_names:
        pnorm_sq = pnorm_sq + params[n].reshape(K, -1).pow(2).sum(dim=1)
    end_pnorm = pnorm_sq.sqrt()
    end_enorm = params["embeddings.weight"].reshape(K, -1).norm(dim=1)

    seq_len = arch.model_config.seq_len
    batch_sz = int(train_batches[0][0].shape[0])
    tokens_per_model = steps * grad_accum_steps * batch_sz * seq_len
    step_ms_per_model = (elapsed * 1000.0) / (steps * K)

    rows: list[dict[str, Any]] = []
    for i, point in enumerate(grid):
        val_pre = float(val_pre_cd_vec[i].item())
        val_end = float(val_end_vec[i].item())
        val_min = float(val_min_vec[i].item())
        val_init = float(val_init_vec[i].item())
        t_end = float(last_train_loss[i].item())
        cd_drop = (val_pre - val_end) if (math.isfinite(val_pre) and math.isfinite(val_end)) else float("nan")
        rows.append({
            "arch": arch.label,
            "mode": mode,
            "residual_kind": arch.model_config.residual_kind,
            "n_blocks": arch.model_config.n_blocks,
            "embed_dim": arch.model_config.embed_dim,
            "attn_heads": arch.model_config.attn_heads,
            "num_kv_heads": arch.model_config.num_kv_heads or arch.model_config.attn_heads,
            "ffn_dim": arch.model_config.ffn_dim,
            "total_params": total_params,
            "non_emb_params": non_emb_params,
            "flops_per_token": int(fpt),
            "tokens_per_model": int(tokens_per_model),
            "lr": point.lr,
            "mwd": point.mwd,
            "lr_x_mwd": point.lr * point.mwd,
            "mlr": point.mlr,
            "nlm": point.nlm,
            "awd": point.awd,
            "steps": steps,
            "status": "DIVERGED" if bool(diverged[i].item()) else "OK",
            "diverged_step": int(diverged_step[i].item()),
            "val_init": val_init,
            "val_pre_cd": val_pre,
            "val_end": val_end,
            "val_min": val_min,
            "cd_drop": cd_drop,
            "train_loss_end": t_end,
            "clip_frac": float(clip_counts[i].item()) / float(steps),
            "end_pnorm": float(end_pnorm[i].item()),
            "end_enorm": float(end_enorm[i].item()),
            "ensemble_k": K,
            "ensemble_sec": elapsed,
            "ms_per_step_per_model": step_ms_per_model,
            "peak_mem_gb": peak_mem_gb,
        })
    return rows


def _fmt(val: float, spec: str = ".4f") -> str:
    return "-" if not math.isfinite(val) else format(val, spec)


def _print_summary(rows: list[dict[str, Any]]) -> None:
    print("\n=== VMAP VECTORIZED SWEEP RESULTS ===")
    header = (
        f"{'Arch':14} {'Mode':15} {'LR':>8} {'MWD':>7} {'NLM':>5} {'Status':9} "
        f"{'ValInit':>8} {'ValEnd':>8} {'ValMin':>8} {'CdDrop':>8} {'Clip%':>6} {'PNorm':>8} {'ms/mdl':>7}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['arch']:14} {r['mode']:15} {r['lr']:8.4g} {r['mwd']:7.4g} {r['nlm']:5.2g} "
            f"{r['status']:9} {_fmt(r['val_init']):>8} {_fmt(r['val_end'], '.5f'):>8} "
            f"{_fmt(r['val_min'], '.5f'):>8} {_fmt(r['cd_drop']):>8} "
            f"{100.0 * r['clip_frac']:6.1f} {_fmt(r['end_pnorm'], '.1f'):>8} {r['ms_per_step_per_model']:7.2f}",
        )

    print("\n=== BEST LR TRANSFER PER (MODE, ARCH) ===")
    seen_keys: list[tuple[str, str]] = []
    for r in rows:
        key = (r["mode"], r["arch"])
        if key not in seen_keys:
            seen_keys.append(key)
    for mode, arch in seen_keys:
        cands = [
            r for r in rows
            if r["mode"] == mode and r["arch"] == arch and r["status"] == "OK" and math.isfinite(r["val_end"])
        ]
        if not cands:
            print(f"  {mode:15} | {arch:14} -> ALL DIVERGED")
            continue
        best = min(cands, key=lambda row: row["val_end"])
        print(
            f"  {mode:15} | {arch:14} -> best lr={best['lr']:.4g}, mwd={best['mwd']:.4g}, "
            f"val_end={best['val_end']:.5f}, pnorm={best['end_pnorm']:.1f}",
        )


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    args = parse_args(argv)
    if args.steps <= 0:
        raise ValueError("--steps must be positive")
    if args.grad_accum_steps <= 0:
        raise ValueError("--grad-accum-steps must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    device = _select_device(args.device)
    use_bf16 = _use_bf16(args.bf16, device)
    vocab_size = _infer_vocab_size(args)
    arches = _resolve_architectures(args, vocab_size=vocab_size)
    modes = _parse_str_list(args.modes)
    warmup = args.warmup_steps if args.warmup_steps > 0 else min(20, max(1, args.steps // 10))

    all_rows: list[dict[str, Any]] = []
    batch_cache: dict[int, tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]] = {}

    for arch in arches:
        sl = arch.model_config.seq_len
        if sl not in batch_cache:
            batch_cache[sl] = _load_batches(
                train_dir=args.dataset,
                val_dir=args.val_dataset,
                train_steps=args.steps,
                grad_accum_steps=args.grad_accum_steps,
                val_batches=args.val_batches,
                batch_size=args.batch_size,
                seq_len=sl,
                vocab_size=arch.model_config.vocab_size,
                seed=args.seed,
            )
        train_batches, val_batches = batch_cache[sl]

        for mode in modes:
            grid = _build_grid_points(args, mode=mode)
            rows = run_vmap_ensemble(
                arch=arch,
                mode=mode,
                grid=grid,
                train_batches=train_batches,
                val_batches=val_batches,
                steps=args.steps,
                warmup_steps=warmup,
                decay_fraction=args.decay_fraction,
                grad_accum_steps=args.grad_accum_steps,
                max_grad_norm=args.max_grad_norm,
                vmap_chunk=args.vmap_chunk,
                seed=args.seed,
                device=device,
                use_bf16=use_bf16,
            )
            all_rows.extend(rows)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    _print_summary(all_rows)

    if args.out_csv is not None and all_rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0].keys()))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nWrote vmap sweep CSV to {args.out_csv}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
        print(f"Wrote vmap sweep JSON to {args.out_json}")

    return all_rows


if __name__ == "__main__":
    main()
