"""Multi-width abc-parameterization / Stable+Nontrivial coordinate check CLI."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from components.data import TokenBlockDataset
from components.diagnostics import (
    compute_activation_and_sink_diagnostics,
    gradient_group_name,
    optimizer_name_by_parameter,
)
from components.optimizer import Optimizer
from config import AdamWConfig, ModelConfig, MuonConfig, OptimizerConfig, ScheduleConfig
from model import DecoderTransformer


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-width Stable+Nontrivial coordinate checks across optimizer parameterizations.",
    )
    parser.add_argument("--widths", default="256,512,768,1024", help="Comma-separated embedding widths")
    parser.add_argument("--n-blocks", type=int, default=6, help="Transformer block count (default: 6)")
    parser.add_argument("--head-dim", type=int, default=64, help="Attention head dimension (default: 64)")
    parser.add_argument("--ffn-mult", type=float, default=4.0, help="FFN width multiplier rounded to 64 (default: 4.0)")
    parser.add_argument("--num-kv-ratio", type=int, default=2, help="GQA ratio attn_heads // kv_heads (default: 2)")
    parser.add_argument("--steps", type=int, default=50, help="Optimizer steps per (mode, width) run (default: 50)")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per step (default: 8)")
    parser.add_argument("--seq-len", type=int, default=256, help="Sequence length (default: 256)")
    parser.add_argument("--lr", type=float, default=0.012, help="Base LR for Muon modes (default: 0.012)")
    parser.add_argument("--mwd", type=float, default=0.05, help="Weight decay for Muon/AdamW modes (default: 0.05)")
    parser.add_argument("--adamw-lr", type=float, default=0.002, help="Base LR for pure AdamW mode (default: 0.002)")
    parser.add_argument("--dataset", type=Path, help="Optional tokenized training artifact directory")
    parser.add_argument(
        "--modes",
        default="match_rms_adamw,spectral_mup,muon_hyperball,adamw",
        help="Comma-separated modes to evaluate",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device (default: auto)",
    )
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


def _build_batches(
    *,
    dataset_dir: Path | None,
    steps: int,
    batch_size: int,
    seq_len: int,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], int]:
    if dataset_dir is not None:
        resolved = dataset_dir.expanduser()
        dataset = TokenBlockDataset(resolved, seq_len)
        vocab_size = int(dataset.metadata.get("tokenizer", {}).get("vocab_size", 16384))
        total = len(dataset)
        if total <= 0:
            raise RuntimeError(f"dataset contains zero blocks: {resolved}")
        batches: list[tuple[torch.Tensor, torch.Tensor]] = []
        cursor = 0
        for _ in range(steps):
            xs: list[torch.Tensor] = []
            ys: list[torch.Tensor] = []
            for _b in range(batch_size):
                x, y = dataset[cursor % total]
                xs.append(x)
                ys.append(y)
                cursor += 1
            batches.append((torch.stack(xs), torch.stack(ys)))
        return batches, vocab_size

    vocab_size = 4096
    gen = torch.Generator().manual_seed(seed)
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
    probs = ranks.pow(-1.05)
    probs = probs / probs.sum()
    batches = []
    for _ in range(steps):
        sampled = torch.multinomial(
            probs.expand(batch_size * (seq_len + 1), -1),
            num_samples=1,
            replacement=True,
            generator=gen,
        ).view(batch_size, seq_len + 1)
        sampled[:, 0] = 1
        batches.append((sampled[:, :-1].contiguous(), sampled[:, 1:].contiguous()))
    return batches, vocab_size


def _mode_optimizer_config(mode: str, *, args: argparse.Namespace) -> OptimizerConfig:
    warmup = min(10, max(1, args.steps // 5))
    schedule = ScheduleConfig(kind="wsd", warmup_steps=warmup, decay_fraction=0.2, min_lr=0.0)
    if mode == "match_rms_adamw":
        return OptimizerConfig(
            kind="muon_adamw",
            lr=args.lr,
            adamw=AdamWConfig(weight_decay=0.0),
            muon=MuonConfig(lr_multiplier=1.0, weight_decay=args.mwd, adjust_lr_fn="match_rms_adamw", hyperball=False),
            schedule=schedule,
        )
    if mode == "spectral_mup":
        return OptimizerConfig(
            kind="muon_adamw",
            lr=args.lr,
            adamw=AdamWConfig(weight_decay=0.0),
            muon=MuonConfig(lr_multiplier=1.0, weight_decay=args.mwd, adjust_lr_fn="spectral_mup", hyperball=False),
            schedule=schedule,
        )
    if mode == "muon_hyperball":
        return OptimizerConfig(
            kind="muon_adamw",
            lr=args.lr,
            adamw=AdamWConfig(weight_decay=0.0),
            muon=MuonConfig(lr_multiplier=1.0, weight_decay=0.0, adjust_lr_fn="match_rms_adamw", hyperball=True),
            schedule=schedule,
        )
    if mode == "adamw":
        return OptimizerConfig(
            kind="adamw",
            lr=args.adamw_lr,
            adamw=AdamWConfig(weight_decay=args.mwd),
            schedule=schedule,
        )
    raise ValueError(f"unsupported coord-check mode: {mode!r}")


def run_coord_check(args: argparse.Namespace) -> list[dict[str, Any]]:
    widths = [int(item.strip()) for item in args.widths.split(",") if item.strip()]
    modes = [item.strip() for item in args.modes.split(",") if item.strip()]
    if not widths or not modes:
        raise ValueError("--widths and --modes must be non-empty")
    if args.steps < 1:
        raise ValueError("--steps must be positive")

    device = _select_device(args.device)
    batches, vocab_size = _build_batches(
        dataset_dir=args.dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        seed=args.seed,
    )
    probe_batch = batches[0]
    probe_steps = {1, 2, min(10, args.steps), args.steps}

    results: list[dict[str, Any]] = []
    for mode in modes:
        for width in widths:
            if width % args.head_dim:
                raise ValueError(f"width {width} must be divisible by head_dim {args.head_dim}")
            attn_heads = width // args.head_dim
            num_kv_heads = (
                attn_heads // args.num_kv_ratio
                if args.num_kv_ratio > 0 and attn_heads % args.num_kv_ratio == 0
                else 0
            )
            ffn_dim = max(64, int(round(width * args.ffn_mult / 64.0)) * 64)

            torch.manual_seed(args.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(args.seed)

            model_cfg = ModelConfig(
                vocab_size=vocab_size,
                n_blocks=args.n_blocks,
                embed_dim=width,
                attn_heads=attn_heads,
                num_kv_heads=num_kv_heads,
                ffn_dim=ffn_dim,
                seq_len=args.seq_len,
                initialization="gpt_scaled",
                initialization_std=0.02,
                qk_norm=True,
                split_qkv_projections=True,
            )
            opt_cfg = _mode_optimizer_config(mode, args=args)
            model = DecoderTransformer(model_cfg).to(device)
            opt = Optimizer(opt_cfg, model, total_steps=args.steps)
            _ = optimizer_name_by_parameter(opt.optimizers)

            init_hidden: list[torch.Tensor] | None = None
            prev_hidden: list[torch.Tensor] | None = None
            step2_dh: float | None = None
            step10_cum_dh: float | None = None
            end_metrics: dict[str, float] = {}
            loss_init: float | None = None
            loss_end: float | None = None
            nm_g2_pct = 0.0
            grad_norm_val = 0.0

            use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
            for step_idx in range(1, args.steps + 1):
                model.train()
                model.zero_grad(set_to_none=True)
                x, y = batches[step_idx - 1]
                x_dev = x.to(device)
                y_dev = y.to(device)
                autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_amp else nullcontext()
                with autocast_ctx:
                    logits = model(x_dev)
                    loss = F.cross_entropy(logits.flatten(0, 1), y_dev.flatten())
                if step_idx == 1:
                    loss_init = float(loss.item())
                loss_end = float(loss.item())
                loss.backward()

                norm_sq = 0.0
                for pname, p in model.named_parameters():
                    if p.grad is not None and gradient_group_name(pname) == "norms":
                        norm_sq += float(p.grad.detach().float().square().sum().item())
                total_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                if step_idx == args.steps:
                    grad_norm_val = total_norm
                    nm_g2_pct = 100.0 * norm_sq / max(total_norm * total_norm, 1e-24)

                opt.step_optimizer()
                opt.step_schedule()

                if step_idx in probe_steps:
                    m, hid = compute_activation_and_sink_diagnostics(
                        model, probe_batch, prev_hidden=prev_hidden, init_hidden=init_hidden,
                    )
                    if init_hidden is None and hid:
                        init_hidden = hid
                    prev_hidden = hid
                    if step_idx == 2:
                        step2_dh = m.get("coord_check/step_delta_h_ratio_mean")
                    if step_idx == min(10, args.steps):
                        step10_cum_dh = m.get("coord_check/cum_delta_h_ratio_mean")
                    if step_idx == args.steps:
                        end_metrics = m

            params = list(model.parameters())
            pnorm = float(torch.stack([p.detach().float().norm() for p in params]).norm().item())
            enorm = float(model.embeddings.weight.detach().float().norm().item())
            h_last_key = f"activation/layer_{args.n_blocks}/rms"
            results.append({
                "mode": mode,
                "width": width,
                "attn_heads": attn_heads,
                "num_kv_heads": num_kv_heads,
                "ffn_dim": ffn_dim,
                "steps": args.steps,
                "loss_init": loss_init,
                "loss_end": loss_end,
                "rms_h_last": end_metrics.get(h_last_key),
                "residual_growth": end_metrics.get("activation/residual_growth_ratio"),
                "step_dh_1_to_2": step2_dh,
                "cum_dh_1_to_10": step10_cum_dh,
                "cum_dh_1_to_end": end_metrics.get("coord_check/cum_delta_h_ratio_mean"),
                "logits_centered_rms": end_metrics.get("activation/logits_centered_rms"),
                "max_attn_logit": end_metrics.get("attention/max_logit_global"),
                "sink_pos0_mean": end_metrics.get("attention/sink_pos0_mean"),
                "grad_norm_end": grad_norm_val,
                "nm_g2_pct_end": nm_g2_pct,
                "pnorm_end": pnorm,
                "enorm_end": enorm,
            })
    return results


def _fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, spec)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    rows = run_coord_check(args)
    print(
        f"{'Mode':16} {'Width':>5} {'LossEnd':>8} {'RMS_hL':>7} {'ResGr':>6} "
        f"{'dH(1-2)':>8} {'dH(1-10)':>8} {'dH(End)':>8} {'LogRMS':>7} "
        f"{'MaxALg':>7} {'Pos0':>6} {'Nm%g2':>6} {'PNorm':>7}"
    )
    print("-" * 112)
    for row in rows:
        print(
            f"{row['mode']:16} {row['width']:>5} {_fmt(row['loss_end'], '.4f'):>8} "
            f"{_fmt(row['rms_h_last'], '.3f'):>7} {_fmt(row['residual_growth'], '.2f'):>6} "
            f"{_fmt(row['step_dh_1_to_2'], '.4f'):>8} {_fmt(row['cum_dh_1_to_10'], '.4f'):>8} "
            f"{_fmt(row['cum_dh_1_to_end'], '.4f'):>8} {_fmt(row['logits_centered_rms'], '.3f'):>7} "
            f"{_fmt(row['max_attn_logit'], '.2f'):>7} {_fmt(row['sink_pos0_mean'], '.3f'):>6} "
            f"{_fmt(row['nm_g2_pct_end'], '.1f'):>6} {_fmt(row['pnorm_end'], '.1f'):>7}"
        )

    if args.out_csv is not None and rows:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote coordinate-check CSV to {args.out_csv}")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote coordinate-check JSON to {args.out_json}")


if __name__ == "__main__":
    main()
