"""Offline inspection of attention sinks, max pre-softmax logits, spikes, and gradient sinks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from itertools import islice
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from components.data import TokenBlockDataset
from scaling.evaluate_base import load_model


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect attention sinks, max pre-softmax logits, massive activations, and gradient sinks.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to saved run directory or checkpoint file",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional checkpoint inside --model directory",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Validation token artifact directory",
    )
    parser.add_argument("--batches", type=int, default=8, help="Number of validation batches to inspect (default: 8)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for inspection (default: 4)")
    parser.add_argument("--bos-id", type=int, default=1, help="BOS token ID (default: 1)")
    parser.add_argument("--eos-id", type=int, default=2, help="EOS token ID (default: 2)")
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device (default: auto)",
    )
    parser.add_argument("--json-out", type=Path, help="Optional JSON report output path")
    return parser.parse_args(argv)


def _select_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _excess_kurtosis(tensor: torch.Tensor) -> float:
    x = tensor.float()
    mean = x.mean()
    centered = x - mean
    var = centered.square().mean()
    if float(var.item()) <= 1e-24:
        return 0.0
    m4 = centered.square().square().mean()
    return float((m4 / (var * var) - 3.0).item())


def _register_residual_hooks(
    model: torch.nn.Module,
    slots: list[torch.Tensor | None],
    *,
    retain_grad: bool = False,
) -> list[Any]:
    residual_kind = getattr(model, "residual_kind", "standard")
    n_blocks = len(model.layers)
    handles: list[Any] = []

    def _make_hook(idx: int, reduce_streams: bool = False):
        def _hook(_mod: torch.nn.Module, _args: tuple[Any, ...], output: torch.Tensor) -> None:
            if reduce_streams and output.ndim == 4:
                tensor = output.mean(dim=-2)
            else:
                tensor = output
            if retain_grad and tensor.requires_grad:
                tensor.retain_grad()
            slots[idx] = tensor if retain_grad else tensor.detach()

        return _hook

    handles.append(model.embeddings.register_forward_hook(_make_hook(0)))
    for idx, layer in enumerate(model.layers):
        if residual_kind == "standard":
            handles.append(layer.register_forward_hook(_make_hook(idx + 1)))
        elif residual_kind == "mhc":
            handles.append(model.mhc_ffn_layers[idx].register_forward_hook(_make_hook(idx + 1, reduce_streams=True)))
    if residual_kind == "block_attnres":
        for idx in range(1, n_blocks):
            handles.append(model.attnres_attn_gates[idx].register_forward_hook(_make_hook(idx)))
        handles.append(model.attnres_final_gate.register_forward_hook(_make_hook(n_blocks)))
    return handles


def inspect_attention_sinks(
    model: torch.nn.Module,
    dataset_dir: Path,
    *,
    seq_len: int,
    vocab_size: int,
    device: torch.device,
    batches: int = 8,
    batch_size: int = 4,
    bos_id: int = 1,
    eos_id: int = 2,
) -> dict[str, Any]:
    """Evaluate attention sinks, max attention logits, spikes, and gradient-sink ratios."""
    dataset = TokenBlockDataset(dataset_dir, seq_len)
    dataset_vocab = dataset.metadata.get("tokenizer", {}).get("vocab_size")
    if dataset_vocab is not None and int(dataset_vocab) != vocab_size:
        raise ValueError(f"dataset vocab {dataset_vocab} does not match model vocab {vocab_size}")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    n_blocks = len(model.layers)
    num_heads = int(model.layers[0].attn.num_heads)
    head_pos0_sum = torch.zeros((n_blocks, num_heads), dtype=torch.float64)
    head_bos_start_sum = torch.zeros((n_blocks, num_heads), dtype=torch.float64)
    head_mid_start_sum = torch.zeros((n_blocks, num_heads), dtype=torch.float64)
    total_seqs = 0
    bos_start_seqs = 0
    mid_start_seqs = 0

    layer_max_logits = [0.0] * n_blocks
    layer_vnorm_ratios: list[list[float]] = [[] for _ in range(n_blocks)]
    layer_bos_mid: list[list[float]] = [[] for _ in range(n_blocks)]
    layer_eos_mid: list[list[float]] = [[] for _ in range(n_blocks)]
    layer_res_rms: list[list[float]] = [[] for _ in range(n_blocks + 1)]
    layer_res_spike: list[list[float]] = [[] for _ in range(n_blocks + 1)]
    layer_res_kurt: list[list[float]] = [[] for _ in range(n_blocks + 1)]

    was_training = model.training
    model.eval()
    causal_mask = torch.triu(
        torch.ones((seq_len, seq_len), device=device, dtype=torch.bool), diagonal=1,
    )
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else nullcontext()
    )

    first_batch: tuple[torch.Tensor, torch.Tensor] | None = None
    with torch.no_grad():
        for input_ids, targets in islice(loader, batches):
            if first_batch is None:
                first_batch = (input_ids, targets)
            input_dev = input_ids.to(device)
            bs = int(input_dev.size(0))
            if int(input_dev.max().item()) >= vocab_size:
                raise ValueError("dataset token id exceeds model.vocab_size")

            hidden_slots: list[torch.Tensor | None] = [None] * (n_blocks + 1)
            attn_inputs: list[torch.Tensor | None] = [None] * n_blocks
            handles = _register_residual_hooks(model, hidden_slots, retain_grad=False)
            for l_idx, layer in enumerate(model.layers):
                def _attn_in_hook(_mod: torch.nn.Module, args: tuple[Any, ...], _out: Any, slot: int = l_idx) -> None:
                    if args:
                        attn_inputs[slot] = args[0].detach()

                handles.append(layer.attn.register_forward_hook(_attn_in_hook))
            try:
                with autocast_ctx:
                    _ = model(input_dev)
            finally:
                for handle in handles:
                    handle.remove()

            for l_idx, h in enumerate(hidden_slots):
                if h is None:
                    continue
                h_f = h.float()
                rms_val = float(h_f.square().mean().sqrt().item())
                spike_val = float(h_f.abs().max().item()) / max(rms_val, 1e-12)
                layer_res_rms[l_idx].append(rms_val)
                layer_res_spike[l_idx].append(spike_val)
                layer_res_kurt[l_idx].append(_excess_kurtosis(h_f))

            bos_mask = input_dev[:, 0] == bos_id
            mid_mask = ~bos_mask
            total_seqs += bs
            bos_start_seqs += int(bos_mask.sum().item())
            mid_start_seqs += int(mid_mask.sum().item())

            bos_mid_pos = [
                (b_idx, k_idx)
                for b_idx in range(bs)
                for k_idx in range(1, seq_len - 1)
                if int(input_dev[b_idx, k_idx].item()) == bos_id
            ]
            eos_mid_pos = [
                (b_idx, k_idx)
                for b_idx in range(bs)
                for k_idx in range(1, seq_len - 1)
                if int(input_dev[b_idx, k_idx].item()) == eos_id
            ]

            for l_idx, layer in enumerate(model.layers):
                x_attn = attn_inputs[l_idx]
                if x_attn is None:
                    continue
                with autocast_ctx:
                    q, k, v = layer.attn.project_qkv(x_attn)
                num_kv_heads = int(k.size(1))
                k_exp = k.repeat_interleave(num_heads // num_kv_heads, dim=1) if num_kv_heads != num_heads else k
                scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1)) / math.sqrt(q.size(-1))
                layer_max_logits[l_idx] = max(
                    layer_max_logits[l_idx],
                    float(scores.masked_fill(causal_mask, 0.0).abs().max().item()),
                )
                if seq_len >= 2:
                    probs = F.softmax(scores.masked_fill(causal_mask, float("-inf")), dim=-1)
                    seq_pos0 = probs[:, :, 1:, 0].mean(dim=2).double().cpu()  # [bs, H]
                    head_pos0_sum[l_idx] += seq_pos0.sum(dim=0)
                    if bool(bos_mask.any()):
                        head_bos_start_sum[l_idx] += seq_pos0[bos_mask.cpu()].sum(dim=0)
                    if bool(mid_mask.any()):
                        head_mid_start_sum[l_idx] += seq_pos0[mid_mask.cpu()].sum(dim=0)

                    v_norms = v.float().norm(dim=-1)
                    layer_vnorm_ratios[l_idx].append(
                        float(v_norms[:, :, 0].mean().item())
                        / max(float(v_norms[:, :, 1:].median().item()), 1e-12)
                    )
                    for b_idx, k_idx in bos_mid_pos:
                        layer_bos_mid[l_idx].append(float(probs[b_idx, :, k_idx + 1 :, k_idx].mean().item()))
                    for b_idx, k_idx in eos_mid_pos:
                        layer_eos_mid[l_idx].append(float(probs[b_idx, :, k_idx + 1 :, k_idx].mean().item()))

    # Gradient-Sink Ratio R_GS across 1 backward pass on up to 2 sequences.
    layer_rgs: list[float | None] = [None] * (n_blocks + 1)
    if first_batch is not None and seq_len >= 2:
        g_in = first_batch[0][: min(2, first_batch[0].size(0))].to(device)
        g_tgt = first_batch[1][: min(2, first_batch[1].size(0))].to(device)
        grad_slots: list[torch.Tensor | None] = [None] * (n_blocks + 1)
        g_handles = _register_residual_hooks(model, grad_slots, retain_grad=True)
        model.zero_grad(set_to_none=True)
        try:
            with torch.enable_grad():
                with autocast_ctx:
                    logits = model(g_in)
                    loss = F.cross_entropy(logits.flatten(0, 1), g_tgt.flatten())
                loss.backward()
            for l_idx, h in enumerate(grad_slots):
                if h is not None and h.grad is not None:
                    gn = h.grad.float().norm(dim=-1)  # [b_g, S]
                    pos0_g = float(gn[:, 0].mean().item())
                    med_g = float(gn[:, 1:].median().item())
                    layer_rgs[l_idx] = pos0_g / max(med_g, 1e-12)
        finally:
            for handle in g_handles:
                handle.remove()
            model.zero_grad(set_to_none=True)

    model.train(was_training)

    head_pos0_mean = head_pos0_sum / max(total_seqs, 1)
    head_bos_mean = head_bos_start_sum / max(bos_start_seqs, 1) if bos_start_seqs else None
    head_mid_mean = head_mid_start_sum / max(mid_start_seqs, 1) if mid_start_seqs else None

    per_layer: list[dict[str, Any]] = []
    for l_idx in range(n_blocks):
        per_layer.append({
            "layer": l_idx,
            "sink_pos0_mean": float(head_pos0_mean[l_idx].mean().item()),
            "sink_bos_start_mean": float(head_bos_mean[l_idx].mean().item()) if head_bos_mean is not None else None,
            "sink_mid_start_mean": float(head_mid_mean[l_idx].mean().item()) if head_mid_mean is not None else None,
            "sink_head_frac_0.1": float((head_pos0_mean[l_idx] > 0.1).float().mean().item()),
            "sink_head_frac_0.3": float((head_pos0_mean[l_idx] > 0.3).float().mean().item()),
            "sink_head_frac_0.5": float((head_pos0_mean[l_idx] > 0.5).float().mean().item()),
            "max_attn_logit": layer_max_logits[l_idx],
            "sink_vnorm_ratio": sum(layer_vnorm_ratios[l_idx]) / len(layer_vnorm_ratios[l_idx]) if layer_vnorm_ratios[l_idx] else None,
            "bos_midseq_mass": sum(layer_bos_mid[l_idx]) / len(layer_bos_mid[l_idx]) if layer_bos_mid[l_idx] else None,
            "eos_midseq_mass": sum(layer_eos_mid[l_idx]) / len(layer_eos_mid[l_idx]) if layer_eos_mid[l_idx] else None,
            "residual_rms": sum(layer_res_rms[l_idx + 1]) / len(layer_res_rms[l_idx + 1]) if layer_res_rms[l_idx + 1] else None,
            "max_spikiness": max(layer_res_spike[l_idx + 1]) if layer_res_spike[l_idx + 1] else None,
            "excess_kurtosis": sum(layer_res_kurt[l_idx + 1]) / len(layer_res_kurt[l_idx + 1]) if layer_res_kurt[l_idx + 1] else None,
            "grad_sink_ratio": layer_rgs[l_idx + 1],
        })

    all_bos_mid = [val for sub in layer_bos_mid for val in sub]
    all_eos_mid = [val for sub in layer_eos_mid for val in sub]
    all_rgs = [val for val in layer_rgs[1:] if val is not None]
    all_vnorm = [val for sub in layer_vnorm_ratios for val in sub]
    all_spikes = [val for sub in layer_res_spike[1:] for val in sub]

    return {
        "sequences_inspected": total_seqs,
        "bos_start_sequences": bos_start_seqs,
        "mid_doc_start_sequences": mid_start_seqs,
        "seq_len": seq_len,
        "n_blocks": n_blocks,
        "num_heads": num_heads,
        "global": {
            "sink_pos0_mean": float(head_pos0_mean.mean().item()),
            "sink_bos_start_mean": float(head_bos_mean.mean().item()) if head_bos_mean is not None else None,
            "sink_mid_start_mean": float(head_mid_mean.mean().item()) if head_mid_mean is not None else None,
            "sink_head_frac_0.1": float((head_pos0_mean > 0.1).float().mean().item()),
            "sink_head_frac_0.3": float((head_pos0_mean > 0.3).float().mean().item()),
            "sink_head_frac_0.5": float((head_pos0_mean > 0.5).float().mean().item()),
            "bos_midseq_mass": sum(all_bos_mid) / len(all_bos_mid) if all_bos_mid else None,
            "eos_midseq_mass": sum(all_eos_mid) / len(all_eos_mid) if all_eos_mid else None,
            "sink_vnorm_ratio": sum(all_vnorm) / len(all_vnorm) if all_vnorm else None,
            "max_attn_logit": max(layer_max_logits) if layer_max_logits else 0.0,
            "embedding_grad_sink_ratio": layer_rgs[0],
            "mean_grad_sink_ratio": sum(all_rgs) / len(all_rgs) if all_rgs else None,
            "max_grad_sink_ratio": max(all_rgs) if all_rgs else None,
            "max_spikiness": max(all_spikes) if all_spikes else None,
            "residual_growth_ratio": (
                (sum(layer_res_rms[-1]) / len(layer_res_rms[-1]))
                / max(sum(layer_res_rms[0]) / len(layer_res_rms[0]), 1e-12)
                if layer_res_rms and layer_res_rms[0] and layer_res_rms[-1]
                else None
            ),
        },
        "layers": per_layer,
    }


def _fmt(val: float | None, spec: str = ".4f") -> str:
    if val is None or not math.isfinite(val):
        return "-"
    return format(val, spec)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.batches <= 0 or args.batch_size <= 0:
        raise ValueError("--batches and --batch-size must be positive")
    device = _select_device(args.device)
    loaded = load_model(args.model, device, checkpoint=args.checkpoint)
    dataset_dir = args.dataset.expanduser()
    report = inspect_attention_sinks(
        loaded.model,
        dataset_dir,
        seq_len=loaded.model_config.seq_len,
        vocab_size=loaded.model_config.vocab_size,
        device=device,
        batches=args.batches,
        batch_size=args.batch_size,
        bos_id=args.bos_id,
        eos_id=args.eos_id,
    )
    report["model"] = str(Path(args.model).expanduser().resolve())
    report["dataset"] = str(dataset_dir.resolve())

    g = report["global"]
    print(
        f"=== ATTENTION & GRADIENT SINK REPORT "
        f"(seqs={report['sequences_inspected']}, bos_start={report['bos_start_sequences']}, mid_start={report['mid_doc_start_sequences']}) ==="
    )
    print(
        f"Global: sink_pos0={_fmt(g['sink_pos0_mean'])} "
        f"(bos={_fmt(g['sink_bos_start_mean'])}, mid={_fmt(g['sink_mid_start_mean'])}) | "
        f"heads(>0.1/>0.3/>0.5)={_fmt(g['sink_head_frac_0.1'], '.2f')}/{_fmt(g['sink_head_frac_0.3'], '.2f')}/{_fmt(g['sink_head_frac_0.5'], '.2f')} | "
        f"bos_mid={_fmt(g['bos_midseq_mass'])} eos_mid={_fmt(g['eos_midseq_mass'])} | "
        f"vnorm_ratio={_fmt(g['sink_vnorm_ratio'], '.3f')} max_logit={_fmt(g['max_attn_logit'], '.2f')} | "
        f"R_GS(emb/mean/max)={_fmt(g['embedding_grad_sink_ratio'], '.2f')}/{_fmt(g['mean_grad_sink_ratio'], '.2f')}/{_fmt(g['max_grad_sink_ratio'], '.2f')} | "
        f"res_growth={_fmt(g['residual_growth_ratio'], '.2f')} max_spike={_fmt(g['max_spikiness'], '.2f')}"
    )
    print(
        f"\n{'Layer':>5} {'Pos0':>7} {'BOS0':>7} {'Mid0':>7} {'F>0.1':>6} {'F>0.3':>6} "
        f"{'MaxLog':>7} {'VRat':>6} {'ResRMS':>7} {'Spike':>7} {'Kurt':>7} {'R_GS':>7}"
    )
    for row in report["layers"]:
        print(
            f"{row['layer']:>5} {_fmt(row['sink_pos0_mean']):>7} {_fmt(row['sink_bos_start_mean']):>7} "
            f"{_fmt(row['sink_mid_start_mean']):>7} {_fmt(row['sink_head_frac_0.1'], '.2f'):>6} "
            f"{_fmt(row['sink_head_frac_0.3'], '.2f'):>6} {_fmt(row['max_attn_logit'], '.2f'):>7} "
            f"{_fmt(row['sink_vnorm_ratio'], '.3f'):>6} {_fmt(row['residual_rms'], '.3f'):>7} "
            f"{_fmt(row['max_spikiness'], '.2f'):>7} {_fmt(row['excess_kurtosis'], '.2f'):>7} "
            f"{_fmt(row['grad_sink_ratio'], '.2f'):>7}"
        )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nWrote attention sink JSON to {args.json_out}")


if __name__ == "__main__":
    main()
