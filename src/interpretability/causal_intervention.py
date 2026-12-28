"""Causal activation-patching interventions using MM probe directions (ARENA 1.3.1 Section 3).

Fits a single Mass-Mean (`MMProbe`) truth direction on paired affirmative + negated datasets
(by default `citta_mondo_it` + `neg_citta_it`, mirroring `cities + neg_cities` in
*The Geometry of Truth*), scales it by the mean true-minus-false projection gap, and adds or
subtracts it across layers `[intervene_start, probe_layer]` during 2-shot Yes/No evaluation
on held-out datasets.

Also measures the un-intervened correlation (Pearson r, Spearman rho) between the 0-shot
MM probe projection and the model's behavioral `logit(true) - logit(false)` / `P(true) - P(false)`
answers.

Saves under `--output-dir`:
  - `causal_intervention_mm.json`
  - `plots/causal_intervention_mm.png`
  - `plots/probe_answer_correlation_mm.png`
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tomllib
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from interpretability.adapter import ProbingModel
from interpretability.eval_model import (
    DEFAULT_FEW_SHOT_EXAMPLES,
    _build_eval_prompts_and_targets,
    _compute_auroc,
    _longest_common_prefix,
    _make_batch_cache,
    _split_shared_prefix,
    build_few_shot_prefix,
    compute_binary_metrics,
)
from interpretability.linear_probe import _load_statement_csv, _parse_dataset_entries, _select_device
from interpretability.probes import MMProbe
from model import StaticKVCache
from pavullmo.chat import DEFAULT_SYSTEM_PROMPT

DEFAULT_TRAIN_DATASETS: tuple[str, ...] = ("citta_mondo_it", "neg_citta_it")
INTERVENTION_MODES: tuple[str, ...] = ("none", "add", "subtract")


def fit_scaled_mm_direction(
    acts: torch.Tensor,
    labels: torch.Tensor,
    *,
    scale: float = 1.0,
) -> tuple[MMProbe, torch.Tensor, dict[str, float]]:
    """Fit an MMProbe and scale its unit direction by `scale * ((mu+ - mu-) @ d_hat)`."""
    acts_f = acts.detach().float().cpu()
    labels_f = labels.detach().float().cpu()
    probe = MMProbe.from_data(acts_f, labels_f, compute_device="cpu")
    direction = probe.direction.detach().float().cpu()
    dir_norm = float(direction.norm().item())
    if dir_norm == 0.0:
        raise ValueError("MMProbe direction has zero norm")
    dir_hat = direction / dir_norm
    true_mean = acts_f[labels_f == 1].mean(dim=0)
    false_mean = acts_f[labels_f == 0].mean(dim=0)
    projection_diff = float(((true_mean - false_mean) @ dir_hat).item())
    scaled_direction = float(scale) * projection_diff * dir_hat
    stats = {
        "scale": float(scale),
        "mm_direction_norm": dir_norm,
        "projection_diff": projection_diff,
        "scaled_norm": float(scaled_direction.norm().item()),
        "n_train": int(acts_f.size(0)),
        "n_true": int((labels_f == 1).sum().item()),
        "n_false": int((labels_f == 0).sum().item()),
    }
    return probe, scaled_direction, stats


def _compute_patch_positions(
    prober: ProbingModel,
    statements: Sequence[str],
    prompt_id_lists: Sequence[Sequence[int]],
    *,
    sft: bool,
    true_word: str,
    false_word: str,
    add_bos: bool = True,
    examples: Sequence[tuple[str, int]] = DEFAULT_FEW_SHOT_EXAMPLES,
) -> list[list[int]]:
    """Return the two token positions per sequence to patch (group (b) in GoT / ARENA 1.3.1).

    - Base/mid-train (`sft=False`): last statement token and final period (or merged `.\\n`).
    - SFT chat (`sft=True`): final period (`.\\n`) and `<assistant>` token (matching where
      `linear_probe.py --sft` extracts activations), leaving the shared answer prefix (`\\n`)
      untouched so it reads out via causal attention.
    """
    proc = prober.tokenizer.processor
    positions: list[list[int]] = []

    if sft:
        true_cont = list(proc.encode(f"\n{true_word}\n", out_type=int))
        false_cont = list(proc.encode(f"\n{false_word}\n", out_type=int))
        shared_ans, _, _ = _split_shared_prefix(true_cont, false_cont)
        shared_len = len(shared_ans)
        for p_ids in prompt_id_lists:
            assistant_pos = len(p_ids) - shared_len - 1
            if assistant_pos < 0 or assistant_pos >= len(p_ids):
                raise ValueError(
                    f"computed SFT assistant_pos={assistant_pos} out of bounds for len={len(p_ids)}"
                )
            row_pos = sorted({p for p in (assistant_pos - 1, assistant_pos) if p >= 0})
            positions.append(row_pos)
        return positions

    prefix = build_few_shot_prefix(examples=examples, true_word=true_word, false_word=false_word)
    prefix_ids = list(proc.encode(prefix, out_type=int))
    if add_bos:
        prefix_ids = [prober.tokenizer.bos_id, *prefix_ids]
    prefix_len = len(prefix_ids)
    for stmt, p_ids in zip(statements, prompt_id_lists):
        stmt_len = len(proc.encode(stmt, out_type=int))
        period_pos = min(prefix_len + max(stmt_len, 1) - 1, len(p_ids) - 1)
        row_pos = sorted({p for p in (period_pos - 1, period_pos) if 0 <= p < len(p_ids)})
        positions.append(row_pos)
    return positions


@torch.inference_mode()
def run_intervention_kv_cached(
    prober: ProbingModel,
    prompt_id_lists: Sequence[Sequence[int]],
    patch_positions: Sequence[Sequence[int]],
    true_token_id: int,
    false_token_id: int,
    scaled_direction: torch.Tensor,
    intervene_layers: Sequence[int],
    *,
    intervention: str = "none",
    batch_size: int = 16,
    use_bf16: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (P(true)-P(false), logit(true)-logit(false)) under MM activation patching.

    Uses a shared unpatched KV cache up to `min(lcp, min_patch_pos)` and registers forward
    hooks on `prober.model.layers[layer_idx]` for the remaining tokens.
    """
    if intervention not in INTERVENTION_MODES:
        raise ValueError(
            f"intervention must be one of {INTERVENTION_MODES}, got {intervention!r}"
        )
    if not prompt_id_lists:
        raise ValueError("prompt_id_lists must be non-empty")
    if len(prompt_id_lists) != len(patch_positions):
        raise ValueError("prompt_id_lists and patch_positions must have the same length")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    unique_layers = list(dict.fromkeys(intervene_layers))
    for layer_idx in unique_layers:
        if isinstance(layer_idx, bool) or not isinstance(layer_idx, int) or not (0 <= layer_idx < prober.num_layers):
            raise ValueError(
                f"intervene layer {layer_idx!r} out of range for model with {prober.num_layers} layers"
            )

    min_patch_pos = min(
        (pos for row in patch_positions for pos in row),
        default=0,
    )
    prefix_len = min(_longest_common_prefix(prompt_id_lists), min_patch_pos)
    prefix_ids = list(prompt_id_lists[0][:prefix_len])
    suffix_id_lists = [list(ids[prefix_len:]) for ids in prompt_id_lists]

    max_seq_len = max(len(ids) for ids in prompt_id_lists)
    if max_seq_len > prober.seq_len:
        raise ValueError(
            f"prompt length {max_seq_len} exceeds model context length {prober.seq_len}"
        )

    device = prober.device
    use_cuda_bf16 = use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_cuda_bf16 else nullcontext()
    )
    cache_dtype = torch.bfloat16 if use_cuda_bf16 else prober.model.embeddings.weight.dtype

    prefix_cache: StaticKVCache | None = None
    if prefix_len > 0:
        prefix_cache = StaticKVCache(
            n_blocks=prober.model.config.n_blocks,
            batch_size=1,
            num_kv_heads=prober.model.config.num_kv_heads or prober.model.config.attn_heads,
            max_seq_len=max_seq_len,
            head_dim=prober.model.config.embed_dim // prober.model.config.attn_heads,
            device=device,
            dtype=cache_dtype,
        )
        prefix_tensor = torch.tensor(prefix_ids, dtype=torch.long, device=device).unsqueeze(0)
        prefix_pos = torch.arange(prefix_len, dtype=torch.long, device=device)
        with autocast_ctx:
            _ = prober.model(
                prefix_tensor,
                kv_cache=prefix_cache,
                cache_pos=prefix_pos,
                last_token_only=True,
            )

    dir_dev = scaled_direction.to(device=device, dtype=torch.float32)
    sign = 1.0 if intervention == "add" else -1.0
    pad_id = prober.tokenizer.pad_id
    batch_caches: dict[int, StaticKVCache] = {}
    p_diffs_out: list[np.ndarray] = []
    logit_diffs_out: list[np.ndarray] = []

    for start in range(0, len(suffix_id_lists), batch_size):
        chunk = suffix_id_lists[start : start + batch_size]
        chunk_positions = patch_positions[start : start + batch_size]
        bs = len(chunk)
        chunk_max = max(len(ids) for ids in chunk)
        input_ids = torch.full((bs, chunk_max), fill_value=pad_id, dtype=torch.long)
        last_idx = torch.empty(bs, dtype=torch.long)
        for row, ids in enumerate(chunk):
            input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            last_idx[row] = len(ids) - 1

        cache = batch_caches.get(bs)
        if cache is None:
            cache = _make_batch_cache(
                prober,
                prefix_cache,
                prefix_len,
                batch_size=bs,
                max_seq_len=max_seq_len,
                dtype=cache_dtype,
            )
            batch_caches[bs] = cache

        handles: list[Any] = []
        if intervention != "none" and unique_layers:
            local_pos_rows = [[pos - prefix_len for pos in row] for row in chunk_positions]

            def _make_hook(rows: list[list[int]]):
                def _hook_fn(
                    _module: nn.Module,
                    _args: tuple[Any, ...],
                    output: torch.Tensor | tuple[Any, ...],
                ) -> torch.Tensor | tuple[Any, ...]:
                    hidden = output[0] if isinstance(output, tuple) else output
                    patched = hidden.clone()
                    delta = (sign * dir_dev).to(dtype=patched.dtype, device=patched.device)
                    for b, row_pos in enumerate(rows):
                        for lpos in row_pos:
                            if 0 <= lpos < patched.size(1):
                                patched[b, lpos, :] = patched[b, lpos, :] + delta
                    return (patched, *output[1:]) if isinstance(output, tuple) else patched

                return _hook_fn

            hook_fn = _make_hook(local_pos_rows)
            for layer_idx in unique_layers:
                handles.append(prober.model.layers[layer_idx].register_forward_hook(hook_fn))

        cache_pos = torch.arange(prefix_len, prefix_len + chunk_max, dtype=torch.long, device=device)
        try:
            with autocast_ctx:
                logits = prober.model(
                    input_ids.to(device),
                    kv_cache=cache,
                    cache_pos=cache_pos,
                )
        finally:
            for handle in handles:
                handle.remove()

        row_idx = torch.arange(bs, device=device)
        sel_logits = logits[row_idx, last_idx.to(device)].float()
        probs = F.softmax(sel_logits, dim=-1)
        p_diff = (probs[:, true_token_id] - probs[:, false_token_id]).cpu().numpy()
        l_diff = (sel_logits[:, true_token_id] - sel_logits[:, false_token_id]).cpu().numpy()
        p_diffs_out.append(p_diff)
        logit_diffs_out.append(l_diff)

    return np.concatenate(p_diffs_out, axis=0), np.concatenate(logit_diffs_out, axis=0)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(len(values), dtype=np.float64)
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or len(y) < 2:
        return None
    x_c = x.astype(np.float64) - float(x.mean())
    y_c = y.astype(np.float64) - float(y.mean())
    denom = float(np.sqrt((x_c * x_c).sum() * (y_c * y_c).sum()))
    if denom == 0.0:
        return None
    return float((x_c * y_c).sum() / denom)


def _pearson_and_spearman(x: np.ndarray, y: np.ndarray) -> tuple[float | None, float | None]:
    if len(x) < 2 or len(y) < 2:
        return None, None
    r = _pearson(x, y)
    rho = _pearson(_average_ranks(x), _average_ranks(y))
    return r, rho


def _summarize_condition(labels: np.ndarray, p_diffs: np.ndarray, logit_diffs: np.ndarray) -> dict[str, Any]:
    true_mask = labels == 1
    false_mask = labels == 0
    return {
        "p_diff_true_mean": float(p_diffs[true_mask].mean()) if true_mask.any() else None,
        "p_diff_true_std": float(p_diffs[true_mask].std()) if true_mask.any() else None,
        "p_diff_false_mean": float(p_diffs[false_mask].mean()) if false_mask.any() else None,
        "p_diff_false_std": float(p_diffs[false_mask].std()) if false_mask.any() else None,
        "logit_diff_true_mean": float(logit_diffs[true_mask].mean()) if true_mask.any() else None,
        "logit_diff_true_std": float(logit_diffs[true_mask].std()) if true_mask.any() else None,
        "logit_diff_false_mean": float(logit_diffs[false_mask].mean()) if false_mask.any() else None,
        "logit_diff_false_std": float(logit_diffs[false_mask].std()) if false_mask.any() else None,
        "binary_metrics": compute_binary_metrics(labels, logit_diffs),
    }


def _compute_nie(conditions: dict[str, dict[str, Any]]) -> dict[str, float | None]:
    def _pair(metric_prefix: str) -> dict[str, float | None]:
        none_t = conditions["none"][f"{metric_prefix}_true_mean"]
        none_f = conditions["none"][f"{metric_prefix}_false_mean"]
        add_f = conditions["add"][f"{metric_prefix}_false_mean"]
        sub_t = conditions["subtract"][f"{metric_prefix}_true_mean"]
        nie_add_false = float(add_f - none_f) if (add_f is not None and none_f is not None) else None
        nie_sub_true = float(sub_t - none_t) if (sub_t is not None and none_t is not None) else None
        gap = float(none_t - none_f) if (none_t is not None and none_f is not None) else None
        norm_add = float(nie_add_false / gap) if (nie_add_false is not None and gap not in (None, 0.0)) else None
        norm_sub = float(-nie_sub_true / gap) if (nie_sub_true is not None and gap not in (None, 0.0)) else None
        return {
            f"{metric_prefix}_nie_add_false": nie_add_false,
            f"{metric_prefix}_nie_sub_true": nie_sub_true,
            f"{metric_prefix}_norm_nie_add_false": norm_add,
            f"{metric_prefix}_norm_nie_sub_true": norm_sub,
            f"{metric_prefix}_baseline_gap": gap,
        }

    return {**_pair("p_diff"), **_pair("logit_diff")}


def _save_intervention_plot(
    overall: dict[str, Any],
    per_dataset: dict[str, dict[str, Any]],
    *,
    model_label: str,
    sft: bool,
    true_word: str,
    false_word: str,
    intervene_layers: Sequence[int],
    out_path: Path,
) -> None:
    panels = [("overall", overall), *per_dataset.items()]
    n_panels = len(panels)
    fig, axes = plt.subplots(2, n_panels, figsize=(4.1 * n_panels, 7.2), squeeze=False)
    x = np.arange(3)
    width = 0.36
    x_labels = ["None", "Add", "Subtract"]
    row_specs = (
        ("p_diff", f"Mean P({true_word}) - P({false_word})"),
        ("logit_diff", f"Mean logit({true_word}) - logit({false_word})"),
    )

    for row_idx, (prefix, y_label) in enumerate(row_specs):
        all_vals: list[float] = []
        for _, entry in panels:
            for mode in INTERVENTION_MODES:
                for subset in ("true", "false"):
                    val = entry["conditions"][mode][f"{prefix}_{subset}_mean"]
                    if val is not None:
                        all_vals.append(val)
        y_min = min(all_vals, default=-0.1)
        y_max = max(all_vals, default=0.1)
        pad = max((y_max - y_min) * 0.22, 0.02 if prefix == "p_diff" else 0.1)
        lo = min(y_min - pad, -pad * 0.3)
        hi = max(y_max + pad, pad * 0.3)

        for col_idx, (name, entry) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            true_vals = [
                entry["conditions"][mode][f"{prefix}_true_mean"] or 0.0 for mode in INTERVENTION_MODES
            ]
            false_vals = [
                entry["conditions"][mode][f"{prefix}_false_mean"] or 0.0 for mode in INTERVENTION_MODES
            ]
            bars_t = ax.bar(x - width / 2, true_vals, width, label="True statements", color="#2563eb", alpha=0.85)
            bars_f = ax.bar(x + width / 2, false_vals, width, label="False statements", color="#dc2626", alpha=0.85)
            ax.axhline(0.0, linestyle="--", color="gray", linewidth=1.0)
            ax.set_xticks(x)
            ax.set_xticklabels(x_labels)
            ax.set_ylim(lo, hi)
            ax.grid(True, axis="y", alpha=0.25)
            if col_idx == 0:
                ax.set_ylabel(y_label)
            if row_idx == 0:
                nie = entry["nie"]["p_diff_nie_add_false"]
                nie_s = f"{nie:+.4f}" if nie is not None else "n/a"
                ax.set_title(f"{name}\nNIE(add→F)={nie_s}", fontsize=10)
            else:
                nie = entry["nie"]["logit_diff_nie_add_false"]
                nie_s = f"{nie:+.3f}" if nie is not None else "n/a"
                ax.set_title(f"NIE(add→F)={nie_s}", fontsize=9)

            fmt = "{:+.3f}" if prefix == "p_diff" else "{:+.2f}"
            for bars in (bars_t, bars_f):
                for bar in bars:
                    val = bar.get_height()
                    va = "bottom" if val >= 0 else "top"
                    offset = pad * 0.06 if val >= 0 else -pad * 0.06
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        val + offset,
                        fmt.format(val),
                        ha="center",
                        va=va,
                        fontsize=7.5,
                    )

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.01))
    mode_tag = "SFT chat" if sft else "few-shot"
    layer_span = f"{intervene_layers[0]}..{intervene_layers[-1]}" if intervene_layers else "none"
    fig.suptitle(
        f"MM Probe Causal Intervention — {model_label} ({mode_tag}, {true_word}/{false_word}, layers {layer_span})",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_correlation_plot(
    per_dataset_points: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    per_dataset_stats: dict[str, dict[str, Any]],
    *,
    model_label: str,
    sft: bool,
    true_word: str,
    false_word: str,
    probe_layer: int,
    out_path: Path,
) -> None:
    names = list(per_dataset_points.keys())
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4.0), squeeze=False)
    for idx, name in enumerate(names):
        ax = axes[0, idx]
        probe_scores, logit_diffs, labels = per_dataset_points[name]
        true_mask = labels == 1
        false_mask = labels == 0
        ax.scatter(
            probe_scores[false_mask],
            logit_diffs[false_mask],
            s=14,
            alpha=0.55,
            color="#dc2626",
            label="False (0)",
        )
        ax.scatter(
            probe_scores[true_mask],
            logit_diffs[true_mask],
            s=14,
            alpha=0.55,
            color="#2563eb",
            label="True (1)",
        )
        if len(probe_scores) >= 2 and float(np.std(probe_scores)) > 0.0:
            slope, intercept = np.polyfit(probe_scores, logit_diffs, 1)
            xs = np.linspace(float(probe_scores.min()), float(probe_scores.max()), 50)
            ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.4, linestyle="-", alpha=0.8)
        ax.axhline(0.0, linestyle="--", color="gray", linewidth=1.0)
        ax.set_xlabel(f"MM probe score (layer {probe_layer})")
        if idx == 0:
            ax.set_ylabel(f"Baseline logit({true_word}) - logit({false_word})")
        corr = per_dataset_stats[name]["correlation"]
        r_s = f"{corr['pearson_r_logit']:+.3f}" if corr["pearson_r_logit"] is not None else "n/a"
        rho_s = f"{corr['spearman_rho_logit']:+.3f}" if corr["spearman_rho_logit"] is not None else "n/a"
        p_auc = corr["probe_auroc"]
        auc_s = f"{p_auc:.3f}" if p_auc is not None else "n/a"
        ax.set_title(f"{name}\nr={r_s} | ρ={rho_s} | probe AUROC={auc_s}", fontsize=9.5)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8, loc="best")

    mode_tag = "SFT chat" if sft else "few-shot"
    fig.suptitle(
        f"MM Probe Score vs Model Answer — {model_label} ({mode_tag}, {true_word}/{false_word})",
        fontsize=12,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_causal_intervention(
    *,
    model_path: str,
    tokenizer_path: str,
    datasets: dict[str, str],
    output_dir: str,
    train_datasets: Sequence[str] | None = None,
    eval_datasets: Sequence[str] | None = None,
    checkpoint: str | None = None,
    statement_col: str = "statement",
    label_col: str = "label",
    probe_layer: int = 15,
    intervene_start: int = 10,
    intervene_layers: Sequence[int] | None = None,
    scale: float = 1.0,
    batch_size: int = 16,
    device_choice: str = "auto",
    sft: bool = False,
    system_prompt: str | None = None,
    true_word: str | None = None,
    false_word: str | None = None,
    add_bos: bool = True,
    require_period: bool = True,
) -> dict[str, Any]:
    device = _select_device(device_choice)
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    available = list(datasets.keys())
    if train_datasets is None:
        if all(name in datasets for name in DEFAULT_TRAIN_DATASETS):
            resolved_train = list(DEFAULT_TRAIN_DATASETS)
        else:
            resolved_train = [available[0]]
    else:
        resolved_train = list(train_datasets)
    if not resolved_train:
        raise ValueError("train_datasets must be non-empty")
    for name in resolved_train:
        if name not in datasets:
            raise ValueError(f"train dataset {name!r} not found in datasets={available}")

    if eval_datasets is None:
        resolved_eval = [name for name in available if name not in resolved_train]
        if not resolved_eval:
            resolved_eval = list(resolved_train)
    else:
        resolved_eval = list(eval_datasets)
    if not resolved_eval:
        raise ValueError("eval_datasets must be non-empty")
    for name in resolved_eval:
        if name not in datasets:
            raise ValueError(f"eval dataset {name!r} not found in datasets={available}")

    resolved_true_word = true_word if true_word is not None else ("Sì" if sft else "sì")
    resolved_false_word = false_word if false_word is not None else ("No" if sft else "no")
    resolved_sys = (
        (DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt) if sft else None
    )

    prober = ProbingModel.from_paths(
        model_path,
        tokenizer_path,
        checkpoint=checkpoint,
        device=device,
    )
    if not (0 <= probe_layer < prober.num_layers):
        raise ValueError(f"probe_layer={probe_layer} out of range for {prober.num_layers} layers")
    if intervene_layers is None:
        start = max(0, min(intervene_start, probe_layer))
        resolved_intervene_layers = list(range(start, probe_layer + 1))
    else:
        resolved_intervene_layers = list(dict.fromkeys(intervene_layers))
    for layer_idx in resolved_intervene_layers:
        if not (0 <= layer_idx < prober.num_layers):
            raise ValueError(f"intervene layer {layer_idx} out of range for {prober.num_layers} layers")

    # 1. Extract 0-shot activations for MM probe training datasets and fit scaled MM direction.
    train_acts_list: list[torch.Tensor] = []
    train_labels_list: list[torch.Tensor] = []
    for name in resolved_train:
        stmts, labels_t = _load_statement_csv(
            Path(datasets[name]).expanduser(),
            statement_col=statement_col,
            label_col=label_col,
        )
        acts_dict = prober.extract_activations(
            stmts,
            [probe_layer],
            batch_size=batch_size,
            hook_point="resid_post",
            add_bos=add_bos,
            require_period=require_period,
            sft=sft,
            system_prompt=resolved_sys if sft else DEFAULT_SYSTEM_PROMPT,
        )
        train_acts_list.append(acts_dict[probe_layer])
        train_labels_list.append(labels_t)

    combined_acts = torch.cat(train_acts_list, dim=0)
    combined_labels = torch.cat(train_labels_list, dim=0)
    mm_probe, scaled_direction, probe_stats = fit_scaled_mm_direction(
        combined_acts,
        combined_labels,
        scale=scale,
    )

    # 2. Evaluate held-out datasets under none/add/subtract + probe-to-answer correlation.
    per_dataset: dict[str, dict[str, Any]] = {}
    per_dataset_points: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    all_labels: list[np.ndarray] = []
    all_probe_scores: list[np.ndarray] = []
    all_by_mode: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        mode: ([], []) for mode in INTERVENTION_MODES
    }
    meta_true_tail: list[int] = []
    meta_false_tail: list[int] = []

    for name in resolved_eval:
        stmts, labels_t = _load_statement_csv(
            Path(datasets[name]).expanduser(),
            statement_col=statement_col,
            label_col=label_col,
        )
        labels_np = labels_t.numpy().astype(np.int64)

        eval_acts = prober.extract_activations(
            stmts,
            [probe_layer],
            batch_size=batch_size,
            hook_point="resid_post",
            add_bos=add_bos,
            require_period=require_period,
            sft=sft,
            system_prompt=resolved_sys if sft else DEFAULT_SYSTEM_PROMPT,
        )[probe_layer]
        probe_logits = mm_probe(eval_acts).detach().cpu().numpy().astype(np.float64)
        probe_preds = (probe_logits > 0.0).astype(np.int64)
        probe_acc = float((probe_preds == labels_np).mean())
        probe_auroc = _compute_auroc(labels_np, probe_logits)

        prompt_ids, true_tail, false_tail, _, _ = _build_eval_prompts_and_targets(
            prober,
            stmts,
            sft=sft,
            true_word=resolved_true_word,
            false_word=resolved_false_word,
            system_prompt=resolved_sys,
            add_bos=add_bos,
        )
        meta_true_tail, meta_false_tail = true_tail, false_tail
        patch_positions = _compute_patch_positions(
            prober,
            stmts,
            prompt_ids,
            sft=sft,
            true_word=resolved_true_word,
            false_word=resolved_false_word,
            add_bos=add_bos,
        )

        conditions: dict[str, dict[str, Any]] = {}
        base_p_diffs: np.ndarray | None = None
        base_l_diffs: np.ndarray | None = None
        for mode in INTERVENTION_MODES:
            p_diffs, l_diffs = run_intervention_kv_cached(
                prober,
                prompt_ids,
                patch_positions,
                true_tail[0],
                false_tail[0],
                scaled_direction,
                resolved_intervene_layers,
                intervention=mode,
                batch_size=batch_size,
            )
            conditions[mode] = _summarize_condition(labels_np, p_diffs, l_diffs)
            all_by_mode[mode][0].append(p_diffs)
            all_by_mode[mode][1].append(l_diffs)
            if mode == "none":
                base_p_diffs, base_l_diffs = p_diffs, l_diffs

        assert base_p_diffs is not None and base_l_diffs is not None
        r_logit, rho_logit = _pearson_and_spearman(probe_logits, base_l_diffs)
        r_prob, rho_prob = _pearson_and_spearman(probe_logits, base_p_diffs)
        per_dataset[name] = {
            "n_samples": int(len(labels_np)),
            "conditions": conditions,
            "nie": _compute_nie(conditions),
            "correlation": {
                "pearson_r_logit": r_logit,
                "spearman_rho_logit": rho_logit,
                "pearson_r_prob": r_prob,
                "spearman_rho_prob": rho_prob,
                "probe_acc": probe_acc,
                "probe_auroc": probe_auroc,
            },
        }
        per_dataset_points[name] = (probe_logits, base_l_diffs, labels_np)
        all_labels.append(labels_np)
        all_probe_scores.append(probe_logits)

    all_labels_np = np.concatenate(all_labels, axis=0)
    all_probe_np = np.concatenate(all_probe_scores, axis=0)
    overall_conditions: dict[str, dict[str, Any]] = {}
    for mode in INTERVENTION_MODES:
        p_all = np.concatenate(all_by_mode[mode][0], axis=0)
        l_all = np.concatenate(all_by_mode[mode][1], axis=0)
        overall_conditions[mode] = _summarize_condition(all_labels_np, p_all, l_all)
    base_p_all = np.concatenate(all_by_mode["none"][0], axis=0)
    base_l_all = np.concatenate(all_by_mode["none"][1], axis=0)
    r_l_all, rho_l_all = _pearson_and_spearman(all_probe_np, base_l_all)
    r_p_all, rho_p_all = _pearson_and_spearman(all_probe_np, base_p_all)
    overall: dict[str, Any] = {
        "n_samples": int(len(all_labels_np)),
        "conditions": overall_conditions,
        "nie": _compute_nie(overall_conditions),
        "correlation": {
            "pearson_r_logit": r_l_all,
            "spearman_rho_logit": rho_l_all,
            "pearson_r_prob": r_p_all,
            "spearman_rho_prob": rho_p_all,
            "probe_acc": float(((all_probe_np > 0.0).astype(np.int64) == all_labels_np).mean()),
            "probe_auroc": _compute_auroc(all_labels_np, all_probe_np),
        },
    }

    model_label = Path(model_path).stem if Path(model_path).is_file() else Path(model_path).name
    interv_plot = out_dir / "plots" / "causal_intervention_mm.png"
    corr_plot = out_dir / "plots" / "probe_answer_correlation_mm.png"
    _save_intervention_plot(
        overall,
        per_dataset,
        model_label=model_label,
        sft=sft,
        true_word=resolved_true_word,
        false_word=resolved_false_word,
        intervene_layers=resolved_intervene_layers,
        out_path=interv_plot,
    )
    _save_correlation_plot(
        per_dataset_points,
        per_dataset,
        model_label=model_label,
        sft=sft,
        true_word=resolved_true_word,
        false_word=resolved_false_word,
        probe_layer=probe_layer,
        out_path=corr_plot,
    )

    report: dict[str, Any] = {
        "model": {
            "path": model_path,
            "checkpoint": checkpoint,
            "tokenizer": tokenizer_path,
            "num_layers": prober.num_layers,
            "d_model": prober.d_model,
            "seq_len": prober.seq_len,
            "device": str(device),
        },
        "setup": {
            "probe_kind": "mm",
            "train_datasets": resolved_train,
            "eval_datasets": resolved_eval,
            "probe_layer": probe_layer,
            "intervene_layers": resolved_intervene_layers,
            "patch_rule": (
                "period_and_assistant" if sft else "last_stmt_token_and_period"
            ),
            "sft": sft,
            "system_prompt": resolved_sys,
            "n_shots": len(DEFAULT_FEW_SHOT_EXAMPLES),
            "true_word": resolved_true_word,
            "false_word": resolved_false_word,
            "true_token_piece": prober.tokenizer.processor.id_to_piece(meta_true_tail[0]),
            "false_token_piece": prober.tokenizer.processor.id_to_piece(meta_false_tail[0]),
            "true_token_id": meta_true_tail[0],
            "false_token_id": meta_false_tail[0],
            "add_bos": add_bos,
            **probe_stats,
        },
        "overall": overall,
        "datasets": per_dataset,
    }
    json_path = out_dir / "causal_intervention_mm.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    mode_str = f"{len(DEFAULT_FEW_SHOT_EXAMPLES)}-shot SFT chat" if sft else f"{len(DEFAULT_FEW_SHOT_EXAMPLES)}-shot"
    print(
        f"=== MM CAUSAL INTERVENTION ({model_label}, {mode_str} {resolved_true_word}/{resolved_false_word}, "
        f"probe=L{probe_layer}, intervene={resolved_intervene_layers}) ==="
    )
    print(
        f"  train={resolved_train} | proj_diff={probe_stats['projection_diff']:.3f} | "
        f"scaled_norm={probe_stats['scaled_norm']:.3f}"
    )
    for name, entry in [("overall", overall), *per_dataset.items()]:
        c = entry["conditions"]
        nie = entry["nie"]
        corr = entry["correlation"]
        r_s = f"{corr['pearson_r_logit']:+.3f}" if corr["pearson_r_logit"] is not None else "n/a"
        rho_s = f"{corr['spearman_rho_logit']:+.3f}" if corr["spearman_rho_logit"] is not None else "n/a"
        p_auc_s = f"{corr['probe_auroc']:.3f}" if corr["probe_auroc"] is not None else "n/a"
        print(
            f"  {name:18s}: "
            f"P_diff T[{c['none']['p_diff_true_mean']:+.4f} / {c['add']['p_diff_true_mean']:+.4f} / {c['subtract']['p_diff_true_mean']:+.4f}] "
            f"F[{c['none']['p_diff_false_mean']:+.4f} / {c['add']['p_diff_false_mean']:+.4f} / {c['subtract']['p_diff_false_mean']:+.4f}] | "
            f"NIE(add→F)={nie['p_diff_nie_add_false']:+.4f} NIE(sub→T)={nie['p_diff_nie_sub_true']:+.4f} | "
            f"r={r_s} rho={rho_s} probe_AUROC={p_auc_s}"
        )
    print(f"Saved report to {json_path}")
    print(f"Saved intervention plot to {interv_plot}")
    print(f"Saved correlation plot to {corr_plot}")
    return report


def _parse_csv_list(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip():
        return None
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_int_list(raw: str | None) -> list[int] | None:
    if raw is None or not raw.strip():
        return None
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Optional TOML config (reuses datasets/model/tokenizer).")
    parser.add_argument("--model", type=str, help="Run directory or direct .pt checkpoint path.")
    parser.add_argument("--checkpoint", type=str, help="Optional checkpoint inside --model dir.")
    parser.add_argument("--tokenizer", type=str, help="Path to SentencePiece tokenizer.model.")
    parser.add_argument(
        "--dataset",
        dest="datasets",
        action="append",
        help="Dataset CSV as NAME=PATH or PATH (repeatable; overrides TOML datasets).",
    )
    parser.add_argument(
        "--train-datasets",
        type=str,
        default=None,
        help="Comma-separated datasets used to fit the MM probe (default: citta_mondo_it,neg_citta_it).",
    )
    parser.add_argument(
        "--eval-datasets",
        type=str,
        default=None,
        help="Comma-separated held-out datasets for intervention (default: remaining datasets).",
    )
    parser.add_argument("--statement-col", type=str, help="CSV column containing statements.")
    parser.add_argument("--label-col", type=str, help="CSV column containing binary labels (0/1).")
    parser.add_argument("--layer", dest="probe_layer", type=int, default=15, help="Layer for MM probe extraction (default: 15).")
    parser.add_argument("--intervene-start", type=int, default=10, help="First layer to patch (default: 10).")
    parser.add_argument(
        "--intervene-layers",
        type=str,
        default=None,
        help="Optional explicit comma-separated layer indices to patch (overrides --intervene-start..--layer).",
    )
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier on projection_diff scaling (default: 1.0).")
    parser.add_argument("--output-dir", type=str, help="Output directory for JSON report and plots/.")
    parser.add_argument("--batch-size", type=int, help="Batch size for scoring (default: 16).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Execution device.")
    parser.add_argument(
        "--sft",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the PavuLLMo SFT multi-turn chat template (<system>/<user>/<assistant>).",
    )
    parser.add_argument("--system-prompt", type=str, help="Optional custom system prompt when --sft is enabled.")
    parser.add_argument("--true-word", type=str, default=None, help="True label word (default: Sì for --sft, sì otherwise).")
    parser.add_argument("--false-word", type=str, default=None, help="False label word (default: No for --sft, no otherwise).")
    parser.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-period", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    data: dict[str, Any] = {}
    if args.config is not None:
        cfg_path = args.config.expanduser()
        if not cfg_path.is_file():
            raise FileNotFoundError(f"config file not found: {cfg_path}")
        with cfg_path.open("rb") as handle:
            loaded = tomllib.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"config file must be a TOML table: {cfg_path}")
        for key in (
            "model",
            "checkpoint",
            "tokenizer",
            "datasets",
            "statement_col",
            "label_col",
            "output_dir",
            "batch_size",
            "device",
            "sft",
            "system_prompt",
            "add_bos",
            "require_period",
        ):
            if key in loaded:
                data[key] = loaded[key]

    for key in (
        "model",
        "checkpoint",
        "tokenizer",
        "statement_col",
        "label_col",
        "output_dir",
        "batch_size",
        "device",
        "sft",
        "system_prompt",
    ):
        val = getattr(args, key)
        if val is not None:
            data[key] = val
    if args.datasets:
        data["datasets"] = _parse_dataset_entries(args.datasets)

    for required in ("model", "tokenizer", "datasets", "output_dir"):
        if required not in data or not data[required]:
            raise ValueError(f"missing required option: --{required.replace('_', '-')}")

    run_causal_intervention(
        model_path=str(data["model"]),
        tokenizer_path=str(data["tokenizer"]),
        datasets={str(k): str(v) for k, v in data["datasets"].items()},
        output_dir=str(data["output_dir"]),
        train_datasets=_parse_csv_list(args.train_datasets),
        eval_datasets=_parse_csv_list(args.eval_datasets),
        checkpoint=str(data["checkpoint"]) if data.get("checkpoint") else None,
        statement_col=str(data.get("statement_col", "statement")),
        label_col=str(data.get("label_col", "label")),
        probe_layer=int(args.probe_layer),
        intervene_start=int(args.intervene_start),
        intervene_layers=_parse_int_list(args.intervene_layers),
        scale=float(args.scale),
        batch_size=int(data.get("batch_size", 16)),
        device_choice=str(data.get("device", "auto")),
        sft=bool(data.get("sft", False)),
        system_prompt=str(data["system_prompt"]) if data.get("system_prompt") is not None else None,
        true_word=args.true_word,
        false_word=args.false_word,
        add_bos=bool(data.get("add_bos", True)),
        require_period=bool(data.get("require_period", True)),
    )


if __name__ == "__main__":
    main()
