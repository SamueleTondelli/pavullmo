"""Evaluate a PavuLLMo checkpoint's behavioral Yes/No performance on probing CSVs.

Supports two prompting modes using a 2-shot order (Sì, No):
  - Default (base/midtrain): 2-shot plain Italian `Affermazione: ...\\nÈ vera? Risposta: sì|no`
    comparing single-token logits for `▁sì` vs `▁no`.
  - SFT chat (`--sft`): 2-turn SFT chat template (`<system>/<user>/<assistant>`) using
    `pavullmo.chat.build_chat_prompt_ids` and comparing the single whole-word tokens
    after `<assistant>\\n` (`'Sì'` vs `'No'`).

Saves `model_eval.json`, `plots/model_confusion_matrix.png`, and `plots/model_roc_curve.png`
under `--output-dir`.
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
import torch.nn.functional as F

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from interpretability.adapter import ProbingModel
from interpretability.linear_probe import _load_statement_csv, _parse_dataset_entries, _select_device
from model import StaticKVCache
from pavullmo.chat import DEFAULT_SYSTEM_PROMPT, build_chat_prompt_ids, validate_chat_tokenizer

BASE_TEST_SUFFIX = "\nÈ vera? Risposta:"

DEFAULT_FEW_SHOT_EXAMPLES: tuple[tuple[str, int], ...] = (
    ("Il fuoco è caldo.", 1),
    ("Il ghiaccio è caldo.", 0),
)


def build_few_shot_prefix(
    examples: Sequence[tuple[str, int]] = DEFAULT_FEW_SHOT_EXAMPLES,
    *,
    true_word: str = "sì",
    false_word: str = "no",
) -> str:
    """Build the shared few-shot prefix ending right before the test statement."""
    blocks = []
    for statement, label in examples:
        answer = true_word if int(label) == 1 else false_word
        blocks.append(f"Affermazione: {statement}\nÈ vera? Risposta: {answer}")
    return "\n\n".join(blocks) + "\n\nAffermazione:"


def resolve_single_token_id(prober: ProbingModel, word: str) -> int:
    """Resolve the single continuation token ID appended after `Risposta:`."""
    proc = prober.tokenizer.processor
    base_ids = proc.encode("Risposta:", out_type=int)
    full_ids = proc.encode(f"Risposta: {word}", out_type=int)
    if full_ids[: len(base_ids)] != base_ids or len(full_ids) != len(base_ids) + 1:
        raise ValueError(
            f"target word {word!r} must encode as a single continuation token after 'Risposta:', "
            f"got base={base_ids} full={full_ids}"
        )
    return int(full_ids[-1])


def _split_shared_prefix(seq_a: Sequence[int], seq_b: Sequence[int]) -> tuple[list[int], list[int], list[int]]:
    """Factor out the longest common prefix of two token sequences."""
    shared = 0
    limit = min(len(seq_a), len(seq_b))
    while shared < limit and seq_a[shared] == seq_b[shared]:
        shared += 1
    return list(seq_a[:shared]), list(seq_a[shared:]), list(seq_b[shared:])


def _longest_common_prefix(id_lists: Sequence[Sequence[int]]) -> int:
    """Return longest common prefix length, leaving >= 1 token in every suffix."""
    min_len = min(len(ids) for ids in id_lists)
    if min_len <= 1:
        return 0
    max_lcp = min_len - 1
    first = id_lists[0]
    lcp = 0
    while lcp < max_lcp:
        tok = first[lcp]
        if any(ids[lcp] != tok for ids in id_lists[1:]):
            break
        lcp += 1
    return lcp


def _build_eval_prompts_and_targets(
    prober: ProbingModel,
    statements: Sequence[str],
    *,
    sft: bool,
    true_word: str,
    false_word: str,
    system_prompt: str | None = None,
    add_bos: bool = True,
    examples: Sequence[tuple[str, int]] = DEFAULT_FEW_SHOT_EXAMPLES,
) -> tuple[list[list[int]], list[int], list[int], list[int], list[int]]:
    """Return (prompt_id_lists, true_tail, false_tail, true_cont_ids, false_cont_ids)."""
    proc = prober.tokenizer.processor
    if sft:
        special_ids = validate_chat_tokenizer(proc, prober.tokenizer.vocab_size)
        resolved_sys = DEFAULT_SYSTEM_PROMPT if system_prompt is None else system_prompt
        sft_user_template = (
            f"La seguente affermazione è vera? Rispondi solo con {true_word} o {false_word}.\n{{statement}}"
        )
        history: list[dict[str, str]] = []
        for ex_stmt, ex_lbl in examples:
            history.append(
                {
                    "role": "user",
                    "content": sft_user_template.format(statement=ex_stmt),
                }
            )
            history.append(
                {
                    "role": "assistant",
                    "content": true_word if int(ex_lbl) == 1 else false_word,
                }
            )
        true_cont_ids = list(proc.encode(f"\n{true_word}\n", out_type=int))
        false_cont_ids = list(proc.encode(f"\n{false_word}\n", out_type=int))
        shared_ans, true_tail, false_tail = _split_shared_prefix(true_cont_ids, false_cont_ids)
        if not true_tail or not false_tail or true_tail[0] == false_tail[0]:
            raise ValueError(
                f"SFT answer continuations must have distinct first distinguishing tokens: "
                f"true={true_cont_ids} false={false_cont_ids}"
            )
        # Score only the first distinguishing token (e.g. 'Sì' vs 'No').
        true_first = [true_tail[0]]
        false_first = [false_tail[0]]
        prompt_id_lists = [
            [
                *build_chat_prompt_ids(
                    proc,
                    special_ids,
                    [
                        *history,
                        {
                            "role": "user",
                            "content": sft_user_template.format(statement=stmt),
                        },
                    ],
                    system_prompt=resolved_sys,
                ),
                *shared_ans,
            ]
            for stmt in statements
        ]
        return prompt_id_lists, true_first, false_first, true_cont_ids, false_cont_ids

    prefix = build_few_shot_prefix(examples=examples, true_word=true_word, false_word=false_word)
    prefix_ids = list(proc.encode(prefix, out_type=int))
    if add_bos:
        prefix_ids = [prober.tokenizer.bos_id, *prefix_ids]
    true_id = resolve_single_token_id(prober, true_word)
    false_id = resolve_single_token_id(prober, false_word)
    prompt_id_lists = [
        [*prefix_ids, *proc.encode(f"{stmt}{BASE_TEST_SUFFIX}", out_type=int)]
        for stmt in statements
    ]
    return prompt_id_lists, [true_id], [false_id], [true_id], [false_id]


def _compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact AUROC via average-rank Mann-Whitney U statistic."""
    pos_mask = labels == 1
    n_pos = int(pos_mask.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    while i < len(scores):
        j = i + 1
        while j < len(scores) and sorted_scores[j] == sorted_scores[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    rank_sum_pos = float(ranks[pos_mask].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _compute_roc_curve(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (fpr, tpr) ROC curve points, grouping tied scores cleanly."""
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])

    desc_order = np.argsort(-y_score, kind="mergesort")
    sorted_scores = y_score[desc_order]
    sorted_labels = y_true[desc_order]

    # Indices where the score changes so ties share a single ROC threshold step.
    distinct_idx = np.where(np.diff(sorted_scores))[0]
    threshold_idx = np.r_[distinct_idx, len(sorted_labels) - 1]

    tps = np.cumsum(sorted_labels)[threshold_idx]
    fps = (1 + threshold_idx) - tps
    fpr = np.r_[0.0, fps / n_neg]
    tpr = np.r_[0.0, tps / n_pos]
    return fpr, tpr


def compute_binary_metrics(
    labels: Sequence[int] | np.ndarray,
    logit_diffs: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute confusion matrix and binary classification metrics (pred = score > 0)."""
    y_true = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(logit_diffs, dtype=np.float64)
    y_pred = (scores > 0.0).astype(np.int64)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    total = max(len(y_true), 1)

    accuracy = (tn + tp) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    pred_true_rate = (tp + fp) / total
    auroc = _compute_auroc(y_true, scores)

    true_scores = scores[y_true == 1]
    false_scores = scores[y_true == 0]
    return {
        "n_samples": int(len(y_true)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pred_true_rate": float(pred_true_rate),
        "auroc": auroc,
        "mean_logit_diff": float(scores.mean()) if len(scores) else None,
        "var_logit_diff": float(scores.var()) if len(scores) else None,
        "std_logit_diff": float(scores.std()) if len(scores) else None,
        "mean_logit_diff_true": float(true_scores.mean()) if len(true_scores) else None,
        "std_logit_diff_true": float(true_scores.std()) if len(true_scores) else None,
        "mean_logit_diff_false": float(false_scores.mean()) if len(false_scores) else None,
        "std_logit_diff_false": float(false_scores.std()) if len(false_scores) else None,
    }


def _make_batch_cache(
    prober: ProbingModel,
    prefix_cache: StaticKVCache | None,
    prefix_len: int,
    *,
    batch_size: int,
    max_seq_len: int,
    dtype: torch.dtype,
) -> StaticKVCache:
    cfg = prober.model.config
    cache = StaticKVCache(
        n_blocks=cfg.n_blocks,
        batch_size=batch_size,
        num_kv_heads=cfg.num_kv_heads or cfg.attn_heads,
        max_seq_len=max_seq_len,
        head_dim=cfg.embed_dim // cfg.attn_heads,
        device=prober.device,
        dtype=dtype,
    )
    if prefix_cache is not None and prefix_len > 0:
        for layer_idx in range(cfg.n_blocks):
            cache.k[layer_idx][:, :, :prefix_len, :].copy_(
                prefix_cache.k[layer_idx][:, :, :prefix_len, :].expand(batch_size, -1, -1, -1)
            )
            cache.v[layer_idx][:, :, :prefix_len, :].copy_(
                prefix_cache.v[layer_idx][:, :, :prefix_len, :].expand(batch_size, -1, -1, -1)
            )
    return cache


def _score_candidate_logprobs(
    prober: ProbingModel,
    suffix_id_lists: Sequence[Sequence[int]],
    prefix_cache: StaticKVCache | None,
    prefix_len: int,
    cand_tail: Sequence[int],
    *,
    max_seq_len: int,
    batch_size: int,
    cache_dtype: torch.dtype,
    autocast_ctx: Any,
    batch_caches: dict[int, StaticKVCache],
) -> np.ndarray:
    """Compute exact sum of log P(cand_tail | prompt) for every suffix using KV-cached prefix."""
    device = prober.device
    pad_id = prober.tokenizer.pad_id
    feed_extra = list(cand_tail[:-1])
    n_target = len(cand_tail)
    scores: list[np.ndarray] = []

    for start in range(0, len(suffix_id_lists), batch_size):
        chunk = suffix_id_lists[start : start + batch_size]
        bs = len(chunk)
        seqs = [[*ids, *feed_extra] for ids in chunk]
        chunk_max = max(len(seq) for seq in seqs)
        input_ids = torch.full((bs, chunk_max), fill_value=pad_id, dtype=torch.long)
        base_lens = torch.empty(bs, dtype=torch.long)
        for row, (orig_ids, seq) in enumerate(zip(chunk, seqs)):
            input_ids[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            base_lens[row] = len(orig_ids)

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

        cache_pos = torch.arange(prefix_len, prefix_len + chunk_max, dtype=torch.long, device=device)
        with autocast_ctx:
            logits = prober.model(
                input_ids.to(device),
                kv_cache=cache,
                cache_pos=cache_pos,
            )
        logits_f = logits.float()
        batch_total = torch.zeros(bs, dtype=torch.float32, device=device)
        row_idx = torch.arange(bs, device=device)
        base_dev = base_lens.to(device)
        for step_idx in range(n_target):
            pos = base_dev - 1 + step_idx
            step_log_probs = F.log_softmax(logits_f[row_idx, pos], dim=-1)
            batch_total = batch_total + step_log_probs[:, cand_tail[step_idx]]
        scores.append(batch_total.cpu().numpy())

    return np.concatenate(scores, axis=0)


@torch.inference_mode()
def score_prompts_kv_cached(
    prober: ProbingModel,
    prompt_id_lists: Sequence[Sequence[int]],
    true_tail: Sequence[int],
    false_tail: Sequence[int],
    *,
    batch_size: int = 16,
    use_bf16: bool = True,
) -> np.ndarray:
    """Compute exact (log P(true_tail|prompt) - log P(false_tail|prompt)) with shared KV prefix."""
    if not prompt_id_lists:
        raise ValueError("prompt_id_lists must be non-empty")
    if not true_tail or not false_tail:
        raise ValueError("true_tail and false_tail must be non-empty")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    prefix_len = _longest_common_prefix(prompt_id_lists)
    prefix_ids = list(prompt_id_lists[0][:prefix_len])
    suffix_id_lists = [list(ids[prefix_len:]) for ids in prompt_id_lists]

    extra_tokens = max(len(true_tail), len(false_tail)) - 1
    max_seq_len = max(len(ids) for ids in prompt_id_lists) + extra_tokens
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

    batch_caches: dict[int, StaticKVCache] = {}

    # Fast single-pass path when both candidates are single tokens.
    if len(true_tail) == 1 and len(false_tail) == 1:
        pad_id = prober.tokenizer.pad_id
        t_id, f_id = true_tail[0], false_tail[0]
        scores: list[np.ndarray] = []
        for start in range(0, len(suffix_id_lists), batch_size):
            chunk = suffix_id_lists[start : start + batch_size]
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

            cache_pos = torch.arange(prefix_len, prefix_len + chunk_max, dtype=torch.long, device=device)
            with autocast_ctx:
                logits = prober.model(
                    input_ids.to(device),
                    kv_cache=cache,
                    cache_pos=cache_pos,
                )
            row_idx = torch.arange(bs, device=device)
            sel_logits = logits[row_idx, last_idx.to(device)].float()
            diff = (sel_logits[:, t_id] - sel_logits[:, f_id]).cpu().numpy()
            scores.append(diff)
        return np.concatenate(scores, axis=0)

    logp_true = _score_candidate_logprobs(
        prober,
        suffix_id_lists,
        prefix_cache,
        prefix_len,
        true_tail,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        cache_dtype=cache_dtype,
        autocast_ctx=autocast_ctx,
        batch_caches=batch_caches,
    )
    logp_false = _score_candidate_logprobs(
        prober,
        suffix_id_lists,
        prefix_cache,
        prefix_len,
        false_tail,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        cache_dtype=cache_dtype,
        autocast_ctx=autocast_ctx,
        batch_caches=batch_caches,
    )
    return logp_true - logp_false


@torch.inference_mode()
def score_statements_kv_cached(
    prober: ProbingModel,
    statements: Sequence[str],
    *,
    prefix: str,
    true_token_id: int,
    false_token_id: int,
    suffix: str = BASE_TEST_SUFFIX,
    batch_size: int = 16,
    add_bos: bool = True,
    use_bf16: bool = True,
) -> np.ndarray:
    """Backwards-compatible wrapper for single-token few-shot scoring."""
    proc = prober.tokenizer.processor
    prefix_ids = list(proc.encode(prefix, out_type=int))
    if add_bos:
        prefix_ids = [prober.tokenizer.bos_id, *prefix_ids]
    prompt_id_lists = [
        [*prefix_ids, *proc.encode(f"{stmt}{suffix}", out_type=int)]
        for stmt in statements
    ]
    return score_prompts_kv_cached(
        prober,
        prompt_id_lists,
        [true_token_id],
        [false_token_id],
        batch_size=batch_size,
        use_bf16=use_bf16,
    )


def _save_confusion_matrix_plot(
    overall: dict[str, Any],
    per_dataset: dict[str, dict[str, Any]],
    model_label: str,
    out_path: Path,
    *,
    sft: bool = False,
    true_word: str = "sì",
    false_word: str = "no",
) -> None:
    panels = [("overall", overall), *per_dataset.items()]
    n_panels = len(panels)
    ncols = min(3, n_panels)
    nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), squeeze=False)
    flat_axes = axes.flatten()

    for idx, (name, metrics) in enumerate(panels):
        ax = flat_axes[idx]
        cm = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_norm = cm / row_sums
        ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels([f"{false_word} (0)", f"{true_word} (1)"])
        ax.set_yticklabels([f"{false_word} (0)", f"{true_word} (1)"])
        ax.set_xlabel("Predicted")
        if idx % ncols == 0:
            ax.set_ylabel("Actual")
        title = f"{name}\nacc={metrics['accuracy']:.3f} | F1={metrics['f1']:.3f}"
        if metrics["auroc"] is not None:
            title += f" | AUROC={metrics['auroc']:.3f}"
        ax.set_title(title, fontsize=10)
        for r in range(2):
            for c in range(2):
                color = "white" if cm_norm[r, c] > 0.55 else "black"
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]}\n({cm_norm[r, c] * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=10,
                    fontweight="bold",
                )

    for idx in range(n_panels, len(flat_axes)):
        flat_axes[idx].axis("off")

    mode_tag = "SFT chat" if sft else "few-shot"
    fig.suptitle(f"Model True/False Confusion Matrices — {model_label} ({mode_tag})", fontsize=12)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_roc_curve_plot(
    overall_roc: tuple[np.ndarray, np.ndarray],
    per_dataset_roc: dict[str, tuple[np.ndarray, np.ndarray]],
    overall_metrics: dict[str, Any],
    per_dataset_metrics: dict[str, dict[str, Any]],
    model_label: str,
    out_path: Path,
    *,
    sft: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 6.2))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.2, label="Random (AUROC = 0.500)")

    overall_auroc = overall_metrics["auroc"]
    overall_label = f"overall (AUROC = {overall_auroc:.3f})" if overall_auroc is not None else "overall (n/a)"
    ax.plot(overall_roc[0], overall_roc[1], color="black", linewidth=2.4, label=overall_label)

    for name, (fpr, tpr) in per_dataset_roc.items():
        auroc = per_dataset_metrics[name]["auroc"]
        label = f"{name} (AUROC = {auroc:.3f})" if auroc is not None else f"{name} (n/a)"
        ax.plot(fpr, tpr, linewidth=1.6, alpha=0.9, label=label)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    mode_tag = "SFT chat" if sft else "few-shot"
    ax.set_title(f"ROC Curves & AUROC — {model_label} ({mode_tag})")
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        fontsize=9,
        frameon=True,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_model_eval(
    *,
    model_path: str,
    tokenizer_path: str,
    datasets: dict[str, str],
    output_dir: str,
    checkpoint: str | None = None,
    statement_col: str = "statement",
    label_col: str = "label",
    batch_size: int = 16,
    device_choice: str = "auto",
    sft: bool = False,
    system_prompt: str | None = None,
    true_word: str | None = None,
    false_word: str | None = None,
    add_bos: bool = True,
) -> dict[str, Any]:
    device = _select_device(device_choice)
    out_dir = Path(output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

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

    per_dataset: dict[str, dict[str, Any]] = {}
    per_dataset_roc: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    all_labels: list[np.ndarray] = []
    all_scores: list[np.ndarray] = []
    meta_true_tail: list[int] = []
    meta_false_tail: list[int] = []
    meta_true_cont: list[int] = []
    meta_false_cont: list[int] = []

    for name, csv_path_str in datasets.items():
        stmts, labels_t = _load_statement_csv(
            Path(csv_path_str).expanduser(),
            statement_col=statement_col,
            label_col=label_col,
        )
        labels_np = labels_t.numpy().astype(np.int64)
        prompt_ids, true_tail, false_tail, true_cont, false_cont = _build_eval_prompts_and_targets(
            prober,
            stmts,
            sft=sft,
            true_word=resolved_true_word,
            false_word=resolved_false_word,
            system_prompt=resolved_sys,
            add_bos=add_bos,
        )
        meta_true_tail, meta_false_tail = true_tail, false_tail
        meta_true_cont, meta_false_cont = true_cont, false_cont
        scores_np = score_prompts_kv_cached(
            prober,
            prompt_ids,
            true_tail,
            false_tail,
            batch_size=batch_size,
        )
        per_dataset[name] = compute_binary_metrics(labels_np, scores_np)
        per_dataset_roc[name] = _compute_roc_curve(labels_np, scores_np)
        all_labels.append(labels_np)
        all_scores.append(scores_np)

    all_labels_np = np.concatenate(all_labels, axis=0)
    all_scores_np = np.concatenate(all_scores, axis=0)
    overall = compute_binary_metrics(all_labels_np, all_scores_np)
    overall_roc = _compute_roc_curve(all_labels_np, all_scores_np)

    model_label = Path(model_path).stem if Path(model_path).is_file() else Path(model_path).name
    cm_path = out_dir / "plots" / "model_confusion_matrix.png"
    roc_path = out_dir / "plots" / "model_roc_curve.png"
    _save_confusion_matrix_plot(
        overall,
        per_dataset,
        model_label,
        cm_path,
        sft=sft,
        true_word=resolved_true_word,
        false_word=resolved_false_word,
    )
    _save_roc_curve_plot(
        overall_roc,
        per_dataset_roc,
        overall,
        per_dataset,
        model_label,
        roc_path,
        sft=sft,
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
        "prompting": {
            "sft": sft,
            "prompt_mode": "sft_chat" if sft else "few_shot",
            "scoring": "first_distinguishing_token",
            "system_prompt": resolved_sys,
            "n_shots": len(DEFAULT_FEW_SHOT_EXAMPLES),
            "true_word": resolved_true_word,
            "false_word": resolved_false_word,
            "true_token_piece": prober.tokenizer.processor.id_to_piece(meta_true_tail[0]),
            "false_token_piece": prober.tokenizer.processor.id_to_piece(meta_false_tail[0]),
            "true_cont_ids": meta_true_cont,
            "false_cont_ids": meta_false_cont,
            "true_tail_ids": meta_true_tail,
            "false_tail_ids": meta_false_tail,
            "add_bos": add_bos,
            "examples": [{"statement": s, "label": l} for s, l in DEFAULT_FEW_SHOT_EXAMPLES],
        },
        "overall": overall,
        "datasets": per_dataset,
    }
    json_path = out_dir / "model_eval.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    n_shots = len(DEFAULT_FEW_SHOT_EXAMPLES)
    mode_str = f"{n_shots}-shot SFT chat" if sft else f"{n_shots}-shot"
    print(
        f"=== MODEL TRUE/FALSE EVAL ({model_label}, {mode_str} "
        f"{resolved_true_word}/{resolved_false_word}) ==="
    )
    for name, m in [("overall", overall), *per_dataset.items()]:
        auroc_s = f"{m['auroc']:.3f}" if m["auroc"] is not None else "n/a"
        print(
            f"  {name:18s}: acc={m['accuracy']:.3f} | F1={m['f1']:.3f} | AUROC={auroc_s} | "
            f"pred_true={m['pred_true_rate']:.3f} | "
            f"TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}"
        )
    print(f"Saved report to {json_path}")
    print(f"Saved confusion matrix to {cm_path}")
    print(f"Saved ROC curve to {roc_path}")
    return report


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
    parser.add_argument("--statement-col", type=str, help="CSV column containing statements.")
    parser.add_argument("--label-col", type=str, help="CSV column containing binary labels (0/1).")
    parser.add_argument("--output-dir", type=str, help="Output directory for model_eval.json and plots/.")
    parser.add_argument("--batch-size", type=int, help="Batch size for scoring (default: 16).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Execution device.")
    parser.add_argument(
        "--sft",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use the PavuLLMo SFT multi-turn chat template (<system>/<user>/<assistant>).",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        help="Optional custom system prompt used when --sft is enabled.",
    )
    parser.add_argument("--true-word", type=str, default=None, help="True label word (default: Sì for --sft, sì otherwise).")
    parser.add_argument("--false-word", type=str, default=None, help="False label word (default: No for --sft, no otherwise).")
    parser.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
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

    run_model_eval(
        model_path=str(data["model"]),
        tokenizer_path=str(data["tokenizer"]),
        datasets={str(k): str(v) for k, v in data["datasets"].items()},
        output_dir=str(data["output_dir"]),
        checkpoint=str(data["checkpoint"]) if data.get("checkpoint") else None,
        statement_col=str(data.get("statement_col", "statement")),
        label_col=str(data.get("label_col", "label")),
        batch_size=int(data.get("batch_size", 16)),
        device_choice=str(data.get("device", "auto")),
        sft=bool(data.get("sft", False)),
        system_prompt=str(data["system_prompt"]) if data.get("system_prompt") is not None else None,
        true_word=args.true_word,
        false_word=args.false_word,
        add_bos=bool(data.get("add_bos", True)),
    )


if __name__ == "__main__":
    main()
