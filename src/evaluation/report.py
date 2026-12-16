"""Markdown, CSV, and Matplotlib reporting for benchmark evaluations."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any

from evaluation.models.metadata import format_flops, format_tokens


def _format_score(score: float | None, stderr: float | None = None) -> str:
    if score is None or not math.isfinite(score):
        return "-"
    # Display fractional accuracy-like metrics cleanly, and raw values otherwise.
    value_str = f"{score:.4f}"
    if stderr is not None and math.isfinite(stderr):
        return f"{value_str} ± {stderr:.4f}"
    return value_str


def _budget_flops(budget: dict[str, Any]) -> float:
    non_emb = float(budget.get("compute_flops_non_emb") or 0.0)
    if non_emb > 0.0:
        return non_emb
    return float(budget.get("compute_flops_total") or 0.0)


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        escaped = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in row]
        lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)


def _write_summary_csv(records: list[dict[str, Any]], csv_path: Path) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "eval_name",
        "model_id",
        "role",
        "backend",
        "checkpoint_label",
        "step",
        "tokens_seen",
        "parameters_total",
        "parameters_non_embedding",
        "training_tokens",
        "italian_tokens",
        "compute_flops_non_emb",
        "compute_flops_total",
        "suite_name",
        "suite_kind",
        "task",
        "metric_name",
        "score",
        "stderr",
        "is_group",
        "macro_average",
        "duration_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            budget = rec.get("budget") or {}
            ckpt = rec.get("checkpoint") or {}
            suite = rec.get("suite") or {}
            tasks = suite.get("tasks") or []
            base_row = {
                "eval_name": rec.get("eval_name", ""),
                "model_id": rec.get("model_id", ""),
                "role": rec.get("role", ""),
                "backend": rec.get("backend", ""),
                "checkpoint_label": rec.get("checkpoint_label", ""),
                "step": ckpt.get("step", 0),
                "tokens_seen": ckpt.get("tokens_seen", 0),
                "parameters_total": budget.get("parameters_total", 0),
                "parameters_non_embedding": budget.get("parameters_non_embedding", 0),
                "training_tokens": budget.get("training_tokens", 0),
                "italian_tokens": budget.get("italian_tokens", 0),
                "compute_flops_non_emb": budget.get("compute_flops_non_emb", 0.0),
                "compute_flops_total": budget.get("compute_flops_total", 0.0),
                "suite_name": suite.get("suite_name", ""),
                "suite_kind": suite.get("suite_kind", ""),
                "macro_average": suite.get("macro_average"),
                "duration_seconds": suite.get("duration_seconds", 0.0),
            }
            for task in tasks:
                writer.writerow(
                    {
                        **base_row,
                        "task": task.get("task", ""),
                        "metric_name": task.get("metric_name", ""),
                        "score": task.get("score"),
                        "stderr": task.get("stderr"),
                        "is_group": task.get("is_group", False),
                    }
                )
    return csv_path


def _latest_records_per_model_suite(
    records: list[dict[str, Any]], suite_name: str
) -> list[dict[str, Any]]:
    by_model: dict[str, dict[str, Any]] = {}
    for rec in records:
        if (rec.get("suite") or {}).get("suite_name") != suite_name:
            continue
        model_id = str(rec.get("model_id", ""))
        step = int((rec.get("checkpoint") or {}).get("step", 0))
        prev = by_model.get(model_id)
        if prev is None or step >= int((prev.get("checkpoint") or {}).get("step", 0)):
            by_model[model_id] = rec
    return list(by_model.values())


def _generate_plots(records: list[dict[str, Any]], report_dir: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots: list[Path] = []
    suite_names = list(
        dict.fromkeys(
            str((rec.get("suite") or {}).get("suite_name", ""))
            for rec in records
            if (rec.get("suite") or {}).get("suite_name")
        )
    )

    for suite_name in suite_names:
        latest = _latest_records_per_model_suite(records, suite_name)
        valid_macro = [
            rec
            for rec in latest
            if isinstance((rec.get("suite") or {}).get("macro_average"), (int, float))
        ]
        if valid_macro:
            fig, ax = plt.subplots(figsize=(8, max(3.5, 0.55 * len(valid_macro) + 1.2)))
            labels = [str(rec.get("model_id", "")) for rec in valid_macro]
            scores = [float(rec["suite"]["macro_average"]) for rec in valid_macro]
            y_pos = list(range(len(labels)))
            ax.barh(y_pos, scores, color="#3b76bd")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels)
            ax.invert_yaxis()
            ax.set_xlabel("Macro Average Score")
            ax.set_title(f"{suite_name} — Model Comparison")
            ax.grid(axis="x", linestyle="--", alpha=0.4)
            for idx, score in enumerate(scores):
                ax.text(score, idx, f" {score:.3f}", va="center", fontsize=9)
            fig.tight_layout()
            out_path = report_dir / f"comparison_{suite_name}.png"
            fig.savefig(out_path, dpi=150)
            plt.close(fig)
            plots.append(out_path)

        # Compute-efficiency scatter/trajectory plot (score vs log10 FLOPs).
        suite_records = [
            rec
            for rec in records
            if (rec.get("suite") or {}).get("suite_name") == suite_name
            and isinstance((rec.get("suite") or {}).get("macro_average"), (int, float))
            and _budget_flops(rec.get("budget") or {}) > 0.0
        ]
        if suite_records:
            fig, ax = plt.subplots(figsize=(8, 5))
            by_model: dict[str, list[dict[str, Any]]] = {}
            for rec in suite_records:
                by_model.setdefault(str(rec.get("model_id", "")), []).append(rec)

            for model_id, items in by_model.items():
                items.sort(key=lambda r: _budget_flops(r.get("budget") or {}))
                xs = [_budget_flops(r.get("budget") or {}) for r in items]
                ys = [float(r["suite"]["macro_average"]) for r in items]
                if len(items) > 1:
                    ax.plot(xs, ys, marker="o", linewidth=2, label=f"{model_id} (trajectory)")
                else:
                    ax.scatter(xs, ys, s=75, label=model_id)
                    ax.annotate(
                        model_id,
                        (xs[0], ys[0]),
                        textcoords="offset points",
                        xytext=(5, 5),
                        fontsize=8,
                    )

            ax.set_xscale("log")
            ax.set_xlabel("Training Compute (FLOPs, 6ND)")
            ax.set_ylabel("Macro Average Score")
            ax.set_title(f"{suite_name} — Compute Efficiency")
            ax.grid(True, which="both", linestyle="--", alpha=0.35)
            ax.legend(fontsize=8, loc="best")
            fig.tight_layout()
            eff_path = report_dir / f"compute_efficiency_{suite_name}.png"
            fig.savefig(eff_path, dpi=150)
            plt.close(fig)
            plots.append(eff_path)

        # Per-model checkpoint trajectory plot when >1 checkpoint exists.
        by_model_traj: dict[str, list[dict[str, Any]]] = {}
        for rec in records:
            if (rec.get("suite") or {}).get("suite_name") != suite_name:
                continue
            by_model_traj.setdefault(str(rec.get("model_id", "")), []).append(rec)

        for model_id, items in by_model_traj.items():
            if len(items) <= 1:
                continue
            items.sort(key=lambda r: int((r.get("checkpoint") or {}).get("step", 0)))
            xs = [
                int((r.get("checkpoint") or {}).get("tokens_seen") or (r.get("checkpoint") or {}).get("step", 0))
                for r in items
            ]
            use_tokens = any(
                int((r.get("checkpoint") or {}).get("tokens_seen", 0)) > 0 for r in items
            )
            fig, ax = plt.subplots(figsize=(8, 4.8))
            macro_ys = [
                float(r["suite"]["macro_average"])
                if isinstance((r.get("suite") or {}).get("macro_average"), (int, float))
                else float("nan")
                for r in items
            ]
            ax.plot(xs, macro_ys, marker="o", linewidth=2.2, label="macro_average", color="black")

            task_names = list(
                dict.fromkeys(
                    str(t.get("task", ""))
                    for r in items
                    for t in ((r.get("suite") or {}).get("tasks") or [])
                    if not t.get("is_group", False)
                )
            )[:6]
            for tname in task_names:
                tys = []
                for r in items:
                    found = next(
                        (
                            t.get("score")
                            for t in ((r.get("suite") or {}).get("tasks") or [])
                            if t.get("task") == tname
                        ),
                        float("nan"),
                    )
                    tys.append(float(found) if found is not None else float("nan"))
                ax.plot(xs, tys, marker=".", alpha=0.75, linestyle="--", label=tname)

            ax.set_xlabel("Training Tokens Seen" if use_tokens else "Optimizer Step")
            ax.set_ylabel("Score")
            ax.set_title(f"{model_id} — {suite_name} Trajectory")
            ax.grid(True, linestyle="--", alpha=0.4)
            ax.legend(fontsize=8, loc="best")
            fig.tight_layout()
            traj_path = report_dir / f"trajectory_{model_id}_{suite_name}.png"
            fig.savefig(traj_path, dpi=150)
            plt.close(fig)
            plots.append(traj_path)

    return plots


def generate_eval_report(
    run_dir: Path,
    records: list[dict[str, Any]],
    *,
    generate_plots: bool = True,
) -> dict[str, Path]:
    """Write Markdown summary, flat CSV, and optional comparison/trajectory plots."""
    report_dir = run_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    csv_path = _write_summary_csv(records, report_dir / "summary.csv")

    sections: list[str] = [f"# Evaluation Report: `{run_dir.name}`\n"]

    # 1. Model Overview & Compute Budget
    seen_model_ckpts: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in records:
        key = (str(rec.get("model_id", "")), str(rec.get("checkpoint_label", "")))
        seen_model_ckpts.setdefault(key, rec)

    budget_rows: list[list[str]] = []
    for (model_id, ckpt_label), rec in seen_model_ckpts.items():
        budget = rec.get("budget") or {}
        tokens = int(budget.get("training_tokens") or 0)
        tokens_str = format_tokens(tokens)
        if tokens > 0 and not budget.get("training_tokens_exact", False):
            tokens_str = f"~{tokens_str}"
        budget_rows.append(
            [
                model_id,
                ckpt_label or "-",
                str(rec.get("role", "")),
                str(rec.get("backend", "")),
                format_tokens(int(budget.get("parameters_total") or 0)),
                format_tokens(int(budget.get("parameters_non_embedding") or 0)),
                tokens_str,
                format_tokens(int(budget.get("italian_tokens") or 0)),
                format_flops(_budget_flops(budget)),
                str(budget.get("compute_budget_note") or budget.get("citation") or "-"),
            ]
        )
    sections.append("## Model Overview & Compute Budgets\n")
    sections.append(
        _markdown_table(
            [
                "Model",
                "Checkpoint",
                "Role",
                "Backend",
                "Params (Total)",
                "Params (Non-Emb)",
                "Train Tokens",
                "IT Tokens",
                "Est. FLOPs (6ND)",
                "Notes / Citation",
            ],
            budget_rows,
        )
        + "\n"
    )

    # 2. Per-Suite Model Comparison (final/latest checkpoint per model)
    suite_names = list(
        dict.fromkeys(
            str((rec.get("suite") or {}).get("suite_name", ""))
            for rec in records
            if (rec.get("suite") or {}).get("suite_name")
        )
    )
    for suite_name in suite_names:
        latest = _latest_records_per_model_suite(records, suite_name)
        task_names = list(
            dict.fromkeys(
                str(t.get("task", ""))
                for rec in latest
                for t in ((rec.get("suite") or {}).get("tasks") or [])
            )
        )
        headers = ["Model", "Checkpoint", "Train Tokens", "FLOPs (6ND)", *task_names, "Macro Avg"]
        rows: list[list[str]] = []
        for rec in latest:
            budget = rec.get("budget") or {}
            suite = rec.get("suite") or {}
            task_map = {t.get("task"): t for t in (suite.get("tasks") or [])}
            row = [
                str(rec.get("model_id", "")),
                str(rec.get("checkpoint_label", "-")),
                format_tokens(int(budget.get("training_tokens") or 0)),
                format_flops(_budget_flops(budget)),
            ]
            for tname in task_names:
                t = task_map.get(tname)
                row.append(
                    _format_score(t.get("score"), t.get("stderr")) if t else "-"
                )
            row.append(_format_score(suite.get("macro_average")))
            rows.append(row)
        sections.append(f"## Suite: `{suite_name}`\n")
        sections.append(_markdown_table(headers, rows) + "\n")

    # 3. Checkpoint Trajectories
    traj_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in records:
        key = (
            str(rec.get("model_id", "")),
            str((rec.get("suite") or {}).get("suite_name", "")),
        )
        traj_groups.setdefault(key, []).append(rec)

    has_trajectories = any(len(items) > 1 for items in traj_groups.values())
    if has_trajectories:
        sections.append("## Pre-training Checkpoint Trajectories\n")
        for (model_id, suite_name), items in traj_groups.items():
            if len(items) <= 1:
                continue
            items.sort(key=lambda r: int((r.get("checkpoint") or {}).get("step", 0)))
            task_names = list(
                dict.fromkeys(
                    str(t.get("task", ""))
                    for rec in items
                    for t in ((rec.get("suite") or {}).get("tasks") or [])
                )
            )
            headers = ["Step", "Tokens Seen", "FLOPs (6ND)", *task_names, "Macro Avg"]
            rows = []
            for rec in items:
                ckpt = rec.get("checkpoint") or {}
                budget = rec.get("budget") or {}
                suite = rec.get("suite") or {}
                task_map = {t.get("task"): t for t in (suite.get("tasks") or [])}
                row = [
                    str(ckpt.get("step", 0)),
                    format_tokens(int(ckpt.get("tokens_seen") or 0)),
                    format_flops(_budget_flops(budget)),
                ]
                for tname in task_names:
                    t = task_map.get(tname)
                    row.append(_format_score(t.get("score"), t.get("stderr")) if t else "-")
                row.append(_format_score(suite.get("macro_average")))
                rows.append(row)
            sections.append(f"### `{model_id}` on `{suite_name}`\n")
            sections.append(_markdown_table(headers, rows) + "\n")

    plots: list[Path] = []
    if generate_plots and records:
        plots = _generate_plots(records, report_dir)
        if plots:
            sections.append("## Plots\n")
            for plot_path in plots:
                sections.append(f"- `{plot_path.name}`")
            sections.append("")

    md_path = report_dir / "summary.md"
    md_path.write_text("\n".join(sections), encoding="utf-8")
    return {"markdown": md_path, "csv": csv_path, "report_dir": report_dir}
