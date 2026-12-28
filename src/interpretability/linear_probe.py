"""CLI runner for linear probing (Chapters 1-2 of ARENA 1.3.1) on PavuLLMo checkpoints.

Supports either a TOML config (--config) or direct CLI flags (CLI flags override TOML).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import csv
import json
from pathlib import Path
import sys
import tomllib
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pydantic import BaseModel, ConfigDict, Field
import torch

# Allow direct script execution (`python src/interpretability/linear_probe.py`) without
# modifying pyproject.toml or requiring an editable reinstall.
_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from interpretability.adapter import ProbingModel
from pavullmo.chat import DEFAULT_SYSTEM_PROMPT
from interpretability.probes import (
    LRProbe,
    LinearProbe,
    MMProbe,
    compute_direction_cosine_matrix,
    compute_generalization_matrix,
    get_pca_components,
    layer_sweep_accuracy,
    split_and_center,
)


class LinearProbeRunConfig(BaseModel):
    """Local configuration schema for one linear probing experiment."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    checkpoint: str | None = None
    tokenizer: str = Field(min_length=1)
    datasets: dict[str, str] = Field(min_length=1)
    statement_col: str = Field(default="statement", min_length=1)
    label_col: str = Field(default="label", min_length=1)
    output_dir: str = Field(default="artifacts/interpretability/linear_probe", min_length=1)
    layers: list[int] | Literal["all"] = "all"
    probe_layer: int | Literal["best"] = "best"
    hook_point: str = "resid_post"
    probes: list[Literal["mm", "lr"]] = Field(default_factory=lambda: ["mm", "lr"], min_length=1)
    batch_size: int = Field(default=32, gt=0)
    train_frac: float = Field(default=0.8, gt=0.0, lt=1.0)
    lr_c: float = Field(default=0.1, gt=0.0)
    center: bool = True
    eval_mm_iid: bool = False
    require_period: bool = False
    add_bos: bool = True
    sft: bool = False
    system_prompt: str | None = None
    seed: int = Field(default=42, ge=0)
    device: Literal["auto", "cpu", "cuda"] = "auto"
    save_activations: bool = False
    save_probes: bool = True
    plots: bool = True


def _select_device(choice: str) -> torch.device:
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _parse_layers(raw: str) -> list[int] | Literal["all"]:
    value = raw.strip().lower()
    if value == "all":
        return "all"
    layers: list[int] = []
    for part in value.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_s, end_s = token.split("-", 1)
            start, end = int(start_s), int(end_s)
            if end < start:
                raise ValueError(f"invalid layer range: {token!r}")
            layers.extend(range(start, end + 1))
        else:
            layers.append(int(token))
    if not layers:
        raise ValueError(f"no layers parsed from {raw!r}")
    return list(dict.fromkeys(layers))


def _parse_probe_layer(raw: str) -> int | Literal["best"]:
    value = raw.strip().lower()
    if value == "best":
        return "best"
    return int(value)


def _parse_dataset_entries(entries: Sequence[str]) -> dict[str, str]:
    datasets: dict[str, str] = {}
    for entry in entries:
        if "=" in entry:
            name, path = entry.split("=", 1)
            name = name.strip()
            path = path.strip()
        else:
            path = entry.strip()
            name = Path(path).stem
        if not name or not path:
            raise ValueError(f"invalid --dataset entry: {entry!r}")
        if name in datasets:
            raise ValueError(f"duplicate dataset name: {name!r}")
        datasets[name] = path
    return datasets


def _load_statement_csv(
    csv_path: Path,
    *,
    statement_col: str,
    label_col: str,
) -> tuple[list[str], torch.Tensor]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"dataset CSV not found: {csv_path}")
    statements: list[str] = []
    labels: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"dataset CSV has no header: {csv_path}")
        missing = [c for c in (statement_col, label_col) if c not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"dataset CSV {csv_path} is missing column(s) {missing}; "
                f"found {reader.fieldnames}"
            )
        for row_idx, row in enumerate(reader, start=2):
            stmt = row[statement_col]
            raw_label = row[label_col]
            if stmt is None or not stmt.strip():
                raise ValueError(f"{csv_path}:{row_idx} has an empty {statement_col!r} value")
            try:
                label_val = float(raw_label)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{csv_path}:{row_idx} has non-numeric {label_col!r}={raw_label!r}"
                ) from exc
            if label_val not in (0.0, 1.0):
                raise ValueError(
                    f"{csv_path}:{row_idx} label must be 0 or 1, got {raw_label!r}"
                )
            statements.append(stmt)
            labels.append(label_val)
    if not statements:
        raise ValueError(f"dataset CSV is empty: {csv_path}")
    return statements, torch.tensor(labels, dtype=torch.float32)


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    a_f = a.detach().float().cpu()
    b_f = b.detach().float().cpu()
    denom = float(a_f.norm().item() * b_f.norm().item())
    if denom <= 0.0:
        return 0.0
    return float((torch.dot(a_f, b_f).item()) / denom)


def _save_layer_sweep_plot(
    sweeps: dict[str, dict[str, list[Any]]],
    probe_layer: int,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 7.5))
    all_layers: list[int] = []
    for name, sweep in sweeps.items():
        (line,) = ax.plot(sweep["layers"], sweep["test_acc"], marker="o", label=f"{name} (test)")
        ax.plot(
            sweep["layers"],
            sweep["train_acc"],
            linestyle="--",
            alpha=0.45,
            color=line.get_color(),
            label=f"{name} (train)",
        )
        all_layers.extend(sweep["layers"])
    unique_layers = sorted(set(all_layers))
    if 0 < len(unique_layers) <= 32:
        ax.set_xticks(unique_layers)
    ax.axvline(probe_layer, color="black", linestyle=":", linewidth=1.2, label=f"probe_layer={probe_layer}")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Linear Probe Layer Sweep (MMProbe)")
    ax.grid(True, alpha=0.3)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=8,
        frameon=True,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_pca_plot(
    pca_data: dict[str, tuple[torch.Tensor, list[float], torch.Tensor]],
    probe_layer: int,
    out_path: Path,
) -> None:
    n_datasets = len(pca_data)
    fig, axes = plt.subplots(1, n_datasets, figsize=(4.5 * n_datasets, 4.0), squeeze=False)
    for idx, (name, (projected, pct_var, labels)) in enumerate(pca_data.items()):
        ax = axes[0, idx]
        proj_np = projected.numpy()
        labels_np = labels.numpy()
        true_mask = labels_np == 1.0
        false_mask = ~true_mask
        ax.scatter(proj_np[false_mask, 0], proj_np[false_mask, 1], s=14, alpha=0.65, c="#c0392b", label="False (0)")
        ax.scatter(proj_np[true_mask, 0], proj_np[true_mask, 1], s=14, alpha=0.65, c="#2980b9", label="True (1)")
        ax.set_xlabel(f"PC1 ({pct_var[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({pct_var[1]:.1f}%)")
        ax.set_title(name)
        ax.grid(True, alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)
    fig.suptitle(f"PCA of Activations (Layer {probe_layer})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_generalization_plot(
    matrices: dict[str, torch.Tensor],
    dataset_names: list[str],
    probe_layer: int,
    out_path: Path,
) -> None:
    n_probes = len(matrices)
    fig, axes = plt.subplots(1, n_probes, figsize=(4.2 * n_probes + 0.8, 3.8), squeeze=False)
    for idx, (probe_kind, matrix) in enumerate(matrices.items()):
        ax = axes[0, idx]
        arr = matrix.numpy()
        im = ax.imshow(arr, vmin=0.5, vmax=1.0, cmap="RdYlGn")
        ax.set_xticks(range(len(dataset_names)))
        ax.set_yticks(range(len(dataset_names)))
        ax.set_xticklabels(dataset_names, rotation=25, ha="right")
        ax.set_yticklabels(dataset_names)
        ax.set_xlabel("Test dataset")
        if idx == 0:
            ax.set_ylabel("Train dataset")
        ax.set_title(f"{probe_kind.upper()}Probe")
        for r in range(arr.shape[0]):
            for c in range(arr.shape[1]):
                ax.text(c, r, f"{arr[r, c]:.3f}", ha="center", va="center", color="black", fontsize=9)
        if idx == n_probes - 1:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(f"Cross-dataset Generalization (Layer {probe_layer}, Test Accuracy)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_linear_probing(cfg: LinearProbeRunConfig) -> dict[str, Any]:
    """Execute activation extraction, PCA, layer sweep, and MM/LR probe training."""
    device = _select_device(cfg.device)
    out_dir = Path(cfg.output_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    prober = ProbingModel.from_paths(
        cfg.model,
        cfg.tokenizer,
        checkpoint=cfg.checkpoint,
        device=device,
    )
    layers = list(range(prober.num_layers)) if cfg.layers == "all" else list(dict.fromkeys(cfg.layers))
    for layer in layers:
        if not (0 <= layer < prober.num_layers):
            raise ValueError(
                f"layer {layer} out of range for model with {prober.num_layers} layers"
            )
    if isinstance(cfg.probe_layer, int) and cfg.probe_layer not in layers:
        raise ValueError(
            f"probe_layer={cfg.probe_layer} must be included in layers={layers}"
        )

    resolved_system_prompt = (
        cfg.system_prompt if cfg.system_prompt is not None else DEFAULT_SYSTEM_PROMPT
    )
    dataset_names = list(cfg.datasets.keys())
    raw_datasets: dict[str, tuple[list[str], torch.Tensor]] = {}
    acts_by_dataset: dict[str, dict[int, torch.Tensor]] = {}
    for name in dataset_names:
        stmts, labels = _load_statement_csv(
            Path(cfg.datasets[name]).expanduser(),
            statement_col=cfg.statement_col,
            label_col=cfg.label_col,
        )
        raw_datasets[name] = (stmts, labels)
        acts_by_dataset[name] = prober.extract_activations(
            stmts,
            layers,
            batch_size=cfg.batch_size,
            hook_point=cfg.hook_point,
            add_bos=cfg.add_bos,
            require_period=cfg.require_period,
            sft=cfg.sft,
            system_prompt=resolved_system_prompt,
        )

    if cfg.save_activations:
        acts_dir = out_dir / "activations"
        acts_dir.mkdir(parents=True, exist_ok=True)
        for name in dataset_names:
            torch.save(
                {
                    "layers": acts_by_dataset[name],
                    "labels": raw_datasets[name][1],
                    "hook_point": cfg.hook_point,
                },
                acts_dir / f"{name}.pt",
            )

    sweeps: dict[str, dict[str, list[Any]]] = {}
    for name in dataset_names:
        _, labels = raw_datasets[name]
        sweeps[name] = layer_sweep_accuracy(
            acts_by_dataset[name],
            labels,
            layers=layers,
            train_frac=cfg.train_frac,
            seed=cfg.seed,
            probe_kind="mm",
            center=cfg.center,
        )

    sweep_csv_path = out_dir / "layer_sweep.csv"
    with sweep_csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "layer", "train_acc", "test_acc"])
        for name in dataset_names:
            sw = sweeps[name]
            for layer, tr_acc, te_acc in zip(sw["layers"], sw["train_acc"], sw["test_acc"]):
                writer.writerow([name, layer, f"{tr_acc:.6f}", f"{te_acc:.6f}"])

    if cfg.probe_layer == "best":
        first_sweep = sweeps[dataset_names[0]]
        best_idx = max(range(len(first_sweep["layers"])), key=lambda i: first_sweep["test_acc"][i])
        probe_layer = int(first_sweep["layers"][best_idx])
    else:
        probe_layer = int(cfg.probe_layer)

    train_acts: dict[str, torch.Tensor] = {}
    test_acts: dict[str, torch.Tensor] = {}
    train_labels: dict[str, torch.Tensor] = {}
    test_labels: dict[str, torch.Tensor] = {}
    pca_plot_data: dict[str, tuple[torch.Tensor, list[float], torch.Tensor]] = {}
    pca_summary: dict[str, dict[str, Any]] = {}

    for name in dataset_names:
        layer_acts = acts_by_dataset[name][probe_layer]
        _, labels = raw_datasets[name]
        tr_a, te_a, tr_l, te_l = split_and_center(
            layer_acts,
            labels,
            train_frac=cfg.train_frac,
            seed=cfg.seed,
            center=cfg.center,
        )
        train_acts[name] = tr_a
        test_acts[name] = te_a
        train_labels[name] = tr_l
        test_labels[name] = te_l

        k = min(2, layer_acts.size(1))
        pcs, pct_var = get_pca_components(layer_acts, k=k)
        centered_all = layer_acts - layer_acts.mean(dim=0, keepdim=True)
        projected = centered_all @ pcs
        pca_plot_data[name] = (projected.cpu(), pct_var, labels.cpu())
        pca_summary[name] = {
            "pct_variance_explained": pct_var,
            "mean_norm": float(layer_acts.norm(dim=-1).mean().item()),
            "n_samples": int(layer_acts.size(0)),
            "n_train": int(tr_a.size(0)),
            "n_test": int(te_a.size(0)),
            "n_true": int((labels == 1).sum().item()),
            "n_false": int((labels == 0).sum().item()),
        }

    probe_kinds = list(dict.fromkeys(cfg.probes))
    trained_probes: dict[str, dict[str, LinearProbe]] = {}
    gen_matrices: dict[str, torch.Tensor] = {}
    cos_matrices: dict[str, torch.Tensor] = {}
    in_dist_metrics: dict[str, dict[str, float]] = {name: {} for name in dataset_names}

    for kind in probe_kinds:
        if kind == "mm":
            factory = lambda a, y: MMProbe.from_data(a, y)  # noqa: E731
        else:
            factory = lambda a, y: LRProbe.from_data(a, y, C=cfg.lr_c, seed=cfg.seed)  # noqa: E731

        mat, probes_map = compute_generalization_matrix(
            train_acts,
            train_labels,
            test_acts,
            test_labels,
            dataset_names,
            factory,
        )
        gen_matrices[kind] = mat
        trained_probes[kind] = probes_map
        cos_matrices[kind] = compute_direction_cosine_matrix(probes_map, dataset_names)

        for idx, name in enumerate(dataset_names):
            probe = probes_map[name]
            tr_acc = float((probe.pred(train_acts[name]) == train_labels[name]).float().mean().item())
            te_acc = float(mat[idx, idx].item())
            in_dist_metrics[name][f"{kind}_train_acc"] = tr_acc
            in_dist_metrics[name][f"{kind}_test_acc"] = te_acc
            in_dist_metrics[name][f"{kind}_direction_norm"] = float(probe.direction.norm().item())
            if kind == "mm" and cfg.eval_mm_iid and isinstance(probe, MMProbe):
                iid_acc = float(
                    (probe.pred(test_acts[name], iid=True) == test_labels[name]).float().mean().item()
                )
                in_dist_metrics[name]["mm_iid_test_acc"] = iid_acc

    mm_vs_lr_cos: dict[str, float] = {}
    if "mm" in trained_probes and "lr" in trained_probes:
        for name in dataset_names:
            mm_vs_lr_cos[name] = _cosine_sim(
                trained_probes["mm"][name].direction,
                trained_probes["lr"][name].direction,
            )

    if cfg.save_probes:
        probes_dir = out_dir / "probe_models"
        probes_dir.mkdir(parents=True, exist_ok=True)
        for kind, probes_map in trained_probes.items():
            for name, probe in probes_map.items():
                torch.save(
                    {
                        "probe_kind": kind,
                        "dataset": name,
                        "layer": probe_layer,
                        "hook_point": cfg.hook_point,
                        "d_model": prober.d_model,
                        "state_dict": probe.state_dict(),
                        "lr_c": cfg.lr_c if kind == "lr" else None,
                    },
                    probes_dir / f"{name}_{kind}.pt",
                )

    if cfg.plots:
        plots_dir = out_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        _save_layer_sweep_plot(sweeps, probe_layer, plots_dir / "layer_sweep.png")
        if all(p[0].size(1) >= 2 for p in pca_plot_data.values()):
            _save_pca_plot(pca_plot_data, probe_layer, plots_dir / f"pca_layer_{probe_layer}.png")
        _save_generalization_plot(gen_matrices, dataset_names, probe_layer, plots_dir / "generalization_matrix.png")

    summary: dict[str, Any] = {
        "config": cfg.model_dump(mode="json"),
        "model": {
            "path": cfg.model,
            "checkpoint": cfg.checkpoint,
            "tokenizer": cfg.tokenizer,
            "num_layers": prober.num_layers,
            "d_model": prober.d_model,
            "seq_len": prober.seq_len,
            "device": str(device),
        },
        "datasets": dataset_names,
        "layers_swept": layers,
        "probe_layer": probe_layer,
        "layer_sweeps": sweeps,
        "pca": pca_summary,
        "in_distribution": in_dist_metrics,
        "generalization_matrices": {k: v.tolist() for k, v in gen_matrices.items()},
        "direction_cosine_matrices": {k: v.tolist() for k, v in cos_matrices.items()},
        "mm_vs_lr_cosine": mm_vs_lr_cos,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== LINEAR PROBING REPORT (layer={probe_layer}/{prober.num_layers - 1}, "
        f"hook={cfg.hook_point}, sft={cfg.sft}) ==="
    )
    for name in dataset_names:
        parts = [f"{k}={v:.3f}" for k, v in in_dist_metrics[name].items()]
        if name in mm_vs_lr_cos:
            parts.append(f"cos(mm,lr)={mm_vs_lr_cos[name]:.3f}")
        print(f"  {name}: " + " | ".join(parts))
    print(f"Saved results to {out_dir}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run linear probing (PCA, layer sweep, MMProbe, LRProbe) on a PavuLLMo checkpoint."
    )
    parser.add_argument("--config", type=Path, help="Optional TOML config file.")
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
    parser.add_argument("--output-dir", type=str, help="Directory to write metrics, probes, and plots.")
    parser.add_argument("--layers", type=str, help="Layers to sweep: 'all', '0,4,8', or '0-17'.")
    parser.add_argument(
        "--probe-layer",
        "--layer",
        dest="probe_layer",
        type=str,
        help="Layer for probes, PCA, and generalization matrix: 'best' or int (e.g. 15).",
    )
    parser.add_argument("--hook-point", type=str, help="Hook point (default: resid_post).")
    parser.add_argument("--probes", type=str, help="Comma-separated probe types: mm, lr, or mm,lr.")
    parser.add_argument("--batch-size", type=int, help="Batch size for activation extraction.")
    parser.add_argument("--train-frac", type=float, help="Train split fraction (default: 0.8).")
    parser.add_argument("--lr-c", type=float, help="Inverse L2 regularization C for LRProbe.")
    parser.add_argument("--center", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--eval-mm-iid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--require-period", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--sft",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Format statements with the PavuLLMo SFT chat template (<system>/<user>/<assistant>).",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        help="Optional custom system prompt used when --sft is enabled.",
    )
    parser.add_argument("--seed", type=int, help="Random seed for deterministic splits.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Execution device.")
    parser.add_argument("--save-activations", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--save-probes", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=None)
    return parser


def resolve_config(args: argparse.Namespace) -> LinearProbeRunConfig:
    data: dict[str, Any] = {}
    if args.config is not None:
        config_path = args.config.expanduser()
        if not config_path.is_file():
            raise FileNotFoundError(f"config file not found: {config_path}")
        with config_path.open("rb") as handle:
            loaded = tomllib.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError(f"config file must be a TOML table: {config_path}")
        data.update(loaded)
        if "layer" in data:
            alias_val = data.pop("layer")
            if "probe_layer" in data and data["probe_layer"] != alias_val:
                raise ValueError(
                    f"conflicting config values: layer={alias_val!r} vs probe_layer={data['probe_layer']!r}"
                )
            data.setdefault("probe_layer", alias_val)

    scalar_overrides = (
        "model",
        "checkpoint",
        "tokenizer",
        "statement_col",
        "label_col",
        "output_dir",
        "hook_point",
        "batch_size",
        "train_frac",
        "lr_c",
        "center",
        "eval_mm_iid",
        "require_period",
        "add_bos",
        "sft",
        "system_prompt",
        "seed",
        "device",
        "save_activations",
        "save_probes",
        "plots",
    )
    for field in scalar_overrides:
        val = getattr(args, field)
        if val is not None:
            data[field] = val

    if args.datasets:
        data["datasets"] = _parse_dataset_entries(args.datasets)
    if args.layers is not None:
        data["layers"] = _parse_layers(args.layers)
    if args.probe_layer is not None:
        data["probe_layer"] = _parse_probe_layer(args.probe_layer)
    if args.probes is not None:
        data["probes"] = [p.strip().lower() for p in args.probes.split(",") if p.strip()]

    return LinearProbeRunConfig.model_validate(data)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = resolve_config(args)
    run_linear_probing(cfg)


if __name__ == "__main__":
    main()
