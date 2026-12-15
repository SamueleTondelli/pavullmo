"""Plan step/midpoint-checkpoint horizons and summarize Curiosity SFT sweep runs."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence

from config import ConfigSFT


@dataclass(frozen=True)
class SweepPlan:
    """Computed optimizer-step horizon, warmup, eval cadence, and midpoint checkpoint."""

    dataset_dir: str
    train_examples: int
    train_tokens: int
    train_assistant_tokens: int
    context_length: int
    world_size: int
    batch_size: int
    grad_accum: int
    global_batch: int
    epochs: int
    steps_per_epoch: int
    total_steps: int
    midpoint_step: int
    warmup_steps: int
    eval_interval: int
    run_total_tokens: int
    midpoint_est_tokens: int
    run_padded_tokens: int


def compute_sweep_plan(
    dataset_dir: Path,
    *,
    world_size: int = 4,
    batch_size: int = 8,
    grad_accum: int = 2,
    epochs: int = 1,
    max_steps: int = 0,
    checkpoint_target_tokens: int = 0,
    warmup_fraction: float = 0.03,
    eval_count: int = 10,
) -> SweepPlan:
    """Compute SFT step horizon and midpoint checkpoint step from train/metadata.json."""
    if world_size < 1:
        raise ValueError(f"--world-size must be >= 1, got {world_size}")
    if batch_size < 1:
        raise ValueError(f"--batch-size must be >= 1, got {batch_size}")
    if grad_accum < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {grad_accum}")
    if epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {epochs}")
    if max_steps < 0:
        raise ValueError(f"--max-steps must be >= 0, got {max_steps}")
    if checkpoint_target_tokens < 0:
        raise ValueError(
            f"--checkpoint-target-tokens must be >= 0, got {checkpoint_target_tokens}"
        )
    if not 0.0 <= warmup_fraction < 1.0:
        raise ValueError(f"--warmup-fraction must be in [0, 1), got {warmup_fraction}")
    if eval_count < 1:
        raise ValueError(f"--eval-count must be >= 1, got {eval_count}")

    resolved = dataset_dir.expanduser().resolve()
    meta_path = resolved / "train" / "metadata.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"SFT train metadata not found: {meta_path}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train_examples = int(meta["example_count"])
    train_tokens = int(meta["token_count"])
    train_assistant_tokens = int(meta.get("assistant_target_count") or 0)
    context_length = int(meta.get("context_length") or 4096)

    global_batch = batch_size * world_size * grad_accum
    steps_per_epoch = train_examples // global_batch
    if steps_per_epoch < 1:
        raise ValueError(
            f"Train dataset ({train_examples} examples) is smaller than one global optimizer step "
            f"({global_batch} = bs {batch_size} * world {world_size} * ga {grad_accum})"
        )

    available_steps = steps_per_epoch * epochs
    total_steps = min(available_steps, max_steps) if max_steps > 0 else available_steps

    tokens_per_step = train_tokens / float(steps_per_epoch)
    run_total_tokens = round(tokens_per_step * total_steps)
    run_padded_tokens = total_steps * global_batch * context_length

    if total_steps <= 1:
        midpoint_step = 0
        warmup_steps = 0
    else:
        default_midpoint = (total_steps + 1) // 2
        if checkpoint_target_tokens <= 0 or checkpoint_target_tokens >= run_total_tokens:
            midpoint_step = default_midpoint
        else:
            raw_step = round(checkpoint_target_tokens / tokens_per_step)
            midpoint_step = max(1, min(total_steps - 1, raw_step))

        if warmup_fraction == 0.0:
            warmup_steps = 0
        else:
            warmup_steps = min(max(1, round(total_steps * warmup_fraction)), total_steps - 1)

    midpoint_est_tokens = round(tokens_per_step * midpoint_step) if midpoint_step > 0 else 0
    eval_interval = max(1, min(total_steps, max(25, total_steps // eval_count)))

    return SweepPlan(
        dataset_dir=str(resolved),
        train_examples=train_examples,
        train_tokens=train_tokens,
        train_assistant_tokens=train_assistant_tokens,
        context_length=context_length,
        world_size=world_size,
        batch_size=batch_size,
        grad_accum=grad_accum,
        global_batch=global_batch,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
        midpoint_step=midpoint_step,
        warmup_steps=warmup_steps,
        eval_interval=eval_interval,
        run_total_tokens=run_total_tokens,
        midpoint_est_tokens=midpoint_est_tokens,
        run_padded_tokens=run_padded_tokens,
    )


def _format_shell(plan: SweepPlan) -> str:
    pairs = {
        "TRAIN_EXAMPLES": plan.train_examples,
        "TRAIN_TOKENS": plan.train_tokens,
        "TRAIN_ASSISTANT_TOKENS": plan.train_assistant_tokens,
        "CONTEXT_LENGTH": plan.context_length,
        "GLOBAL_BATCH": plan.global_batch,
        "STEPS_PER_EPOCH": plan.steps_per_epoch,
        "TOTAL_STEPS": plan.total_steps,
        "MIDPOINT_STEP": plan.midpoint_step,
        "WARMUP_STEPS": plan.warmup_steps,
        "EVAL_INTERVAL": plan.eval_interval,
        "RUN_TOTAL_TOKENS": plan.run_total_tokens,
        "MIDPOINT_EST_TOKENS": plan.midpoint_est_tokens,
        "RUN_PADDED_TOKENS": plan.run_padded_tokens,
    }
    return "\n".join(f"{key}={value}" for key, value in pairs.items())


def _safe_float(raw: str | None) -> float | None:
    if raw is None or not str(raw).strip():
        return None
    try:
        value = float(raw)
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def _extract_hyperparams(raw_config: str) -> dict[str, Any]:
    if not raw_config.strip():
        return {}
    try:
        cfg = ConfigSFT.from_string(raw_config)
        wd = (
            cfg.optimizer.muon.weight_decay
            if cfg.optimizer.kind == "muon_adamw"
            else cfg.optimizer.adamw.weight_decay
        )
        return {
            "optimizer": cfg.optimizer.kind,
            "lr": cfg.optimizer.lr,
            "muon_lr_mult": cfg.optimizer.muon.lr_multiplier,
            "min_lr": cfg.optimizer.schedule.min_lr,
            "schedule": cfg.optimizer.schedule.kind,
            "decay_fraction": cfg.optimizer.schedule.decay_fraction,
            "batch_size": cfg.training.batch_size,
            "grad_accum": cfg.training.grad_accum_steps,
            "epochs": cfg.training.epochs,
            "weight_decay": wd,
            "dropout": cfg.model.dropout,
            "z_loss": cfg.training.z_loss_coefficient,
            "seq_len": cfg.model.seq_len,
        }
    except Exception:
        pass

    out: dict[str, Any] = {}
    for key, pat in (
        ("optimizer", r'kind\s*=\s*"(adamw|muon_adamw)"'),
        ("lr", r'\blr\s*=\s*([0-9eE.+_-]+)'),
        ("batch_size", r'\bbatch_size\s*=\s*(\d+)'),
        ("grad_accum", r'\bgrad_accum_steps\s*=\s*(\d+)'),
        ("dropout", r'\bdropout\s*=\s*([0-9eE.+_-]+)'),
    ):
        if m := re.search(pat, raw_config):
            out[key] = m.group(1)
    return out


def _find_saved_checkpoints(model_path_str: str) -> list[str]:
    if not model_path_str.strip():
        return []
    model_path = Path(model_path_str)
    ckpt_dir = model_path.parent
    if ckpt_dir.is_dir():
        found = sorted(p.name for p in ckpt_dir.glob("step_*.pt"))
        if found:
            return found
    return [model_path.name] if model_path.name else []


def summarize_runs_csv(csv_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Load, merge, and rank SFT sweep runs by validation loss ascending."""
    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for path in csv_paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SFT runs CSV not found: {resolved}")
        with resolved.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                name = (row.get("experiment_name") or "").strip()
                model_path = (row.get("model_path") or "").strip()
                dedup_key = (name, model_path)
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)

                val_loss = _safe_float(row.get("validation_loss"))
                test_loss = _safe_float(row.get("test_loss"))
                train_loss = _safe_float(row.get("train_loss"))
                hp = _extract_hyperparams(row.get("config") or "")
                checkpoints = _find_saved_checkpoints(model_path)

                records.append(
                    {
                        "experiment_name": name,
                        "dataset_variant": (row.get("dataset_variant") or "").strip(),
                        "validation_loss": val_loss,
                        "test_loss": test_loss,
                        "train_loss": train_loss,
                        "model_path": model_path,
                        "checkpoints": checkpoints,
                        "hyperparameters": hp,
                        "source_csv": str(resolved),
                    }
                )

    records.sort(
        key=lambda item: (
            item["validation_loss"] if item["validation_loss"] is not None else float("inf"),
            item["test_loss"] if item["test_loss"] is not None else float("inf"),
            item["experiment_name"],
        )
    )
    return records


def format_leaderboard(records: Sequence[dict[str, Any]]) -> str:
    """Format ranked SFT sweep runs into an ASCII/Markdown table."""
    if not records:
        return "No completed SFT sweep runs found."

    lines = [
        "| Rank | Experiment | Val Loss | Test Loss | Train Loss | Optimizer | LR | MLR | Sched | BS x GA | WD | Dropout | Ep | Checkpoints |",
        "|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for rank, rec in enumerate(records, start=1):
        hp = rec["hyperparameters"]
        val_s = f"{rec['validation_loss']:.4f}" if rec["validation_loss"] is not None else "-"
        test_s = f"{rec['test_loss']:.4f}" if rec["test_loss"] is not None else "-"
        train_s = f"{rec['train_loss']:.4f}" if rec["train_loss"] is not None else "-"
        opt = str(hp.get("optimizer", "-"))
        lr_val = hp.get("lr")
        lr_s = f"{float(lr_val):.2e}" if lr_val is not None else "-"
        mlr_val = hp.get("muon_lr_mult")
        mlr_s = f"{float(mlr_val):g}" if (mlr_val is not None and opt == "muon_adamw") else "-"
        sched_val = hp.get("schedule")
        sched_s = str(sched_val) if sched_val is not None else "-"
        bs = hp.get("batch_size", "-")
        ga = hp.get("grad_accum", "-")
        wd = hp.get("weight_decay", "-")
        do = hp.get("dropout", "-")
        ep = hp.get("epochs", "-")
        ckpts = ", ".join(rec["checkpoints"]) if rec["checkpoints"] else "-"
        lines.append(
            f"| {rank} | {rec['experiment_name']} | {val_s} | {test_s} | {train_s} | "
            f"{opt} | {lr_s} | {mlr_s} | {sched_s} | {bs}x{ga} | {wd} | {do} | {ep} | {ckpts} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    plan_p = subparsers.add_parser(
        "plan",
        help="Compute step horizon, warmup, eval cadence, and midpoint checkpoint from train/metadata.json",
    )
    plan_p.add_argument("--dataset-dir", type=Path, required=True)
    plan_p.add_argument("--world-size", type=int, default=4)
    plan_p.add_argument("--batch-size", type=int, default=8)
    plan_p.add_argument("--grad-accum", type=int, default=2)
    plan_p.add_argument("--epochs", type=int, default=1)
    plan_p.add_argument("--max-steps", type=int, default=0)
    plan_p.add_argument("--checkpoint-target-tokens", type=int, default=0)
    plan_p.add_argument("--warmup-fraction", type=float, default=0.03)
    plan_p.add_argument("--eval-count", type=int, default=10)
    plan_p.add_argument("--format", choices=("json", "shell"), default="json")

    sum_p = subparsers.add_parser(
        "summarize",
        help="Merge and rank one or more SFT sweep CSV files by validation loss",
    )
    sum_p.add_argument("--csv", type=Path, nargs="+", required=True)
    sum_p.add_argument("--output-json", type=Path, default=None)
    sum_p.add_argument("--output-csv", type=Path, default=None)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "plan":
        plan = compute_sweep_plan(
            args.dataset_dir,
            world_size=args.world_size,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            epochs=args.epochs,
            max_steps=args.max_steps,
            checkpoint_target_tokens=args.checkpoint_target_tokens,
            warmup_fraction=args.warmup_fraction,
            eval_count=args.eval_count,
        )
        if args.format == "shell":
            print(_format_shell(plan))
        else:
            print(json.dumps(asdict(plan), indent=2))
        return 0

    records = summarize_runs_csv(args.csv)
    print(format_leaderboard(records))
    if args.output_json is not None:
        out_json = args.output_json.expanduser().resolve()
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(records, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.output_csv is not None:
        out_csv = args.output_csv.expanduser().resolve()
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "rank",
            "experiment_name",
            "validation_loss",
            "test_loss",
            "train_loss",
            "optimizer",
            "lr",
            "batch_size",
            "grad_accum",
            "weight_decay",
            "dropout",
            "checkpoints",
            "model_path",
        ]
        with out_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rank, rec in enumerate(records, start=1):
                hp = rec["hyperparameters"]
                writer.writerow(
                    {
                        "rank": rank,
                        "experiment_name": rec["experiment_name"],
                        "validation_loss": rec["validation_loss"],
                        "test_loss": rec["test_loss"],
                        "train_loss": rec["train_loss"],
                        "optimizer": hp.get("optimizer"),
                        "lr": hp.get("lr"),
                        "batch_size": hp.get("batch_size"),
                        "grad_accum": hp.get("grad_accum"),
                        "weight_decay": hp.get("weight_decay"),
                        "dropout": hp.get("dropout"),
                        "checkpoints": ";".join(rec["checkpoints"]),
                        "model_path": rec["model_path"],
                    }
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
