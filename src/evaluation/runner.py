"""Orchestrate multi-model, multi-suite, and checkpoint-trajectory evaluations."""

from __future__ import annotations

import csv
import gc
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any

from loguru import logger
import torch

from config import EvalConfig, EvalModelConfig, configure_logging
from evaluation.models.checkpoints import CheckpointInfo, discover_checkpoints
from evaluation.models.metadata import ModelBudget, resolve_model_budget
from evaluation.report import generate_eval_report
from evaluation.suites.base import SuiteResult, get_suite

_RESULTS_CSV_COLUMNS = [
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
    "macro_average",
    "tasks_json",
    "duration_seconds",
    "config",
]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o664)
        tmp_path.replace(path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _record_csv_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("eval_name", "")),
        str(row.get("model_id", "")),
        str(row.get("checkpoint_label", "")),
        str(row.get("suite_name", "")),
    )


def _sync_results_csv(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    existing_rows: list[dict[str, str]] = []
    if csv_path.is_file() and csv_path.stat().st_size > 0:
        with csv_path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if list(reader.fieldnames or []) != _RESULTS_CSV_COLUMNS:
                raise ValueError(
                    f"unexpected evaluation CSV columns in {csv_path}: {reader.fieldnames}"
                )
            existing_rows = list(reader)

    seen = {_record_csv_key(row) for row in existing_rows}
    new_rows: list[dict[str, Any]] = []
    for row in rows:
        key = _record_csv_key(row)
        if key in seen:
            continue
        seen.add(key)
        new_rows.append(row)

    if not new_rows and csv_path.is_file() and csv_path.stat().st_size > 0:
        return

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            newline="",
            encoding="utf-8",
            dir=csv_path.parent,
            prefix=f".{csv_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=_RESULTS_CSV_COLUMNS)
            writer.writeheader()
            for existing in existing_rows:
                writer.writerow(existing)
            for new_row in new_rows:
                writer.writerow({k: new_row.get(k, "") for k in _RESULTS_CSV_COLUMNS})
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o664)
        tmp_path.replace(csv_path)
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def _append_results_csv(csv_path: Path, row: dict[str, Any]) -> None:
    _sync_results_csv(csv_path, [row])


def _checkpoint_summary(info: CheckpointInfo | None) -> dict[str, Any]:
    if info is None:
        return {
            "label": "pretrained",
            "path": "",
            "step": 0,
            "tokens_seen": 0,
            "tokens_seen_exact": False,
            "total_steps": 0,
            "train_loss": None,
            "validation_loss": None,
            "train_dataset_path": "",
        }
    return {
        "label": info.label,
        "path": str(info.path),
        "step": info.step,
        "tokens_seen": info.tokens_seen,
        "tokens_seen_exact": info.tokens_seen_exact,
        "total_steps": info.total_steps,
        "train_loss": info.train_loss,
        "validation_loss": info.validation_loss,
        "train_dataset_path": info.train_dataset_path,
    }


def _build_record(
    *,
    config: EvalConfig,
    model_cfg: EvalModelConfig,
    ckpt_info: CheckpointInfo | None,
    budget: ModelBudget,
    suite_result: SuiteResult,
) -> dict[str, Any]:
    ckpt_dict = _checkpoint_summary(ckpt_info)
    return {
        "eval_name": config.name,
        "model_id": model_cfg.id,
        "role": model_cfg.role,
        "backend": model_cfg.backend,
        "model_path": model_cfg.path,
        "checkpoint_label": ckpt_dict["label"],
        "checkpoint": ckpt_dict,
        "budget": budget.to_dict(),
        "suite": suite_result.to_dict(),
    }


def _record_to_csv_row(
    *,
    config: EvalConfig,
    compact_config: str,
    record: dict[str, Any],
) -> dict[str, Any]:
    ckpt = record.get("checkpoint", {})
    budget = record.get("budget", {})
    suite = record.get("suite", {})
    task_summary = {
        task["task"]: {
            "metric": task["metric_name"],
            "score": task["score"],
            "stderr": task.get("stderr"),
        }
        for task in suite.get("tasks", [])
    }
    macro_avg = suite.get("macro_average")
    return {
        "eval_name": config.name,
        "model_id": record["model_id"],
        "role": record["role"],
        "backend": record["backend"],
        "checkpoint_label": record["checkpoint_label"],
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
        "macro_average": "" if macro_avg is None else macro_avg,
        "tasks_json": json.dumps(task_summary, sort_keys=True),
        "duration_seconds": round(float(suite.get("duration_seconds", 0.0)), 3),
        "config": compact_config,
    }


def run_evaluation(
    config: EvalConfig,
    *,
    only_models: set[str] | None = None,
    only_suites: set[str] | None = None,
    write_report: bool = True,
    write_csv: bool = True,
    save_config: bool = True,
    report_only: bool = False,
) -> dict[str, Any]:
    """Execute every configured (model, checkpoint, suite) evaluation and write reports."""
    if not config.models:
        raise ValueError("EvalConfig.models must contain at least one model")
    if not config.suites:
        raise ValueError("EvalConfig.suites must contain at least one suite")

    if only_models is not None:
        known_models = {m.id for m in config.models}
        unknown_models = sorted(only_models - known_models)
        if unknown_models:
            raise ValueError(
                f"unknown model filter id(s) {unknown_models!r}; known: {sorted(known_models)!r}"
            )
    if only_suites is not None:
        known_suites = {s.name for s in config.suites}
        unknown_suites = sorted(only_suites - known_suites)
        if unknown_suites:
            raise ValueError(
                f"unknown suite filter name(s) {unknown_suites!r}; known: {sorted(known_suites)!r}"
            )

    selected_models = [
        m for m in config.models if only_models is None or m.id in only_models
    ]
    selected_suites = [
        s for s in config.suites if only_suites is None or s.name in only_suites
    ]
    if not selected_models:
        raise ValueError("No models matched --only-model filter")
    if not selected_suites:
        raise ValueError("No suites matched --only-suite filter")

    configure_logging(config.logging)
    run_dir = (Path(config.runtime.output_dir).expanduser().resolve() / config.name)
    run_dir.mkdir(parents=True, exist_ok=True)
    if save_config:
        config.save(run_dir / "config.toml")
    compact_config = config.to_string()
    results_csv_path = Path(config.runtime.results_csv).expanduser().resolve()

    all_records: list[dict[str, Any]] = []

    if report_only:
        missing_paths: list[Path] = []
        for model_cfg in selected_models:
            if model_cfg.backend == "pavullmo":
                checkpoints: list[CheckpointInfo | None] = list(
                    discover_checkpoints(model_cfg)
                )
            else:
                checkpoints = [None]
            for ckpt_info in checkpoints:
                ckpt_label = ckpt_info.label if ckpt_info is not None else "pretrained"
                for suite_cfg in selected_suites:
                    result_path = (
                        run_dir
                        / "results"
                        / model_cfg.id
                        / ckpt_label
                        / f"{suite_cfg.name}.json"
                    )
                    if not result_path.is_file():
                        missing_paths.append(result_path)
                        continue
                    cached = json.loads(result_path.read_text(encoding="utf-8"))
                    if not isinstance(cached, dict) or "suite" not in cached:
                        raise ValueError(f"Invalid cached evaluation shard: {result_path}")
                    all_records.append(cached)
        if missing_paths:
            raise FileNotFoundError(
                "Missing evaluation shard result(s): "
                + ", ".join(str(p) for p in missing_paths)
            )
        if write_csv:
            _sync_results_csv(
                results_csv_path,
                [
                    _record_to_csv_row(
                        config=config,
                        compact_config=compact_config,
                        record=rec,
                    )
                    for rec in all_records
                ],
            )
    else:
        _seed_everything(config.runtime.seed)
        device = _resolve_device(config.runtime.device)

        for model_cfg in selected_models:
            if model_cfg.backend == "pavullmo":
                checkpoints = list(discover_checkpoints(model_cfg))
            else:
                checkpoints = [None]

            for ckpt_info in checkpoints:
                ckpt_label = ckpt_info.label if ckpt_info is not None else "pretrained"
                budget = resolve_model_budget(model_cfg, ckpt_info)

                for suite_cfg in selected_suites:
                    result_path = (
                        run_dir
                        / "results"
                        / model_cfg.id
                        / ckpt_label
                        / f"{suite_cfg.name}.json"
                    )
                    if config.runtime.skip_existing and result_path.is_file():
                        try:
                            cached = json.loads(result_path.read_text(encoding="utf-8"))
                            if isinstance(cached, dict) and "suite" in cached:
                                logger.info(
                                    "Skipping existing result {}/{}/{}",
                                    model_cfg.id,
                                    ckpt_label,
                                    suite_cfg.name,
                                )
                                all_records.append(cached)
                                continue
                        except (OSError, json.JSONDecodeError):
                            logger.warning(
                                "Corrupt cached result at {}; re-running", result_path
                            )

                    suite = get_suite(suite_cfg.kind)
                    samples_path = (
                        run_dir
                        / "samples"
                        / model_cfg.id
                        / ckpt_label
                        / f"{suite_cfg.name}.json"
                    )
                    suite_result = suite.run(
                        suite_cfg=suite_cfg,
                        model_cfg=model_cfg,
                        runtime_cfg=config.runtime,
                        device=device,
                        checkpoint_info=ckpt_info,
                        samples_output_path=samples_path,
                    )

                    record = _build_record(
                        config=config,
                        model_cfg=model_cfg,
                        ckpt_info=ckpt_info,
                        budget=budget,
                        suite_result=suite_result,
                    )
                    _atomic_write_json(result_path, record)

                    if write_csv:
                        _append_results_csv(
                            results_csv_path,
                            _record_to_csv_row(
                                config=config,
                                compact_config=compact_config,
                                record=record,
                            ),
                        )
                    all_records.append(record)

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

    if write_report:
        artifacts = generate_eval_report(
            run_dir,
            all_records,
            generate_plots=config.runtime.generate_plots,
        )
        logger.success(
            "Evaluation '{}' finished ({} suite runs); report at {}",
            config.name,
            len(all_records),
            artifacts["markdown"],
        )
    else:
        artifacts = {"markdown": "", "csv": ""}
        logger.success(
            "Evaluation shard '{}' finished ({} suite runs)",
            config.name,
            len(all_records),
        )
    return {
        "name": config.name,
        "run_dir": str(run_dir),
        "records": all_records,
        "report_markdown": str(artifacts["markdown"]),
        "report_csv": str(artifacts["csv"]),
        "results_csv": str(results_csv_path),
    }
