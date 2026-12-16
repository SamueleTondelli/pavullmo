"""lm-evaluation-harness suite runner supporting PavuLLMo and Hugging Face models."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import torch
from loguru import logger

from config import EvalModelConfig, EvalRuntimeConfig, EvalSuiteConfig
from evaluation.models.checkpoints import CheckpointInfo

from .base import SuiteResult, TaskMetric, register_suite

_METRIC_PRIORITY = (
    "acc_norm,none",
    "acc,none",
    "exact_match,none",
    "exact_match,flexible-extract",
    "exact_match,strict-match",
    "f1,none",
    "inst_level_strict_acc,none",
    "prompt_level_strict_acc,none",
    "inst_level_loose_acc,none",
    "prompt_level_loose_acc,none",
    "bleu,none",
    "rougeL,none",
    "word_perplexity,none",
    "byte_perplexity,none",
    "perplexity,none",
)

_SKIP_METRIC_KEYS = {"alias", "samples"}


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def select_primary_metric(metrics: dict[str, Any]) -> tuple[str, float, float | None]:
    """Select the primary numeric metric and optional stderr from an lm_eval task dict."""
    for candidate in _METRIC_PRIORITY:
        if _is_finite_number(metrics.get(candidate)):
            base_name, _, suffix = candidate.partition(",")
            stderr_key = (
                f"{base_name}_stderr,{suffix}" if suffix else f"{base_name}_stderr"
            )
            raw_stderr = metrics.get(stderr_key)
            stderr = float(raw_stderr) if _is_finite_number(raw_stderr) else None
            return candidate, float(metrics[candidate]), stderr

    for key, value in metrics.items():
        if key in _SKIP_METRIC_KEYS or "_stderr" in key:
            continue
        if _is_finite_number(value):
            base_name, _, suffix = key.partition(",")
            stderr_key = (
                f"{base_name}_stderr,{suffix}" if suffix else f"{base_name}_stderr"
            )
            raw_stderr = metrics.get(stderr_key)
            stderr = float(raw_stderr) if _is_finite_number(raw_stderr) else None
            return key, float(value), stderr

    raise ValueError(f"no numeric metric found in task results: {metrics!r}")


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)


def _write_samples(samples: dict[str, Any], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(samples), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return str(path)


@register_suite("lm_eval")
class LMEvalSuite:
    """Execute any lm-evaluation-harness task list or custom YAML task directory."""

    kind = "lm_eval"

    def run(
        self,
        *,
        suite_cfg: EvalSuiteConfig,
        model_cfg: EvalModelConfig,
        runtime_cfg: EvalRuntimeConfig,
        device: torch.device,
        checkpoint_info: CheckpointInfo | None = None,
        samples_output_path: Path | None = None,
        resolved_include_path: Path | None = None,
        default_tasks: list[str] | None = None,
    ) -> SuiteResult:
        try:
            import lm_eval
            from lm_eval.tasks import TaskManager
        except ImportError as error:
            raise ImportError(
                "lm-evaluation-harness is required for benchmark evaluation; "
                "install it with `uv sync --extra eval`."
            ) from error

        tasks = list(suite_cfg.tasks) if suite_cfg.tasks else list(default_tasks or [])
        if not tasks:
            raise ValueError(f"suite {suite_cfg.name!r} has no tasks configured")

        include_path: Path | None = resolved_include_path
        if include_path is None and suite_cfg.include_path:
            include_path = Path(suite_cfg.include_path).expanduser().resolve()
        if include_path is not None and not include_path.exists():
            raise FileNotFoundError(f"lm_eval include_path not found: {include_path}")

        task_manager = (
            TaskManager(include_path=str(include_path))
            if include_path is not None
            else TaskManager()
        )

        batch_size: int | str = (
            "auto"
            if model_cfg.batch_size == "auto"
            else int(model_cfg.batch_size)
        )

        if model_cfg.backend == "pavullmo":
            from evaluation.models.pavullmo_lm import PavullmoLM

            ckpt_path = (
                checkpoint_info.path
                if checkpoint_info is not None
                else (model_cfg.checkpoint or None)
            )
            model_arg: Any = PavullmoLM(
                pretrained=model_cfg.path,
                tokenizer=model_cfg.tokenizer,
                checkpoint=ckpt_path,
                device=str(device),
                dtype=model_cfg.dtype,
                batch_size=batch_size,
                max_length=model_cfg.max_length,
            )
            model_args: dict[str, Any] | None = None
        else:
            model_arg = "hf"
            model_args = {
                "pretrained": model_cfg.path,
                "dtype": model_cfg.dtype,
            }
            if model_cfg.tokenizer:
                model_args["tokenizer"] = model_cfg.tokenizer
            if model_cfg.max_length > 0:
                model_args["max_length"] = model_cfg.max_length
            if model_cfg.trust_remote_code:
                model_args["trust_remote_code"] = True
            if model_cfg.revision:
                model_args["revision"] = model_cfg.revision

        eval_kwargs: dict[str, Any] = {
            "model": model_arg,
            "model_args": model_args,
            "tasks": tasks,
            "num_fewshot": suite_cfg.num_fewshot,
            "batch_size": batch_size,
            "device": str(device),
            "limit": suite_cfg.limit if suite_cfg.limit > 0 else None,
            "log_samples": suite_cfg.log_samples,
            "apply_chat_template": model_cfg.apply_chat_template,
            "system_instruction": model_cfg.system_instruction or None,
            "fewshot_as_multiturn": model_cfg.fewshot_as_multiturn,
            "task_manager": task_manager,
            "random_seed": runtime_cfg.seed,
            "numpy_random_seed": runtime_cfg.seed,
            "torch_random_seed": runtime_cfg.seed,
            "fewshot_random_seed": runtime_cfg.seed,
        }
        eval_kwargs.update(suite_cfg.extra_kwargs)

        logger.info(
            "Running suite '{}' ({}) on model '{}' tasks={}",
            suite_cfg.name,
            suite_cfg.kind,
            model_cfg.id,
            tasks,
        )
        started = time.perf_counter()
        raw = lm_eval.simple_evaluate(**eval_kwargs)
        duration = time.perf_counter() - started
        if raw is None:
            raise RuntimeError("lm_eval.simple_evaluate returned None")

        results_map = raw.get("results") or {}
        groups_map = raw.get("groups") or {}
        group_names = set(groups_map.keys())

        parsed_tasks: list[TaskMetric] = []
        for task_name, metrics in sorted(results_map.items()):
            if not isinstance(metrics, dict):
                continue
            try:
                metric_name, score, stderr = select_primary_metric(metrics)
            except ValueError:
                continue
            parsed_tasks.append(
                TaskMetric(
                    task=task_name,
                    metric_name=metric_name,
                    score=score,
                    stderr=stderr,
                    is_group=task_name in group_names,
                    all_metrics=_json_safe(metrics),
                )
            )

        leaf_scores = [t.score for t in parsed_tasks if not t.is_group]
        if not leaf_scores:
            leaf_scores = [t.score for t in parsed_tasks]
        macro_average = (
            sum(leaf_scores) / len(leaf_scores) if leaf_scores else None
        )

        saved_samples = ""
        if suite_cfg.log_samples and samples_output_path is not None and raw.get("samples"):
            saved_samples = _write_samples(raw["samples"], samples_output_path)

        sanitized_raw = _json_safe(
            {
                "results": results_map,
                "groups": groups_map,
                "n-shot": raw.get("n-shot", {}),
                "higher_is_better": raw.get("higher_is_better", {}),
                "config": raw.get("config", {}),
            }
        )

        return SuiteResult(
            suite_name=suite_cfg.name,
            suite_kind=suite_cfg.kind,
            tasks=parsed_tasks,
            macro_average=macro_average,
            duration_seconds=duration,
            num_fewshot=suite_cfg.num_fewshot,
            limit=suite_cfg.limit,
            raw_results=sanitized_raw,
            samples_path=saved_samples,
        )
