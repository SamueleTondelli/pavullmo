"""Held-out token dataset cross-entropy / perplexity suite."""

from __future__ import annotations

import math
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from components.data import TokenBlockDataset
from config import EvalModelConfig, EvalRuntimeConfig, EvalSuiteConfig
from evaluation.evaluate_loss import validation_loss
from evaluation.models.checkpoints import CheckpointInfo
from pavullmo.generate import load_model

from .base import SuiteResult, TaskMetric, register_suite


def _resolve_dataset_path(dataset_dir: Path, path_value: str) -> Path:
    candidate = Path(path_value).expanduser()
    return candidate if candidate.is_absolute() else (dataset_dir / candidate).resolve()


@register_suite("val_loss")
class ValidationLossSuite:
    """Evaluate complete token-shard cross-entropy and perplexity on PavuLLMo checkpoints."""

    kind = "val_loss"

    def run(
        self,
        *,
        suite_cfg: EvalSuiteConfig,
        model_cfg: EvalModelConfig,
        runtime_cfg: EvalRuntimeConfig,
        device: torch.device,
        checkpoint_info: CheckpointInfo | None = None,
        samples_output_path: Path | None = None,
    ) -> SuiteResult:
        del samples_output_path
        if model_cfg.backend != "pavullmo":
            raise ValueError(
                f"val_loss suite only supports backend='pavullmo', got {model_cfg.backend!r}"
            )
        if not suite_cfg.tasks:
            raise ValueError(
                f"val_loss suite {suite_cfg.name!r} requires dataset paths in suite.tasks"
            )

        model_path = Path(model_cfg.path).expanduser().resolve()
        model_dir = model_path.parent if model_path.is_file() else model_path
        ckpt_path = (
            checkpoint_info.path
            if checkpoint_info is not None
            else (
                model_path
                if model_path.is_file()
                else (Path(model_cfg.checkpoint) if model_cfg.checkpoint else None)
            )
        )

        started = time.perf_counter()
        model, vocab_size, seq_len = load_model(model_dir, device, checkpoint=ckpt_path)
        batch_size = 16 if model_cfg.batch_size == "auto" else int(model_cfg.batch_size)
        dataset_root = Path(runtime_cfg.dataset_dir).expanduser().resolve()

        tasks: list[TaskMetric] = []
        raw_results: dict[str, dict[str, float]] = {}

        for task_spec in suite_cfg.tasks:
            dataset_path = _resolve_dataset_path(dataset_root, task_spec)
            dataset = TokenBlockDataset(dataset_path, seq_len)
            ds_vocab = dataset.metadata.get("tokenizer", {}).get("vocab_size")
            if ds_vocab is not None and int(ds_vocab) != vocab_size:
                raise ValueError(
                    f"dataset {dataset_path} vocabulary size {ds_vocab} does not match "
                    f"model vocabulary size {vocab_size}"
                )
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            loss_val = validation_loss(model, loader, device)
            ppl_val = math.exp(min(loss_val, 50.0))
            metrics = {"cross_entropy": loss_val, "perplexity": ppl_val}
            raw_results[task_spec] = metrics
            tasks.append(
                TaskMetric(
                    task=task_spec,
                    metric_name="cross_entropy",
                    score=loss_val,
                    stderr=None,
                    is_group=False,
                    all_metrics=metrics,
                )
            )

        duration = time.perf_counter() - started
        macro_avg = sum(t.score for t in tasks) / len(tasks) if tasks else None
        return SuiteResult(
            suite_name=suite_cfg.name,
            suite_kind=suite_cfg.kind,
            tasks=tasks,
            macro_average=macro_avg,
            duration_seconds=duration,
            num_fewshot=0,
            limit=0,
            raw_results={"results": raw_results},
        )
