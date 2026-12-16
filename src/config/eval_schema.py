"""Typed evaluation and dataset-statistics configuration schemas."""

from __future__ import annotations

import re
from typing import Any, Literal, Self

from pydantic import Field, field_validator, model_validator

from .base import Config
from .schema import LoggingConfig

_SAFE_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _validate_safe_name(value: str, label: str) -> str:
    if not _SAFE_NAME_RE.fullmatch(value):
        raise ValueError(
            f"{label} must be filename-safe and start with a letter or digit"
        )
    return value


class ModelMetadataOverride(Config):
    """Optional overrides for parameter counts, training tokens, and compute budget."""

    parameters_total: int = Field(default=0, ge=0)
    parameters_non_embedding: int = Field(default=0, ge=0)
    training_tokens: int = Field(default=0, ge=0)
    italian_tokens: int = Field(default=0, ge=0)
    compute_flops: float = Field(default=0.0, ge=0.0)
    compute_budget_note: str = ""
    citation: str = ""


class EvalModelConfig(Config):
    """One model (or checkpoint trajectory) to evaluate."""

    id: str = Field(min_length=1)
    backend: Literal["pavullmo", "hf"] = "pavullmo"
    role: Literal["base", "midtrain", "sft", "baseline"] = "base"
    path: str = Field(min_length=1)
    tokenizer: str = ""
    checkpoint: str = ""
    all_checkpoints: bool = False
    checkpoint_stride: int = Field(default=1, ge=1)
    max_checkpoints: int = Field(default=0, ge=0)
    checkpoint_steps: list[int] = Field(default_factory=list)
    dtype: Literal["bfloat16", "float16", "float32", "auto"] = "bfloat16"
    batch_size: str = "auto"
    max_length: int = Field(default=0, ge=0)
    apply_chat_template: bool = False
    system_instruction: str = ""
    fewshot_as_multiturn: bool = False
    trust_remote_code: bool = False
    revision: str = ""
    catalog_key: str = ""
    metadata: ModelMetadataOverride = Field(default_factory=ModelMetadataOverride)

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        return _validate_safe_name(value, "model.id")

    @field_validator("batch_size")
    @classmethod
    def _validate_batch_size(cls, value: str) -> str:
        normalized = value.strip()
        if normalized == "auto":
            return normalized
        if normalized.isdigit() and int(normalized) > 0:
            return normalized
        raise ValueError("model.batch_size must be 'auto' or a positive integer string")

    @field_validator("checkpoint_steps")
    @classmethod
    def _validate_checkpoint_steps(cls, value: list[int]) -> list[int]:
        if any(step < 0 for step in value):
            raise ValueError("model.checkpoint_steps entries must be non-negative")
        return value

    @model_validator(mode="after")
    def _validate_checkpoint_options(self) -> Self:
        if self.backend == "hf" and (
            self.all_checkpoints or self.checkpoint or self.checkpoint_steps
        ):
            raise ValueError(
                "checkpoint trajectory options are only supported for backend='pavullmo'"
            )
        if self.all_checkpoints and self.checkpoint:
            raise ValueError("provide either model.checkpoint or model.all_checkpoints, not both")
        if self.fewshot_as_multiturn and not self.apply_chat_template:
            raise ValueError(
                "model.fewshot_as_multiturn requires model.apply_chat_template=true"
            )
        return self


class EvalSuiteConfig(Config):
    """One evaluation suite and its task selection."""

    name: str = Field(min_length=1)
    kind: Literal["itabench", "lm_eval", "val_loss"] = "itabench"
    tasks: list[str] = Field(default_factory=list)
    num_fewshot: int = Field(default=0, ge=0)
    limit: int = Field(default=0, ge=0, description="Zero evaluates full task splits.")
    include_path: str = ""
    log_samples: bool = False
    extra_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_safe_name(value, "suite.name")


class EvalRuntimeConfig(Config):
    """Paths and execution controls for benchmark evaluation."""

    output_dir: str = Field(default="artifacts/evaluations", min_length=1)
    results_csv: str = Field(default="artifacts/results/eval_runs.csv", min_length=1)
    benchmarks_dir: str = Field(default="artifacts/benchmarks", min_length=1)
    dataset_dir: str = Field(default="artifacts/datasets", min_length=1)
    device: Literal["auto", "cuda", "cpu"] = "auto"
    seed: int = Field(default=42, ge=0)
    skip_existing: bool = True
    generate_plots: bool = True


class EvalConfig(Config):
    """Root configuration for multi-suite evaluation and model comparison."""

    name: str
    models: list[EvalModelConfig] = Field(default_factory=list)
    suites: list[EvalSuiteConfig] = Field(default_factory=list)
    runtime: EvalRuntimeConfig = Field(default_factory=EvalRuntimeConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_safe_name(value, "name")

    @model_validator(mode="after")
    def _validate_eval_config(self) -> Self:
        model_ids = [model.id for model in self.models]
        if len(model_ids) != len(set(model_ids)):
            raise ValueError("models entries must have unique ids")
        suite_names = [suite.name for suite in self.suites]
        if len(suite_names) != len(set(suite_names)):
            raise ValueError("suites entries must have unique names")
        needs_tokenizer = any(suite.kind != "val_loss" for suite in self.suites)
        if needs_tokenizer:
            for model in self.models:
                if model.backend == "pavullmo" and not model.tokenizer:
                    raise ValueError(
                        f"pavullmo model {model.id!r} requires a tokenizer path for non-val_loss suites"
                    )
        return self


class DatasetEntryConfig(Config):
    """One dataset artifact or corpus to profile across pretraining/midtraining/SFT."""

    name: str = Field(min_length=1)
    stage: Literal["pretraining", "midtraining", "sft"]
    format: Literal["auto", "token_stream", "sft_stream", "parquet", "jsonl"] = "auto"
    path: str = Field(min_length=1)
    source: str = ""
    domain: str = ""
    tokenizer: str = ""
    text_column: str = "text"
    source_column: str = ""
    domain_column: str = ""
    max_documents: int = Field(default=0, ge=0)
    context_lengths: list[int] = Field(default_factory=lambda: [1024, 2048, 4096])

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_safe_name(value, "dataset.name")

    @field_validator("context_lengths")
    @classmethod
    def _validate_context_lengths(cls, value: list[int]) -> list[int]:
        if any(length <= 0 for length in value):
            raise ValueError("dataset.context_lengths entries must be positive")
        return value


class DatasetStatsConfig(Config):
    """Root configuration for dataset statistics reporting across training stages."""

    name: str
    datasets: list[DatasetEntryConfig] = Field(default_factory=list)
    dataset_dir: str = Field(default="artifacts/datasets", min_length=1)
    output_dir: str = Field(
        default="artifacts/evaluations/dataset_stats", min_length=1
    )
    generate_plots: bool = True
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        return _validate_safe_name(value, "name")

    @model_validator(mode="after")
    def _validate_datasets(self) -> Self:
        names = [entry.name for entry in self.datasets]
        if len(names) != len(set(names)):
            raise ValueError("datasets entries must have unique names")
        return self
