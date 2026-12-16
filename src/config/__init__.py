"""Typed TOML configuration shared by local and cloud training entry points."""

from .base import Config
from .eval_schema import (
    DatasetEntryConfig,
    DatasetStatsConfig,
    EvalConfig,
    EvalModelConfig,
    EvalRuntimeConfig,
    EvalSuiteConfig,
    ModelMetadataOverride,
)
from .logging import configure_logging
from .schema import (
    AdamWConfig,
    CheckpointConfig,
    DistributedConfig,
    EvaluationConfig,
    LoggingConfig,
    ModelConfig,
    MuonConfig,
    OptimizerConfig,
    PretrainingConfig,
    RoPEScalingConfig,
    RuntimeConfig,
    ScheduleConfig,
    TokenDatasetConfig,
    TrainingConfig,
    TrainerConfig,
)

__all__ = [
    "Config",
    "AdamWConfig",
    "CheckpointConfig",
    "DatasetEntryConfig",
    "DatasetStatsConfig",
    "DistributedConfig",
    "EvalConfig",
    "EvalModelConfig",
    "EvalRuntimeConfig",
    "EvalSuiteConfig",
    "EvaluationConfig",
    "TokenDatasetConfig",
    "LoggingConfig",
    "ModelConfig",
    "ModelMetadataOverride",
    "MuonConfig",
    "OptimizerConfig",
    "PretrainingConfig",
    "RoPEScalingConfig",
    "RuntimeConfig",
    "ScheduleConfig",
    "TrainingConfig",
    "TrainerConfig",
    "configure_logging",
]
