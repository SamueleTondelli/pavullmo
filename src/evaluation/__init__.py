"""Evaluation backends, suites, dataset statistics, and reporting.

Keep top-level imports lightweight so existing utilities (such as evaluate_loss
and inspect_logits) work without installing the optional ``eval`` extra.
"""

from .models.checkpoints import CheckpointInfo, discover_checkpoints, inspect_checkpoint
from .models.metadata import (
    OPEN_MODEL_CATALOG,
    ModelBudget,
    count_pavullmo_parameters,
    format_flops,
    format_tokens,
    resolve_model_budget,
)
from .suites.base import SUITE_REGISTRY, EvalSuite, SuiteResult, TaskMetric, get_suite, register_suite

__all__ = [
    "CheckpointInfo",
    "EvalSuite",
    "ModelBudget",
    "OPEN_MODEL_CATALOG",
    "SUITE_REGISTRY",
    "SuiteResult",
    "TaskMetric",
    "count_pavullmo_parameters",
    "discover_checkpoints",
    "format_flops",
    "format_tokens",
    "get_suite",
    "inspect_checkpoint",
    "register_suite",
    "resolve_model_budget",
]
