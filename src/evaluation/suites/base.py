"""Suite protocol, result dataclasses, and extensible suite registry."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    import torch

    from config import EvalModelConfig, EvalRuntimeConfig, EvalSuiteConfig
    from evaluation.models.checkpoints import CheckpointInfo


@dataclass(frozen=True)
class TaskMetric:
    """Primary score and full metric payload for one task or task group."""

    task: str
    metric_name: str
    score: float
    stderr: float | None = None
    is_group: bool = False
    all_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SuiteResult:
    """Normalized output returned by every evaluation suite."""

    suite_name: str
    suite_kind: str
    tasks: list[TaskMetric]
    macro_average: float | None
    duration_seconds: float
    num_fewshot: int
    limit: int
    raw_results: dict[str, Any] = field(default_factory=dict)
    samples_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_name": self.suite_name,
            "suite_kind": self.suite_kind,
            "tasks": [task.to_dict() for task in self.tasks],
            "macro_average": self.macro_average,
            "duration_seconds": self.duration_seconds,
            "num_fewshot": self.num_fewshot,
            "limit": self.limit,
            "raw_results": self.raw_results,
            "samples_path": self.samples_path,
        }


class EvalSuite(Protocol):
    """Contract implemented by every evaluation suite backend."""

    kind: str

    def run(
        self,
        *,
        suite_cfg: EvalSuiteConfig,
        model_cfg: EvalModelConfig,
        runtime_cfg: EvalRuntimeConfig,
        device: torch.device,
        checkpoint_info: CheckpointInfo | None = None,
        samples_output_path: Path | None = None,
    ) -> SuiteResult: ...


SUITE_REGISTRY: dict[str, type[EvalSuite]] = {}


def register_suite(kind: str):
    """Register an EvalSuite implementation by config suite.kind."""

    def decorator(cls: type[EvalSuite]) -> type[EvalSuite]:
        SUITE_REGISTRY[kind] = cls
        return cls

    return decorator


def get_suite(kind: str) -> EvalSuite:
    """Instantiate the registered EvalSuite for ``kind``."""
    # Import built-in suite modules lazily so callers need only evaluation.suites.
    if kind not in SUITE_REGISTRY:
        if kind == "lm_eval":
            from . import lm_eval_suite  # noqa: F401
        elif kind == "itabench":
            from . import itabench  # noqa: F401
        elif kind == "val_loss":
            from . import loss_suite  # noqa: F401
    cls = SUITE_REGISTRY.get(kind)
    if cls is None:
        raise KeyError(
            f"unknown evaluation suite kind {kind!r}; available: {sorted(SUITE_REGISTRY)}"
        )
    return cls()
