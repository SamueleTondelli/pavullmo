"""ITA-Bench suite adapter and pinned upstream task fetcher."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess

import torch

from config import EvalModelConfig, EvalRuntimeConfig, EvalSuiteConfig
from evaluation.models.checkpoints import CheckpointInfo

from .base import SuiteResult, register_suite
from .lm_eval_suite import LMEvalSuite

ITABENCH_REPO_URL = "https://github.com/SapienzaNLP/ita-bench.git"
ITABENCH_DEFAULT_TASKS = [
    "itabench_adapt_cloze",
    "itabench_adapt_mc",
    "itabench_trans_it-it",
]
ITABENCH_LEADERBOARD_TASK = "itabench_leaderboard_it"


def resolve_itabench_tasks_dir(benchmarks_dir: Path, include_path: str = "") -> Path:
    """Locate ITA-Bench's task YAML directory, or fail with clear fetch instructions."""
    if include_path:
        explicit = Path(include_path).expanduser().resolve()
        if not explicit.is_dir():
            raise FileNotFoundError(
                f"ITA-Bench include_path directory not found: {explicit}"
            )
        return explicit

    tasks_dir = benchmarks_dir.expanduser().resolve() / "ita-bench" / "tasks"
    if not tasks_dir.is_dir():
        raise FileNotFoundError(
            f"ITA-Bench tasks directory not found at {tasks_dir}. "
            "Fetch it first with: uv run --extra eval python src/pavullmo/evaluate.py --fetch-itabench"
        )
    return tasks_dir


def fetch_itabench(
    benchmarks_dir: Path,
    *,
    ref: str = "main",
    force: bool = False,
    repo_url: str = ITABENCH_REPO_URL,
) -> Path:
    """Clone or update SapienzaNLP/ita-bench into <benchmarks_dir>/ita-bench."""
    benchmarks_root = benchmarks_dir.expanduser().resolve()
    benchmarks_root.mkdir(parents=True, exist_ok=True)
    target = benchmarks_root / "ita-bench"

    if force and target.exists():
        shutil.rmtree(target)

    if not target.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", ref, repo_url, str(target)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin", ref], check=True)
        subprocess.run(["git", "-C", str(target), "checkout", "FETCH_HEAD"], check=True)

    tasks_dir = target / "tasks"
    if not tasks_dir.is_dir():
        raise RuntimeError(f"cloned repository is missing tasks/ directory: {target}")

    commit_sha = subprocess.check_output(
        ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
    ).strip()
    source_record = {
        "repo_url": repo_url,
        "requested_ref": ref,
        "commit_sha": commit_sha,
        "tasks_dir": str(tasks_dir),
    }
    (target / ".pavullmo_source.json").write_text(
        json.dumps(source_record, indent=2) + "\n", encoding="utf-8"
    )
    return tasks_dir


@contextmanager
def _relative_yaml_function_compat():
    """Allow lm-eval>=0.4.13 to resolve ITA-Bench's `../utils.fn` YAML references."""
    try:
        from lm_eval.tasks import _yaml_loader
    except ImportError:
        yield
        return

    original = getattr(_yaml_loader, "_import_func_in_yml", None)
    load_module = getattr(_yaml_loader, "_load_module_with_cache", None)
    if original is None or load_module is None:
        yield
        return

    def _compat_import(qual: str, base_dir: Path):
        mod_path, _, fn_name = qual.rpartition(".")
        if mod_path and (".." in mod_path or "/" in mod_path):
            rel = (Path(base_dir) / f"{mod_path}.py").resolve()
            if rel.exists():
                module = load_module(rel)
                return getattr(module, fn_name)
        return original(qual, base_dir)

    _yaml_loader._import_func_in_yml = _compat_import
    try:
        yield
    finally:
        _yaml_loader._import_func_in_yml = original


@register_suite("itabench")
class ItaBenchSuite(LMEvalSuite):
    """Run ITA-Bench task groups via lm-evaluation-harness."""

    kind = "itabench"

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
        del default_tasks
        tasks_dir = resolved_include_path or resolve_itabench_tasks_dir(
            Path(runtime_cfg.benchmarks_dir), suite_cfg.include_path
        )
        with _relative_yaml_function_compat():
            return super().run(
                suite_cfg=suite_cfg,
                model_cfg=model_cfg,
                runtime_cfg=runtime_cfg,
                device=device,
                checkpoint_info=checkpoint_info,
                samples_output_path=samples_output_path,
                resolved_include_path=tasks_dir,
                default_tasks=ITABENCH_DEFAULT_TASKS,
            )
