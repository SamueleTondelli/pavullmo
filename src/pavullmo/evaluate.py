"""TOML-configured multi-suite evaluation entry point."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from config import EvalConfig, configure_logging
from evaluation.models.metadata import OPEN_MODEL_CATALOG, format_flops, format_tokens
from evaluation.suites.itabench import fetch_itabench
from pavullmo.cli import (
    EVAL_PRESET_DIR,
    PRESET_DIR,
    load_typed_config,
    parse_extends,
    parse_overrides,
)


def _print_baselines() -> None:
    header = (
        f"{'Model ID':<38} {'Params':>9} {'Non-Emb':>9} "
        f"{'Tokens':>9} {'IT Tokens':>10} {'FLOPs (6ND)':>12}  Notes"
    )
    print(header)
    print("-" * len(header))
    for model_id, budget in OPEN_MODEL_CATALOG.items():
        flops = budget.compute_flops_non_emb or budget.compute_flops_total
        print(
            f"{model_id:<38} "
            f"{format_tokens(budget.parameters_total):>9} "
            f"{format_tokens(budget.parameters_non_embedding):>9} "
            f"{format_tokens(budget.training_tokens):>9} "
            f"{format_tokens(budget.italian_tokens):>10} "
            f"{format_flops(flops):>12}  "
            f"{budget.compute_budget_note}"
        )


def prepare_eval_config(
    config: str | Path,
    overrides: dict[str, object],
    *,
    extends: Sequence[str | Path] = (),
) -> EvalConfig:
    """Load EvalConfig from a file or bundled eval preset."""
    return load_typed_config(
        EvalConfig,
        config,
        overrides=overrides,
        extends=extends,
        preset_dirs=(EVAL_PRESET_DIR, PRESET_DIR),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML evaluation config or bundled preset name under configs/eval/",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="FIELD=VALUE;FIELD=VALUE",
        help="semicolon-separated overrides; repeatable; later assignments win",
    )
    parser.add_argument(
        "--extends",
        action="append",
        default=[],
        metavar="CONFIG;CONFIG",
        help="append semicolon-separated presets to the config's extends; repeatable",
    )
    parser.add_argument(
        "--fetch-itabench",
        action="store_true",
        help="clone/update SapienzaNLP/ita-bench tasks into artifacts/benchmarks/ita-bench",
    )
    parser.add_argument(
        "--itabench-ref",
        default="main",
        help="git branch/tag/commit for --fetch-itabench (default: main)",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=Path("artifacts/benchmarks"),
        help="destination directory for fetched benchmark suites",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-clone ITA-Bench from scratch when used with --fetch-itabench",
    )
    parser.add_argument(
        "--list-baselines",
        action="store_true",
        help="print built-in open-source baseline models and their token/compute budgets",
    )
    parser.add_argument(
        "--only-model",
        action="append",
        default=[],
        metavar="ID;ID",
        help="run only matching model.id entries (repeatable or semicolon-separated)",
    )
    parser.add_argument(
        "--only-suite",
        action="append",
        default=[],
        metavar="NAME;NAME",
        help="run only matching suite.name entries (repeatable or semicolon-separated)",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="skip summary report/plot generation (useful for parallel shard workers)",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="skip updating runtime.results_csv (useful for parallel shard workers)",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="load cached shard JSON results, sync CSV, and generate report/plots only",
    )
    parser.add_argument(
        "--list-jobs",
        action="store_true",
        help="print `<model_id>\\t<suite_name>` shards for the resolved config and exit",
    )
    return parser


def _parse_filter_list(values: Sequence[str]) -> set[str] | None:
    items = [
        item.strip()
        for raw in values
        for item in raw.split(";")
        if item.strip()
    ]
    return set(items) if items else None


def _resolve_jobs(
    config: EvalConfig,
    only_models: set[str] | None,
    only_suites: set[str] | None,
) -> list[tuple[str, str]]:
    if only_models is not None:
        known_models = {m.id for m in config.models}
        unknown_models = sorted(only_models - known_models)
        if unknown_models:
            raise ValueError(f"unknown --only-model id(s): {unknown_models!r}")
    if only_suites is not None:
        known_suites = {s.name for s in config.suites}
        unknown_suites = sorted(only_suites - known_suites)
        if unknown_suites:
            raise ValueError(f"unknown --only-suite name(s): {unknown_suites!r}")
    return [
        (m.id, s.name)
        for m in config.models
        if only_models is None or m.id in only_models
        for s in config.suites
        if only_suites is None or s.name in only_suites
    ]


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging()

    if args.list_baselines:
        _print_baselines()
        if not args.fetch_itabench and args.config is None:
            return

    if args.fetch_itabench:
        tasks_dir = fetch_itabench(
            args.benchmarks_dir,
            ref=args.itabench_ref,
            force=args.force,
        )
        logger.info("ITA-Bench tasks ready at {}", tasks_dir)
        if args.config is None:
            return

    if args.config is None:
        parser.error("provide --config, --fetch-itabench, or --list-baselines")

    only_models = _parse_filter_list(args.only_model)
    only_suites = _parse_filter_list(args.only_suite)

    try:
        overrides = parse_overrides(args.override)
        config = prepare_eval_config(
            args.config,
            overrides,
            extends=parse_extends(args.extends),
        )
        jobs = _resolve_jobs(config, only_models, only_suites)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    if args.list_jobs:
        for model_id, suite_name in jobs:
            print(f"{model_id}\t{suite_name}")
        return

    from evaluation.runner import run_evaluation

    is_shard = bool(only_models or only_suites or args.no_report or args.no_csv)
    result = run_evaluation(
        config,
        only_models=only_models,
        only_suites=only_suites,
        write_report=not args.no_report,
        write_csv=not args.no_csv,
        save_config=args.report_only or not is_shard,
        report_only=args.report_only,
    )
    if result["report_markdown"]:
        logger.info(
            "Evaluation '{}' wrote report to {}",
            result["name"],
            result["report_markdown"],
        )
    else:
        logger.info("Evaluation shard '{}' finished cleanly", result["name"])


if __name__ == "__main__":
    main()
