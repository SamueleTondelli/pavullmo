"""TOML-configured dataset statistics entry point across training stages."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from config import DatasetStatsConfig, configure_logging
from evaluation.dataset_stats import run_dataset_stats
from pavullmo.cli import (
    EVAL_PRESET_DIR,
    PRESET_DIR,
    load_typed_config,
    parse_extends,
    parse_overrides,
)


def prepare_dataset_stats_config(
    config: str | Path,
    overrides: dict[str, object],
    *,
    extends: Sequence[str | Path] = (),
) -> DatasetStatsConfig:
    """Load DatasetStatsConfig from a file or bundled preset."""
    return load_typed_config(
        DatasetStatsConfig,
        config,
        overrides=overrides,
        extends=extends,
        preset_dirs=(EVAL_PRESET_DIR, PRESET_DIR),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="TOML dataset stats config or bundled preset name under configs/eval/",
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
    args = parser.parse_args(argv)
    configure_logging()

    try:
        overrides = parse_overrides(args.override)
        config = prepare_dataset_stats_config(
            args.config,
            overrides,
            extends=parse_extends(args.extends),
        )
    except (ValueError, OSError) as error:
        parser.error(str(error))

    result = run_dataset_stats(config)
    logger.info("Dataset stats '{}' wrote {}", result["name"], result["markdown"])


if __name__ == "__main__":
    main()
