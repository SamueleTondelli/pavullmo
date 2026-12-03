"""Explicit Loguru setup for local and cloud entry points."""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger

from .schema import LoggingConfig

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | {name}:{line} | <level>{message}</level>"
)

_LEVEL_ORDER = {
    "TRACE": 5,
    "DEBUG": 10,
    "INFO": 20,
    "SUCCESS": 25,
    "WARNING": 30,
    "ERROR": 40,
    "CRITICAL": 50,
}


def configure_logging(
    settings: LoggingConfig | None = None,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> list[int]:
    """Replace sinks explicitly; importing configs leaves existing sinks intact.

    The optional file sink uses Loguru's rotation/retention. Diagnostic locals
    are disabled so validation failures do not dump unrelated process state.
    In multi-process runs, non-zero ranks log warnings/errors to console only.
    """
    settings = settings or LoggingConfig()
    logger.remove()
    handlers = []
    if world_size > 1:
        log_format = (
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            f"rank={rank} | "
            "<level>{level: <8}</level> | {name}:{line} | <level>{message}</level>"
        )
        level = (
            settings.level
            if rank == 0 or _LEVEL_ORDER.get(settings.level, 0) >= _LEVEL_ORDER["WARNING"]
            else "WARNING"
        )
    else:
        log_format = LOG_FORMAT
        level = settings.level
    options = dict(
        level=level, format=log_format, enqueue=settings.enqueue,
        backtrace=False, diagnose=False,
    )
    if settings.console:
        handlers.append(logger.add(sys.stderr, **options))
    if settings.file and rank == 0:
        path = Path(settings.file).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logger.add(
            path, rotation=settings.rotation, retention=settings.retention,
            encoding="utf-8", **options,
        ))
    return handlers
