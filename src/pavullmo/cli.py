"""Shared TOML config composition and CLI override parsing helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import tomllib
from typing import Any, TypeVar

from config.base import Config

ConfigT = TypeVar("ConfigT", bound=Config)

PRESET_DIR = Path(__file__).resolve().parent / "configs"
EVAL_PRESET_DIR = PRESET_DIR / "eval"


def parse_extends(groups: Sequence[str]) -> list[str]:
    """Parse semicolon-separated preset paths without involving config classes."""
    return [item.strip() for group in groups for item in group.split(";") if item.strip()]


def _config_path(
    value: str | Path,
    *,
    relative_to: Path | None = None,
    preset_dirs: Sequence[Path] = (PRESET_DIR,),
) -> Path:
    """Find a file, optionally adding .toml; bundled presets also accept names."""
    path = Path(value).expanduser()
    names = [path] if path.suffix else [path, path.with_suffix(".toml")]
    directories = (
        ([relative_to] if relative_to is not None else [])
        + [Path.cwd()]
        + list(preset_dirs)
    )
    for directory in directories:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(f"config not found: {value}")


def _override_items(text: str) -> list[str]:
    """Split on semicolons outside TOML strings, arrays and inline tables."""
    items = []
    start = depth = 0
    quote = ""
    escaped = False
    for index, character in enumerate(text):
        if quote:
            if escaped:
                escaped = False
            elif character == "\\" and quote == '"':
                escaped = True
            elif character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
        elif character in "[{":
            depth += 1
        elif character in "]}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced brackets in --override")
        elif character == ";" and depth == 0:
            items.append(text[start:index])
            start = index + 1
    if quote or depth:
        raise ValueError("unterminated string or brackets in --override")
    items.append(text[start:])
    return [item.strip() for item in items if item.strip()]


def _has_unquoted_char(text: str, targets: str) -> bool:
    quote = ""
    escaped = False
    for character in text:
        if quote:
            if escaped:
                escaped = False
            elif character == "\\" and quote == '"':
                escaped = True
            elif character == quote:
                quote = ""
        elif character in "\"'":
            quote = character
        elif character in targets:
            return True
    return False


def parse_overrides(groups: Sequence[str]) -> dict[str, Any]:
    """Parse CLI values once, returning the typed mapping expected by configs.

    Values use TOML syntax; bare words/paths are accepted as strings. Later
    assignments win. Quote the whole argument so the shell retains semicolons.
    """
    overrides: dict[str, Any] = {}
    for group in groups:
        for item in _override_items(group):
            if "\n" in item or "\r" in item:
                raise ValueError("newlines are not allowed in --override")
            path, separator, raw = item.partition("=")
            path, raw = path.strip(), raw.strip()
            if not separator or not path or not raw:
                raise ValueError(f"expected field=value in --override, got {item!r}")
            if _has_unquoted_char(raw, "#"):
                raise ValueError(
                    f"unquoted '#' is not allowed in --override value {raw!r}; quote the string instead"
                )
            try:
                parsed = tomllib.loads(f"value = {raw}")
            except tomllib.TOMLDecodeError:
                value: Any = raw
            else:
                if set(parsed.keys()) != {"value"}:
                    raise ValueError(f"invalid --override value {raw!r}")
                value = parsed["value"]
            overrides[path] = value
    return overrides


def load_typed_config(
    config_type: type[ConfigT],
    config: str | Path,
    *,
    overrides: Mapping[str, Any] | None = None,
    extends: Sequence[str | Path] = (),
    preset_dirs: Sequence[Path] = (PRESET_DIR,),
) -> ConfigT:
    """Resolve config file + includes + overrides into a typed Config instance."""
    path = _config_path(config, preset_dirs=preset_dirs)
    includes = [
        _config_path(item, relative_to=path.parent, preset_dirs=preset_dirs)
        for item in extends
    ]
    return config_type.load(path, overrides=overrides, extends=includes)
