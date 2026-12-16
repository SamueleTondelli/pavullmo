"""Discover and inspect PavuLLMo checkpoints for single or trajectory evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import torch

from config import EvalModelConfig, ModelConfig
from config.serialization import parse_toml
from pavullmo.generate import find_checkpoint

_STEP_RE = re.compile(r"step_([0-9]+)\.pt$")


@dataclass(frozen=True)
class CheckpointInfo:
    """Metadata extracted from a PavuLLMo checkpoint without allocating GPU weights."""

    path: Path
    label: str
    step: int
    tokens_seen: int
    tokens_seen_exact: bool
    total_steps: int
    train_loss: float | None
    validation_loss: float | None
    model_config: ModelConfig
    full_state: bool
    train_dataset_path: str = ""


def _parse_step_from_name(path: Path) -> int:
    match = _STEP_RE.match(path.name)
    return int(match.group(1)) if match else 0


def _optional_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def inspect_checkpoint(
    checkpoint_path: str | Path,
    *,
    model_dir: Path | None = None,
) -> CheckpointInfo:
    """Read checkpoint metadata and ModelConfig on CPU."""
    resolved = Path(checkpoint_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"checkpoint not found: {resolved}")

    payload = torch.load(resolved, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint must contain a dictionary: {resolved}")

    if "trainer_state" in payload:
        text = payload.get("config_toml")
        if not isinstance(text, str):
            raise ValueError(f"checkpoint is missing its TOML configuration: {resolved}")
        trainer_state = payload.get("trainer_state")
        if not isinstance(trainer_state, dict):
            raise ValueError(f"checkpoint trainer_state must be a dict: {resolved}")
        full_state = bool(payload.get("full_state", False))
    else:
        base_dir = model_dir or resolved.parent
        config_path = base_dir / "config.toml"
        if not config_path.is_file():
            raise FileNotFoundError(
                f"model config not found: {config_path}; run migrate_checkpoint_config.py first"
            )
        text = config_path.read_text(encoding="utf-8")
        trainer_state = {}
        full_state = False

    data = parse_toml(text)
    model_section = data.get("model")
    if not isinstance(model_section, dict):
        raise ValueError(f"saved configuration must contain a [model] section: {resolved}")
    model_config = ModelConfig.model_validate(
        model_section, context={"warn_unknown_config": False}
    )

    progress = trainer_state.get("progress")
    if not isinstance(progress, dict):
        progress = {}

    raw_step = progress.get("global_step")
    step = (
        int(raw_step)
        if isinstance(raw_step, int) and not isinstance(raw_step, bool)
        else _parse_step_from_name(resolved)
    )
    raw_total_steps = progress.get("total_steps")
    total_steps = (
        int(raw_total_steps)
        if isinstance(raw_total_steps, int) and not isinstance(raw_total_steps, bool)
        else 0
    )

    raw_tokens = progress.get("tokens_seen")
    if isinstance(raw_tokens, int) and not isinstance(raw_tokens, bool) and (raw_tokens > 0 or step == 0):
        tokens_seen = raw_tokens
        tokens_seen_exact = True
    else:
        tokens_seen = 0
        tokens_seen_exact = False
        training_section = data.get("training")
        if step > 0 and isinstance(training_section, dict):
            batch_size = training_section.get("batch_size")
            grad_accum = training_section.get("grad_accum_steps", 1)
            if (
                isinstance(batch_size, int)
                and isinstance(grad_accum, int)
                and batch_size > 0
                and grad_accum > 0
            ):
                tokens_seen = step * batch_size * grad_accum * model_config.seq_len

    train_dataset_path = ""
    train_ds = data.get("train_dataset")
    if isinstance(train_ds, dict) and isinstance(train_ds.get("path"), str):
        train_dataset_path = train_ds["path"]

    train_loss = _optional_float(progress.get("train_loss"))
    validation_loss = _optional_float(progress.get("validation_loss"))
    del payload

    return CheckpointInfo(
        path=resolved,
        label=resolved.stem,
        step=step,
        tokens_seen=tokens_seen,
        tokens_seen_exact=tokens_seen_exact,
        total_steps=total_steps,
        train_loss=train_loss,
        validation_loss=validation_loss,
        model_config=model_config,
        full_state=full_state,
        train_dataset_path=train_dataset_path,
    )


def _select_evenly_spaced(items: list[CheckpointInfo], max_count: int) -> list[CheckpointInfo]:
    if max_count <= 0 or len(items) <= max_count:
        return items
    if max_count == 1:
        return [items[-1]]
    last_idx = len(items) - 1
    indices = sorted(
        {
            round(i * last_idx / (max_count - 1))
            for i in range(max_count)
        }
    )
    return [items[idx] for idx in indices]


def discover_checkpoints(model_cfg: EvalModelConfig) -> list[CheckpointInfo]:
    """Resolve one checkpoint or an ordered trajectory of checkpoints for a PavuLLMo run."""
    if model_cfg.backend != "pavullmo":
        raise ValueError("discover_checkpoints requires backend='pavullmo'")

    model_path = Path(model_cfg.path).expanduser().resolve()
    if model_path.is_file():
        if model_cfg.checkpoint:
            raise ValueError(
                f"model {model_cfg.id!r} points directly to file {model_path}; omit model.checkpoint"
            )
        return [inspect_checkpoint(model_path, model_dir=model_path.parent)]

    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory or checkpoint not found: {model_path}")

    if not model_cfg.all_checkpoints:
        ckpt_arg = Path(model_cfg.checkpoint) if model_cfg.checkpoint else None
        resolved = find_checkpoint(model_path, ckpt_arg)
        return [inspect_checkpoint(resolved, model_dir=model_path)]

    ckpt_dir = model_path / "checkpoints"
    if not ckpt_dir.is_dir():
        ckpt_dir = model_path

    candidates = [
        path
        for path in ckpt_dir.glob("step_*.pt")
        if path.is_file() and _STEP_RE.match(path.name)
    ]
    if not candidates:
        raise FileNotFoundError(f"no step_*.pt checkpoints found in {ckpt_dir}")

    infos = [inspect_checkpoint(path, model_dir=model_path) for path in candidates]
    infos.sort(key=lambda item: (item.step, item.path.name))

    if model_cfg.checkpoint_steps:
        wanted = set(model_cfg.checkpoint_steps)
        by_step = {info.step: info for info in infos}
        missing = sorted(wanted - set(by_step))
        if missing:
            raise FileNotFoundError(
                f"requested checkpoint steps {missing} not found in {ckpt_dir}"
            )
        infos = [by_step[step] for step in sorted(wanted)]

    if model_cfg.checkpoint_stride > 1 and len(infos) > 1:
        strided = infos[:: model_cfg.checkpoint_stride]
        if strided[-1].path != infos[-1].path:
            strided.append(infos[-1])
        infos = strided

    if model_cfg.max_checkpoints > 0:
        infos = _select_evenly_spaced(infos, model_cfg.max_checkpoints)

    return infos
