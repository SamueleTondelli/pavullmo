from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from components.checkpoint import model_state_from_checkpoint
from components.data import TokenBlockDataset
from config import ModelConfig
from config.serialization import parse_toml
from model import DecoderTransformer
from pavullmo.generate import find_checkpoint
from pavullmo.migrate_checkpoint_config import legacy_model_config

from scaling.fit_scaling import exact_flops_per_token


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent

EVALUATION_RESULT_FIELDS = (
    "tokenizer",
    "parameters",
    "train_tokens",
    "validation_loss",
)
EVALUATION_RESULT_FIELDS_EXTENDED = (
    *EVALUATION_RESULT_FIELDS,
    "total_parameters",
    "flops_per_token",
)


@dataclass(frozen=True)
class LoadedScalingModel:
    model: DecoderTransformer
    model_config: ModelConfig
    tokenizer_label: str
    validation_dir: Path | None
    train_dir: Path | None
    train_tokens: int | None


def env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


BATCH_SIZE = int(os.environ.get("BATCH_SIZE", 32))
SEED = int(os.environ.get("SEED", 42))

# Data, evaluation, and runtime settings.
DATASET_DIR = Path(
    os.environ.get("DATASET_DIR", str(PROJECT_DIR / "artifacts" / "datasets"))
).expanduser()
NUM_WORKERS = int(os.environ.get("NUM_WORKERS", 4))
PIN_MEMORY = env_bool("PIN_MEMORY", True)


def _resolve_dataset_child(dataset_root: Path, relative_name: str) -> Path:
    if not relative_name or relative_name in {".", ".."}:
        raise ValueError(f"invalid dataset path: {relative_name!r}")
    if ".." in Path(relative_name).parts:
        raise ValueError(f"dataset path {relative_name!r} must not contain '..'")
    root = dataset_root.expanduser().resolve()
    candidate = (root / relative_name).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"dataset path {relative_name!r} escapes dataset root {root}"
        ) from error
    if not relative.parts:
        raise ValueError(f"invalid dataset path: {relative_name!r}")
    return candidate


def _validate_legacy_name(value: str, field_name: str) -> str:
    if "/" in value or "\\" in value or ".." in value:
        raise ValueError(f"invalid {field_name}: {value!r}")
    return value


def _resolve_config_dataset(raw_path: object, dataset_dir: Path) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    candidate = Path(raw_path.strip()).expanduser()
    if candidate.is_absolute():
        return candidate
    return _resolve_dataset_child(dataset_dir, str(candidate))


def _derive_tokenizer_label(validation_dir: Path) -> str:
    name = validation_dir.name
    if name.startswith("validation_"):
        return name.removeprefix("validation_")
    if name == "validation":
        return ""
    return name


def _resolve_csv_fields(csv_path: Path, *, include_flops: bool) -> tuple[str, ...]:
    expected = EVALUATION_RESULT_FIELDS_EXTENDED if include_flops else EVALUATION_RESULT_FIELDS
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return expected
    with csv_path.open(encoding="utf-8", newline="") as file:
        header = tuple(next(csv.reader(file), ()))
    if not include_flops and header == EVALUATION_RESULT_FIELDS_EXTENDED:
        return EVALUATION_RESULT_FIELDS_EXTENDED
    if header != expected:
        raise ValueError(
            f"unexpected evaluation CSV columns in {csv_path}: {header}"
        )
    return header


def build_loader(
    dataset: TokenBlockDataset,
    *,
    shuffle: bool,
    generator: torch.Generator | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    kwargs: dict[str, object] = {
        "dataset": dataset,
        "batch_size": BATCH_SIZE,
        "shuffle": shuffle,
        "drop_last": False,
        "num_workers": NUM_WORKERS,
        "pin_memory": PIN_MEMORY,
        "persistent_workers": NUM_WORKERS > 0,
        "generator": generator,
    }
    if NUM_WORKERS > 0:
        kwargs["prefetch_factor"] = 2
    return DataLoader(**kwargs)


@torch.no_grad()
def validation_loss(
    model: torch.nn.Module,
    validation_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    token_count = 0

    try:
        for input_ids, targets in validation_loader:
            input_ids = input_ids.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            autocast_context = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if device.type == "cuda" and torch.cuda.is_bf16_supported()
                else nullcontext()
            )
            with autocast_context:
                logits = model(input_ids)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                    reduction="sum",
                )

            loss_sum += loss.item()
            token_count += targets.numel()
    finally:
        model.train(was_training)

    if token_count == 0:
        raise RuntimeError("validation loader did not produce any tokens")
    result = loss_sum / token_count
    if not math.isfinite(result):
        raise FloatingPointError(f"non-finite validation loss: {result}")
    return result


def _load_from_current_payload(
    payload: dict[str, object],
    *,
    config_text: str,
    dataset_dir: Path,
) -> tuple[ModelConfig, dict[str, torch.Tensor], str, Path | None, Path | None, int | None]:
    state_dict = model_state_from_checkpoint(payload)
    data = parse_toml(config_text)
    if not isinstance(data.get("model"), dict):
        raise ValueError("saved configuration must contain a [model] section")
    model_config = ModelConfig.from_dict(data["model"])

    train_tokens: int | None = None
    trainer_state = payload.get("trainer_state")
    if isinstance(trainer_state, dict):
        progress = trainer_state.get("progress")
        if isinstance(progress, dict):
            raw_tokens = progress.get("tokens_seen")
            if type(raw_tokens) is int and raw_tokens > 0:
                train_tokens = raw_tokens

    validation_section = data.get("validation_dataset")
    train_section = data.get("train_dataset")
    legacy_section = data.get("data")
    val_raw = (
        validation_section.get("path")
        if isinstance(validation_section, dict)
        else legacy_section.get("validation")
        if isinstance(legacy_section, dict)
        else None
    )
    train_raw = (
        train_section.get("path")
        if isinstance(train_section, dict)
        else legacy_section.get("train")
        if isinstance(legacy_section, dict)
        else None
    )
    validation_dir = _resolve_config_dataset(val_raw, dataset_dir)
    train_dir = _resolve_config_dataset(train_raw, dataset_dir)
    tokenizer_label = _derive_tokenizer_label(validation_dir) if validation_dir is not None else ""
    return model_config, state_dict, tokenizer_label, validation_dir, train_dir, train_tokens


def load_model(
    model_path: Path,
    device: torch.device,
    *,
    checkpoint: Path | None = None,
    dataset_dir: Path = DATASET_DIR,
) -> LoadedScalingModel:
    resolved_model = Path(model_path).expanduser().resolve()
    if resolved_model.is_dir():
        checkpoint_path = find_checkpoint(resolved_model, checkpoint)
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("checkpoint must contain a dictionary")
        if "trainer_state" in payload:
            config_text = payload.get("config_toml")
            if not isinstance(config_text, str):
                raise ValueError("checkpoint is missing its TOML configuration")
        else:
            config_path = resolved_model / "config.toml"
            if not config_path.is_file():
                raise FileNotFoundError(
                    f"model config not found: {config_path}; run migrate_checkpoint_config.py first"
                )
            config_text = config_path.read_text(encoding="utf-8")
        (
            model_config,
            state_dict,
            tokenizer_label,
            validation_dir,
            train_dir,
            train_tokens,
        ) = _load_from_current_payload(payload, config_text=config_text, dataset_dir=dataset_dir)
    elif resolved_model.is_file():
        if checkpoint is not None:
            raise ValueError("--checkpoint is only valid when --model is a run directory")
        payload = torch.load(resolved_model, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("checkpoint must contain a dictionary")
        if "trainer_state" in payload and isinstance(payload.get("config_toml"), str):
            (
                model_config,
                state_dict,
                tokenizer_label,
                validation_dir,
                train_dir,
                train_tokens,
            ) = _load_from_current_payload(
                payload,
                config_text=payload["config_toml"],
                dataset_dir=dataset_dir,
            )
        else:
            hyperparameters = payload.get("hyperparameters")
            if not isinstance(hyperparameters, dict):
                raise ValueError("checkpoint does not contain a hyperparameters mapping")
            state_dict = payload.get("model_state_dict")
            if not isinstance(state_dict, dict):
                raise ValueError("checkpoint does not contain a model_state_dict")
            model_config = legacy_model_config(hyperparameters, state_dict)
            raw_prefix = hyperparameters.get("DATASET_PREFIX")
            dataset_prefix = "" if raw_prefix is None else _validate_legacy_name(str(raw_prefix), "DATASET_PREFIX")
            val_name = f"validation_{dataset_prefix}" if dataset_prefix else "validation"
            validation_dir = _resolve_dataset_child(dataset_dir, val_name)
            train_dir = None
            raw_variant = hyperparameters.get("DATASET_VARIANT")
            if raw_variant is not None:
                dataset_variant = _validate_legacy_name(str(raw_variant), "DATASET_VARIANT")
                train_name = (
                    f"train_{dataset_prefix}_{dataset_variant}"
                    if dataset_prefix
                    else f"train_{dataset_variant}"
                )
                train_dir = _resolve_dataset_child(dataset_dir, train_name)
            tokenizer_label = dataset_prefix
            train_tokens = None
    elif not resolved_model.exists():
        raise FileNotFoundError(f"model path not found: {resolved_model}")
    else:
        raise ValueError(f"unsupported model path: {resolved_model}")

    del payload
    model = DecoderTransformer(model_config)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return LoadedScalingModel(
        model=model,
        model_config=model_config,
        tokenizer_label=tokenizer_label,
        validation_dir=validation_dir,
        train_dir=train_dir,
        train_tokens=train_tokens,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved run or legacy checkpoint on validation and append scaling metrics"
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to saved run directory or legacy .pt checkpoint",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional checkpoint inside --model directory",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        help="Optional validation dataset directory (overrides config/legacy default)",
    )
    parser.add_argument(
        "--tokenizer",
        help="Optional tokenizer label written to the scaling CSV",
    )
    parser.add_argument(
        "--train-tokens",
        type=int,
        help="Optional training token count overriding checkpoint/metadata lookup",
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to output csv")
    parser.add_argument(
        "--include-flops",
        action="store_true",
        help="Also record total_parameters and exact flops_per_token columns",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.train_tokens is not None and args.train_tokens <= 0:
        raise ValueError("--train-tokens must be positive")
    csv_path = args.csv
    fieldnames = _resolve_csv_fields(csv_path, include_flops=args.include_flops)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    loaded = load_model(
        args.model,
        device,
        checkpoint=args.checkpoint,
        dataset_dir=DATASET_DIR,
    )

    if args.dataset is not None:
        raw_dataset = args.dataset.expanduser()
        if raw_dataset.is_absolute() or raw_dataset.exists():
            validation_dir = raw_dataset
        else:
            validation_dir = _resolve_dataset_child(DATASET_DIR, str(raw_dataset))
    else:
        validation_dir = loaded.validation_dir

    if validation_dir is None:
        raise ValueError("unable to determine validation dataset; pass --dataset")

    if args.train_tokens is not None:
        train_size = args.train_tokens
    elif loaded.train_tokens is not None:
        train_size = loaded.train_tokens
    elif loaded.train_dir is not None:
        metadata_path = loaded.train_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"training dataset metadata not found: {metadata_path}")
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        raw_count = metadata.get("token_count")
        if type(raw_count) is not int or raw_count <= 0:
            raise ValueError(f"invalid token_count in {metadata_path}")
        train_size = raw_count
    else:
        raise ValueError(
            "unable to determine train_tokens; pass --train-tokens or use a full checkpoint"
        )

    if args.tokenizer is not None:
        tokenizer_label = args.tokenizer
    elif args.dataset is not None:
        tokenizer_label = _derive_tokenizer_label(validation_dir)
    else:
        tokenizer_label = loaded.tokenizer_label

    validation_dataset = TokenBlockDataset(validation_dir, loaded.model_config.seq_len)
    dataset_vocab_size = validation_dataset.metadata.get("tokenizer", {}).get("vocab_size")
    if (
        dataset_vocab_size is not None
        and int(dataset_vocab_size) != loaded.model_config.vocab_size
    ):
        raise ValueError(
            f"dataset vocabulary size {dataset_vocab_size} does not match "
            f"model vocabulary size {loaded.model_config.vocab_size}"
        )

    validation_loader = build_loader(validation_dataset, shuffle=False)
    val_loss = validation_loss(
        loaded.model,
        validation_loader,
        device,
    )

    print(f"Final validation loss: {val_loss}")

    total_trainable = sum(p.numel() for p in loaded.model.parameters() if p.requires_grad)
    embedding_parameters = loaded.model.embeddings.weight.numel()
    scaling_parameters = total_trainable - embedding_parameters

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _resolve_csv_fields(csv_path, include_flops=len(fieldnames) == len(EVALUATION_RESULT_FIELDS_EXTENDED))
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    row_data: dict[str, object] = {
        "tokenizer": tokenizer_label,
        "parameters": scaling_parameters,
        "train_tokens": train_size,
        "validation_loss": val_loss,
    }
    if fieldnames == EVALUATION_RESULT_FIELDS_EXTENDED:
        row_data["total_parameters"] = total_trainable
        row_data["flops_per_token"] = exact_flops_per_token(loaded.model_config)
    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        if write_header:
            writer.writeheader()
        writer.writerow(row_data)


if __name__ == "__main__":
    main()
