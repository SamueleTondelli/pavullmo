"""Create a Modal Volume and upload the pre-tokenized datasets once.

Run this script locally after ``src/dataset/build_dataset.py`` has finished:

    uv run --extra cloud python src/dataset/create_modal_volume.py

The Volume root mirrors ``artifacts/datasets`` so it can later be mounted directly at
the training script's ``DATASET_DIR``. Existing remote files are not
overwritten unless ``--force`` is passed explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence


DEFAULT_VOLUME_NAME = "pavullmo-datasets"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "datasets"
REMOTE_DATASET_DIR = "/"
EXPECTED_ARTIFACTS = (
    "train_web",
    "train_balanced",
    "train_knowledge",
    "validation",
    "test",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a named Modal Volume if needed and upload the local "
            "pre-tokenized dataset artifacts to its root."
        )
    )
    parser.add_argument(
        "--volume-name",
        default=DEFAULT_VOLUME_NAME,
        help=f"Modal Volume name (default: {DEFAULT_VOLUME_NAME})",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DEFAULT_DATASET_DIR,
        help=f"local artifact directory (default: {DEFAULT_DATASET_DIR})",
    )
    parser.add_argument(
        "--environment",
        help=(
            "Modal environment name; by default Modal uses MODAL_ENVIRONMENT, "
            "the active profile, or the workspace default"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite remote files that already exist",
    )
    return parser.parse_args(argv)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_artifact(artifact_dir: Path) -> tuple[int, int]:
    """Validate one artifact and return its token and byte counts."""

    if artifact_dir.is_symlink():
        raise ValueError(f"artifact directory cannot be a symlink: {artifact_dir}")
    metadata_path = artifact_dir / "metadata.json"
    if metadata_path.is_symlink():
        raise ValueError(f"artifact metadata cannot be a symlink: {metadata_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"artifact metadata not found: {metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {metadata_path}: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError(f"metadata must be a JSON object in {metadata_path}")

    storage = metadata.get("storage")
    if (
        not isinstance(storage, dict)
        or storage.get("dtype") != "uint16"
        or storage.get("endianness") != "little"
        or storage.get("layout") != "flat_token_stream"
    ):
        raise ValueError(f"unsupported or missing storage metadata in {metadata_path}")

    token_count = metadata.get("token_count")
    if not isinstance(token_count, int) or isinstance(token_count, bool):
        raise ValueError(f"invalid token_count in {metadata_path}")
    if token_count <= 0:
        raise ValueError(f"token_count must be positive in {metadata_path}")

    shards = metadata.get("shards")
    if not isinstance(shards, list) or not shards:
        raise ValueError(f"missing shard list in {metadata_path}")

    declared_shards: set[str] = set()
    total_bytes = 0
    total_shard_tokens = 0
    for shard in shards:
        if not isinstance(shard, dict):
            raise ValueError(f"invalid shard entry in {metadata_path}")

        filename = shard.get("file")
        byte_count = shard.get("bytes")
        shard_tokens = shard.get("tokens")
        expected_sha256 = shard.get("sha256")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or filename in (".", "..", "metadata.json")
        ):
            raise ValueError(f"invalid shard filename in {metadata_path}: {filename!r}")
        if filename in declared_shards:
            raise ValueError(f"duplicate shard {filename!r} in {metadata_path}")
        if (
            not isinstance(byte_count, int)
            or isinstance(byte_count, bool)
            or byte_count <= 0
            or byte_count % 2 != 0
        ):
            raise ValueError(f"invalid byte count for {filename!r} in {metadata_path}")
        if (
            not isinstance(shard_tokens, int)
            or isinstance(shard_tokens, bool)
            or shard_tokens <= 0
            or byte_count != shard_tokens * 2
        ):
            raise ValueError(f"invalid token count for {filename!r} in {metadata_path}")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or not all(c in "0123456789abcdefABCDEF" for c in expected_sha256)
        ):
            raise ValueError(f"invalid shard sha256 for {filename!r} in {metadata_path}")

        shard_path = artifact_dir / filename
        if shard_path.is_symlink():
            raise ValueError(f"dataset shard cannot be a symlink: {shard_path}")
        if not shard_path.is_file():
            raise FileNotFoundError(f"dataset shard not found: {shard_path}")
        actual_bytes = shard_path.stat().st_size
        if actual_bytes != byte_count:
            raise ValueError(
                f"size mismatch for {shard_path}: metadata says {byte_count:,} "
                f"bytes, found {actual_bytes:,}"
            )
        actual_sha256 = _sha256_file(shard_path)
        if actual_sha256 != expected_sha256.lower():
            raise ValueError(
                f"checksum mismatch for {shard_path}: metadata says {expected_sha256.lower()}, "
                f"found {actual_sha256}"
            )

        declared_shards.add(filename)
        total_bytes += byte_count
        total_shard_tokens += shard_tokens

    entries = list(artifact_dir.iterdir())
    for child in entries:
        if child.is_symlink():
            raise ValueError(f"unexpected symlink in {artifact_dir}: {child.name}")
        if not child.is_file():
            raise ValueError(f"unexpected non-file entry in {artifact_dir}: {child.name}")
    actual_names = {child.name for child in entries}
    expected_names = {"metadata.json", *declared_shards}
    if actual_names != expected_names:
        missing = sorted(expected_names - actual_names)
        extra = sorted(actual_names - expected_names)
        raise ValueError(
            f"artifact inventory mismatch in {artifact_dir}: "
            f"missing={missing}, extra={extra}"
        )
    if total_shard_tokens != token_count or total_bytes != token_count * 2:
        raise ValueError(
            f"byte total mismatch in {metadata_path}: {token_count:,} uint16 "
            f"tokens require {token_count * 2:,} bytes across {token_count:,} shard tokens, "
            f"metadata lists {total_bytes:,} bytes and {total_shard_tokens:,} shard tokens"
        )

    return token_count, total_bytes


def validate_dataset_dir(dataset_dir: Path) -> tuple[int, int, int]:
    """Ensure all expected artifacts are complete before starting an upload."""

    if dataset_dir.is_symlink():
        raise ValueError(f"dataset directory cannot be a symlink: {dataset_dir}")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"dataset directory not found: {dataset_dir}; run "
            "src/dataset/build_dataset.py first"
        )

    total_tokens = 0
    total_bytes = 0
    total_files = 0
    for artifact_name in EXPECTED_ARTIFACTS:
        artifact_dir = dataset_dir / artifact_name
        if artifact_dir.is_symlink():
            raise ValueError(f"artifact directory cannot be a symlink: {artifact_dir}")
        if not artifact_dir.is_dir():
            raise FileNotFoundError(f"dataset artifact not found: {artifact_dir}")
        token_count, byte_count = validate_artifact(artifact_dir)
        total_tokens += token_count
        total_bytes += byte_count
        total_files += sum(1 for _ in artifact_dir.iterdir())

    return total_tokens, total_bytes, total_files


def upload_dataset(
    dataset_dir: Path,
    volume_name: str,
    environment: str | None,
    force: bool,
) -> None:
    try:
        import modal
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Modal is not installed; run this command with `uv run --extra cloud`"
        ) from error

    volume = modal.Volume.from_name(
        volume_name,
        environment_name=environment,
        create_if_missing=True,
    )
    with volume.batch_upload(force=force) as upload:
        for artifact_name in EXPECTED_ARTIFACTS:
            upload.put_directory(dataset_dir / artifact_name, f"/{artifact_name}")


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if not args.volume_name.strip():
        raise ValueError("--volume-name cannot be empty")

    dataset_dir = args.dataset_dir.expanduser().resolve()
    total_tokens, total_bytes, total_files = validate_dataset_dir(dataset_dir)
    print(
        f"Validated {total_files} files in {dataset_dir}: "
        f"{total_tokens:,} tokens, {total_bytes / (1024**3):.2f} GiB"
    )
    print(
        f"Uploading to Modal Volume {args.volume_name!r} at "
        f"{REMOTE_DATASET_DIR}..."
    )
    upload_dataset(
        dataset_dir=dataset_dir,
        volume_name=args.volume_name,
        environment=args.environment,
        force=args.force,
    )
    print(f"Modal Volume {args.volume_name!r} is ready")


if __name__ == "__main__":
    main()
