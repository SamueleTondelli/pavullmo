"""Tokenize SFT conversation JSONL splits into sharded binary artifacts."""

from __future__ import annotations

import argparse
from array import array
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Sequence

from loguru import logger
import sentencepiece as spm


ROLES = ("system", "user", "assistant")
SPLITS = ("train", "validation", "test")
DEFAULT_SHARD_TOKENS = 50_000_000
UINT16_MAX = 65_535

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "src" / "post-training" / "dataset" / "splits"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "datasets" / "tokenized"

_SPLIT_FILE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "train": ("train.jsonl",),
    "validation": ("validation.jsonl", "val.jsonl"),
    "test": ("test.jsonl",),
}


class _ContextLengthExceededError(ValueError):
    """Raised when a tokenized SFT conversation exceeds context_length."""


def _resolve_split_file(dataset_dir: Path, split_name: str) -> Path:
    """Locate the JSONL file for a split (supporting validation.jsonl or val.jsonl)."""
    candidates = _SPLIT_FILE_CANDIDATES.get(split_name, (f"{split_name}.jsonl",))
    for filename in candidates:
        candidate = dataset_dir / filename
        if candidate.is_file():
            return candidate
    expected = ", ".join(candidates)
    raise FileNotFoundError(f"SFT {split_name} split file not found in {dataset_dir} (expected: {expected})")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_messages(example_id: str, messages: list[object]) -> None:
    """Validate SFT message roles, ordering, and non-empty contents."""
    previous_role: str | None = None
    assistant_count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"{example_id!r} message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if role not in ROLES:
            raise ValueError(f"{example_id!r} message {index} has invalid role {role!r}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{example_id!r} message {index} has empty content")
        if role == "system" and index != 0:
            raise ValueError(f"{example_id!r} system message must be first")
        if role == "user" and previous_role not in {None, "system", "assistant"}:
            raise ValueError(f"{example_id!r} has consecutive user messages")
        if role == "assistant" and previous_role != "user":
            raise ValueError(f"{example_id!r} assistant message must follow a user message")
        assistant_count += int(role == "assistant")
        previous_role = role
    if previous_role != "assistant" or assistant_count == 0:
        raise ValueError(f"{example_id!r} must end with an assistant response")


def validate_sft_tokenizer(tokenizer: spm.SentencePieceProcessor) -> dict[str, int]:
    """Verify required special tokens and uint16-compatible vocabulary size."""
    vocab_size = tokenizer.vocab_size()
    if vocab_size <= 0 or vocab_size > UINT16_MAX + 1:
        raise ValueError(
            f"tokenizer vocabulary size {vocab_size} must be in [1, {UINT16_MAX + 1}] for uint16 storage"
        )
    expected_ids = {
        "unk": (tokenizer.unk_id(), 0),
        "bos": (tokenizer.bos_id(), 1),
        "eos": (tokenizer.eos_id(), 2),
        "pad": (tokenizer.pad_id(), 3),
    }
    for name, (actual, expected) in expected_ids.items():
        if actual != expected:
            raise ValueError(f"tokenizer {name}_id must be {expected}, got {actual}")
    special_ids = {name: actual for name, (actual, _) in expected_ids.items()}
    for role in ROLES:
        token_id = tokenizer.piece_to_id(f"<{role}>")
        if token_id < 0 or token_id == tokenizer.unk_id():
            raise ValueError(f"tokenizer does not define <{role}>")
        special_ids[role] = token_id
    return special_ids


def _encode_sft_example_with_info(
    example: dict[str, Any],
    tokenizer: spm.SentencePieceProcessor,
    context_length: int,
    *,
    fit_turns: bool = False,
) -> tuple[list[int], list[int], bool]:
    """Encode one validated SFT conversation, optionally truncating at complete turn boundaries."""
    if context_length <= 1:
        raise ValueError("context_length must be greater than 1")
    example_id = example.get("id")
    messages = example.get("messages")
    if not isinstance(example_id, str) or not example_id:
        raise ValueError("SFT example must have a non-empty string 'id'")
    if not isinstance(messages, list):
        raise ValueError(f"{example_id!r} must have a list 'messages'")
    validate_messages(example_id, messages)

    encoded_msgs: list[tuple[str, int, list[int]]] = []
    for message in messages:
        role = message["role"]
        content = message["content"].strip()
        role_id = tokenizer.piece_to_id(f"<{role}>")
        if role_id == tokenizer.unk_id():
            raise ValueError(f"tokenizer does not define <{role}>")
        content_ids = tokenizer.encode(f"\n{content}\n", out_type=int)
        encoded_msgs.append((role, role_id, content_ids))

    bos_id = tokenizer.bos_id()
    eos_id = tokenizer.eos_id()
    token_ids = [bos_id]
    loss_mask = [0]
    for role, role_id, content_ids in encoded_msgs:
        learn = 1 if role == "assistant" else 0
        token_ids.extend([role_id, *content_ids])
        loss_mask.extend([learn] * (1 + len(content_ids)))
    token_ids.append(eos_id)
    loss_mask.append(1)

    if len(token_ids) <= context_length:
        if sum(loss_mask[1:]) < 1:
            raise ValueError(f"{example_id!r} has no supervised assistant next-token targets")
        return token_ids, loss_mask, False

    if not fit_turns:
        raise _ContextLengthExceededError(
            f"{example_id!r} uses {len(token_ids)} tokens, exceeding context length {context_length}"
        )

    fit_tokens = [bos_id]
    fit_mask = [0]
    idx = 0
    if encoded_msgs and encoded_msgs[0][0] == "system":
        _, sys_rid, sys_cids = encoded_msgs[0]
        fit_tokens.extend([sys_rid, *sys_cids])
        fit_mask.extend([0] * (1 + len(sys_cids)))
        idx = 1

    fitted_turns = 0
    while idx + 1 < len(encoded_msgs):
        u_role, u_rid, u_cids = encoded_msgs[idx]
        a_role, a_rid, a_cids = encoded_msgs[idx + 1]
        if u_role != "user" or a_role != "assistant":
            raise ValueError(f"{example_id!r} has unexpected turn pairing {u_role!r}/{a_role!r}")
        pair_tokens = [u_rid, *u_cids, a_rid, *a_cids]
        pair_mask = [0] * (1 + len(u_cids)) + [1] * (1 + len(a_cids))
        if len(fit_tokens) + len(pair_tokens) + 1 <= context_length:
            fit_tokens.extend(pair_tokens)
            fit_mask.extend(pair_mask)
            fitted_turns += 1
            idx += 2
        else:
            break

    if fitted_turns == 0:
        raise _ContextLengthExceededError(
            f"{example_id!r} first turn exceeds context length {context_length}"
        )

    fit_tokens.append(eos_id)
    fit_mask.append(1)
    if sum(fit_mask[1:]) < 1:
        raise ValueError(f"{example_id!r} has no supervised assistant next-token targets")
    return fit_tokens, fit_mask, True


def encode_sft_example(
    example: dict[str, Any],
    tokenizer: spm.SentencePieceProcessor,
    context_length: int,
    *,
    fit_turns: bool = False,
) -> tuple[list[int], list[int]]:
    """Encode one validated SFT conversation into token IDs and assistant loss mask."""
    token_ids, loss_mask, _ = _encode_sft_example_with_info(
        example, tokenizer, context_length, fit_turns=fit_turns
    )
    return token_ids, loss_mask


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write bytes via a same-directory temporary file and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.chmod(temporary, 0o644)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


class _ShardedSFTWriter:
    """Write paired uint16 token shards and uint8 loss-mask shards atomically."""

    def __init__(self, split_dir: Path, shard_tokens: int) -> None:
        if shard_tokens <= 0:
            raise ValueError("shard_tokens must be positive")
        self.split_dir = split_dir
        self.shard_tokens = shard_tokens
        self.token_shards: list[dict[str, Any]] = []
        self.mask_shards: list[dict[str, Any]] = []
        self._shard_index = 0
        self._tokens = array("H")
        self._mask = array("B")
        self.total_tokens = 0

    def _flush_shard(self) -> None:
        if not self._tokens:
            return
        if sys.byteorder != "little":
            self._tokens.byteswap()
        token_bytes = self._tokens.tobytes()
        mask_bytes = self._mask.tobytes()
        count = len(self._tokens)

        token_name = f"tokens-{self._shard_index:05d}.bin"
        mask_name = f"loss_mask-{self._shard_index:05d}.bin"
        _atomic_write_bytes(self.split_dir / token_name, token_bytes)
        _atomic_write_bytes(self.split_dir / mask_name, mask_bytes)

        self.token_shards.append({
            "file": token_name,
            "tokens": count,
            "bytes": len(token_bytes),
            "sha256": hashlib.sha256(token_bytes).hexdigest(),
        })
        self.mask_shards.append({
            "file": mask_name,
            "tokens": count,
            "bytes": len(mask_bytes),
            "sha256": hashlib.sha256(mask_bytes).hexdigest(),
        })
        self._shard_index += 1
        self._tokens = array("H")
        self._mask = array("B")

    def write(self, token_ids: list[int], loss_mask: list[int]) -> None:
        if len(token_ids) != len(loss_mask):
            raise ValueError("token_ids and loss_mask lengths must match")
        offset = 0
        total = len(token_ids)
        while offset < total:
            remaining = self.shard_tokens - len(self._tokens)
            take = min(remaining, total - offset)
            self._tokens.extend(token_ids[offset : offset + take])
            self._mask.extend(loss_mask[offset : offset + take])
            self.total_tokens += take
            offset += take
            if len(self._tokens) == self.shard_tokens:
                self._flush_shard()

    def finish(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        self._flush_shard()
        return self.token_shards, self.mask_shards, self.total_tokens


def write_sft_split(
    split_name: str,
    jsonl_path: Path,
    output_dir: Path,
    tokenizer: spm.SentencePieceProcessor,
    *,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    special_token_ids: dict[str, int],
    context_length: int,
    shard_tokens: int = DEFAULT_SHARD_TOKENS,
    skip_overlong: bool = False,
    fit_turns: bool = False,
) -> dict[str, Any]:
    """Tokenize one JSONL split and write binary shards, offsets, and metadata."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"SFT split file not found: {jsonl_path}")

    split_dir = output_dir / split_name
    split_dir.mkdir(parents=True, exist_ok=True)
    writer = _ShardedSFTWriter(split_dir, shard_tokens)
    offsets = array("Q", [0])
    example_count = 0
    assistant_target_count = 0
    skipped_overlong = 0
    truncated_to_fit_turns = 0
    min_tokens: int | None = None
    max_tokens = 0

    with jsonl_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on {jsonl_path}:{line_number}: {error}") from error
            if not isinstance(example, dict):
                raise ValueError(f"{jsonl_path}:{line_number} must contain a JSON object")
            try:
                token_ids, loss_mask, was_truncated = _encode_sft_example_with_info(
                    example, tokenizer, context_length, fit_turns=fit_turns
                )
            except _ContextLengthExceededError:
                if not skip_overlong:
                    raise
                skipped_overlong += 1
                continue
            if was_truncated:
                truncated_to_fit_turns += 1
            writer.write(token_ids, loss_mask)
            length = len(token_ids)
            offsets.append(offsets[-1] + length)
            example_count += 1
            assistant_target_count += sum(loss_mask[1:])
            min_tokens = length if min_tokens is None else min(min_tokens, length)
            max_tokens = max(max_tokens, length)

    if example_count == 0:
        raise ValueError(f"SFT split contains no examples: {jsonl_path}")

    token_shards, mask_shards, total_tokens = writer.finish()
    if sys.byteorder != "little":
        offsets.byteswap()
    offsets_bytes = offsets.tobytes()
    _atomic_write_bytes(split_dir / "offsets.bin", offsets_bytes)

    metadata: dict[str, Any] = {
        "format_version": 1,
        "dataset_kind": "sft",
        "split": split_name,
        "storage": {
            "dtype": "uint16",
            "mask_dtype": "uint8",
            "offsets_dtype": "uint64",
            "endianness": "little",
            "layout": "indexed_sft_stream",
            "shard_token_limit": shard_tokens,
        },
        "token_count": total_tokens,
        "example_count": example_count,
        "assistant_target_count": assistant_target_count,
        "min_tokens": min_tokens,
        "max_tokens": max_tokens,
        "context_length": context_length,
        "tokenizer": {
            "file": str(tokenizer_path.resolve()),
            "sha256": tokenizer_sha256,
            "vocab_size": tokenizer.vocab_size(),
            "special_token_ids": special_token_ids,
        },
        "shards": token_shards,
        "mask_shards": mask_shards,
        "offsets": {
            "file": "offsets.bin",
            "count": example_count + 1,
            "bytes": len(offsets_bytes),
            "sha256": hashlib.sha256(offsets_bytes).hexdigest(),
        },
        "source": {
            "file": str(jsonl_path.resolve()),
            "sha256": sha256_file(jsonl_path),
        },
    }
    if fit_turns:
        metadata["fit_turns"] = True
    if truncated_to_fit_turns:
        metadata["truncated_to_fit_turns"] = truncated_to_fit_turns
        logger.info(
            "Truncated {} multi-turn examples at complete turn boundaries to fit {} tokens in SFT split '{}'",
            truncated_to_fit_turns,
            context_length,
            split_name,
        )
    if skipped_overlong:
        metadata["skipped_overlong"] = skipped_overlong
        logger.warning(
            "Skipped {} overlong examples (> {} tokens) in SFT split '{}'",
            skipped_overlong,
            context_length,
            split_name,
        )
    _atomic_write_text(
        split_dir / "metadata.json",
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
    )
    active_shards = {entry["file"] for entry in token_shards} | {
        entry["file"] for entry in mask_shards
    }
    for pattern in ("tokens-*.bin", "loss_mask-*.bin"):
        for candidate in split_dir.glob(pattern):
            if candidate.name not in active_shards:
                candidate.unlink()
    logger.info(
        "Tokenized SFT split '{}' -> {} ({:,} examples, {:,} tokens, {:,} assistant targets)",
        split_name,
        split_dir,
        example_count,
        total_tokens,
        assistant_target_count,
    )
    return metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        "--splits-dir",
        dest="dataset_dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help=(
            "directory containing train/validation(or val)/test JSONL files "
            f"(default: {DEFAULT_SPLITS_DIR})"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"destination directory for tokenized split folders (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="path to SentencePiece tokenizer.model",
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=1024,
        help="maximum total tokens per example (default: 1024)",
    )
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=DEFAULT_SHARD_TOKENS,
        help=f"maximum tokens per binary shard (default: {DEFAULT_SHARD_TOKENS:,})",
    )
    parser.add_argument(
        "--strict-metadata",
        action="store_true",
        help="require tokenizer SHA-256 to match dataset-dir/metadata.json when present",
    )
    parser.add_argument(
        "--skip-overlong",
        action="store_true",
        help="skip examples exceeding --context-length instead of failing",
    )
    parser.add_argument(
        "--fit-turns",
        action="store_true",
        help=(
            "truncate multi-turn conversations at complete (user, assistant) turn "
            "boundaries so as many turns as possible fit within --context-length"
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        raise NotADirectoryError(f"SFT dataset directory not found: {dataset_dir}")
    output_dir = args.output_dir.expanduser().resolve()
    tokenizer_path = args.tokenizer.expanduser().resolve()
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"tokenizer not found: {tokenizer_path}")

    tokenizer = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    special_ids = validate_sft_tokenizer(tokenizer)
    tok_sha256 = sha256_file(tokenizer_path)

    splits_meta_path = dataset_dir / "metadata.json"
    if splits_meta_path.is_file():
        splits_meta = json.loads(splits_meta_path.read_text(encoding="utf-8"))
        expected_tok_sha = splits_meta.get("tokenizer_sha256")
        if expected_tok_sha and expected_tok_sha != tok_sha256:
            message = (
                f"tokenizer SHA-256 {tok_sha256} differs from {splits_meta_path} "
                f"({expected_tok_sha})"
            )
            if args.strict_metadata:
                raise ValueError(message)
            logger.warning(message)

    summary: dict[str, Any] = {}
    for split_name in SPLITS:
        summary[split_name] = write_sft_split(
            split_name,
            _resolve_split_file(dataset_dir, split_name),
            output_dir,
            tokenizer,
            tokenizer_path=tokenizer_path,
            tokenizer_sha256=tok_sha256,
            special_token_ids=special_ids,
            context_length=args.context_length,
            shard_tokens=args.shard_tokens,
            skip_overlong=args.skip_overlong,
            fit_turns=args.fit_turns,
        )
    top_metadata: dict[str, Any] = {
        "format_version": 1,
        "dataset_kind": "sft_collection",
        "context_length": args.context_length,
        "tokenizer": {
            "file": str(tokenizer_path),
            "sha256": tok_sha256,
            "vocab_size": tokenizer.vocab_size(),
            "special_token_ids": special_ids,
        },
        "splits": {
            name: {
                "examples": meta["example_count"],
                "tokens": meta["token_count"],
                "assistant_targets": meta["assistant_target_count"],
                "min_tokens": meta["min_tokens"],
                "max_tokens": meta["max_tokens"],
            }
            for name, meta in summary.items()
        },
    }
    if args.fit_turns:
        top_metadata["fit_turns"] = True
    _atomic_write_text(
        output_dir / "metadata.json",
        json.dumps(
            top_metadata,
            indent=2,
            sort_keys=True,
        ) + "\n",
    )


if __name__ == "__main__":
    main()
