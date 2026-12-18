"""Memory-mapped SFT datasets, collator, and DDP-sharded data loaders."""

from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path
from typing import Any

import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset

from config import ConfigSFT

from .data import EpochBatchSampler, ValidationBatchSampler, _loader_options


def _validate_artifact_child(artifact_dir: Path, artifact_root: Path, filename: Any, label: str) -> Path:
    if (
        not isinstance(filename, str)
        or not filename
        or filename in {".", ".."}
        or Path(filename).name != filename
        or "/" in filename
        or "\\" in filename
    ):
        raise ValueError(f"invalid {label} filename: {filename!r}")
    path = artifact_dir / filename
    if path.is_symlink():
        raise ValueError(f"refusing symlink {label}: {path}")
    if path.resolve().parent != artifact_root:
        raise ValueError(f"{label} escapes artifact directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _validate_shards(
    artifact_dir: Path,
    artifact_root: Path,
    entries: Any,
    *,
    itemsize: int,
    label: str,
) -> tuple[list[Path], list[int], list[int], int]:
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"SFT metadata must contain at least one {label}")
    paths: list[Path] = []
    counts: list[int] = []
    ends: list[int] = []
    total = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid {label} entry in SFT metadata")
        path = _validate_artifact_child(artifact_dir, artifact_root, entry.get("file"), label)
        raw_tokens = entry.get("tokens")
        if isinstance(raw_tokens, bool) or not isinstance(raw_tokens, int) or raw_tokens <= 0:
            raise ValueError(f"invalid {label} token count for {path}: {raw_tokens!r}")
        expected_bytes = raw_tokens * itemsize
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"{path} has {actual_bytes} bytes, expected {expected_bytes}")
        paths.append(path)
        counts.append(raw_tokens)
        total += raw_tokens
        ends.append(total)
    return paths, counts, ends, total


class SFTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped SFT conversations returning (input_ids, labels) tensors."""

    def __init__(
        self,
        artifact_dir: Path,
        sequence_length: int,
        *,
        mask_prompt_tokens: bool = True,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if sys.byteorder != "little":
            raise RuntimeError("SFT binary dataset loading currently requires a little-endian host")
        if artifact_dir.is_symlink():
            raise ValueError(f"refusing symlink artifact directory: {artifact_dir}")
        metadata_path = artifact_dir / "metadata.json"
        if metadata_path.is_symlink():
            raise ValueError(f"refusing symlink artifact metadata: {metadata_path}")
        if not metadata_path.is_file():
            raise FileNotFoundError(f"dataset metadata not found: {metadata_path}")

        with metadata_path.open(encoding="utf-8") as file:
            self.metadata: dict[str, Any] = json.load(file)

        if self.metadata.get("dataset_kind") != "sft":
            raise ValueError(f"unsupported dataset_kind: {self.metadata.get('dataset_kind')!r}")
        if self.metadata.get("format_version") != 1:
            raise ValueError(f"unsupported SFT format_version: {self.metadata.get('format_version')!r}")

        storage = self.metadata.get("storage", {})
        if storage.get("dtype") != "uint16":
            raise ValueError(f"unsupported token dtype: {storage.get('dtype')!r}")
        if storage.get("mask_dtype") != "uint8":
            raise ValueError(f"unsupported mask dtype: {storage.get('mask_dtype')!r}")
        if storage.get("offsets_dtype") != "uint64":
            raise ValueError(f"unsupported offsets dtype: {storage.get('offsets_dtype')!r}")
        if storage.get("endianness") != "little":
            raise ValueError(f"unsupported dataset endianness: {storage.get('endianness')!r}")
        if storage.get("layout") != "indexed_sft_stream":
            raise ValueError(f"unsupported SFT dataset layout: {storage.get('layout')!r}")

        artifact_root = artifact_dir.resolve()
        self.sequence_length = sequence_length
        self.mask_prompt_tokens = mask_prompt_tokens

        self.shard_paths, self.shard_token_counts, self.shard_ends, total_tokens = _validate_shards(
            artifact_dir,
            artifact_root,
            self.metadata.get("shards"),
            itemsize=torch.uint16.itemsize,
            label="token shard",
        )
        self.mask_shard_paths, mask_counts, _, mask_total = _validate_shards(
            artifact_dir,
            artifact_root,
            self.metadata.get("mask_shards"),
            itemsize=torch.uint8.itemsize,
            label="mask shard",
        )
        if mask_counts != self.shard_token_counts or mask_total != total_tokens:
            raise ValueError("SFT token shards and loss-mask shards do not align")

        metadata_token_count = self.metadata.get("token_count")
        if isinstance(metadata_token_count, bool) or not isinstance(metadata_token_count, int):
            raise ValueError("SFT metadata missing integer token_count")
        if total_tokens != metadata_token_count or total_tokens <= 1:
            raise ValueError(f"SFT shard tokens ({total_tokens}) do not match metadata ({metadata_token_count})")
        if total_tokens >= 2**63:
            raise ValueError("SFT dataset exceeds int64 offset range")

        example_count = self.metadata.get("example_count")
        if isinstance(example_count, bool) or not isinstance(example_count, int) or example_count <= 0:
            raise ValueError(f"invalid SFT example_count: {example_count!r}")
        self.example_count = example_count
        self.total_tokens = total_tokens

        offsets_info = self.metadata.get("offsets", {})
        if not isinstance(offsets_info, dict):
            raise ValueError("SFT metadata missing offsets section")
        self.offsets_path = _validate_artifact_child(
            artifact_dir, artifact_root, offsets_info.get("file"), "offsets file"
        )
        expected_offset_bytes = (example_count + 1) * torch.int64.itemsize
        if self.offsets_path.stat().st_size != expected_offset_bytes:
            raise ValueError(
                f"{self.offsets_path} has {self.offsets_path.stat().st_size} bytes, "
                f"expected {expected_offset_bytes}"
            )

        max_tokens = self.metadata.get("max_tokens")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 2:
            raise ValueError(f"invalid SFT max_tokens: {max_tokens!r}")
        if max_tokens - 1 > sequence_length:
            raise ValueError(
                f"SFT example length {max_tokens - 1} exceeds model.seq_len {sequence_length}"
            )

        tokenizer_meta = self.metadata.get("tokenizer", {})
        vocab_size = tokenizer_meta.get("vocab_size")
        special_ids = tokenizer_meta.get("special_token_ids", {})
        pad_id = special_ids.get("pad") if isinstance(special_ids, dict) else None
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or isinstance(pad_id, bool)
            or not isinstance(pad_id, int)
            or not 0 <= pad_id < vocab_size
        ):
            raise ValueError("SFT metadata does not define a valid pad token ID")
        self.pad_id = pad_id

        # Validate offset bounds eagerly on CPU without mapping token shards yet.
        offsets_view = torch.from_file(
            str(self.offsets_path),
            shared=False,
            size=self.example_count + 1,
            dtype=torch.int64,
        )
        if int(offsets_view[0].item()) != 0 or int(offsets_view[-1].item()) != self.total_tokens:
            raise ValueError("SFT offsets.bin bounds do not match token_count")
        deltas = offsets_view[1:] - offsets_view[:-1]
        if bool((deltas < 2).any().item()) or int(deltas.max().item()) - 1 > sequence_length:
            raise ValueError("SFT offsets.bin contains invalid example lengths")

        self._mapped_shards: dict[int, torch.Tensor] = {}
        self._mapped_mask_shards: dict[int, torch.Tensor] = {}
        self._mapped_offsets: torch.Tensor | None = None

    def __len__(self) -> int:
        return self.example_count

    def _offsets(self) -> torch.Tensor:
        if self._mapped_offsets is None:
            self._mapped_offsets = torch.from_file(
                str(self.offsets_path),
                shared=False,
                size=self.example_count + 1,
                dtype=torch.int64,
            )
        return self._mapped_offsets

    def _mapped_token_shard(self, index: int) -> torch.Tensor:
        shard = self._mapped_shards.get(index)
        if shard is None:
            shard = torch.from_file(
                str(self.shard_paths[index]),
                shared=False,
                size=self.shard_token_counts[index],
                dtype=torch.uint16,
            )
            self._mapped_shards[index] = shard
        return shard

    def _mapped_mask_shard(self, index: int) -> torch.Tensor:
        shard = self._mapped_mask_shards.get(index)
        if shard is None:
            shard = torch.from_file(
                str(self.mask_shard_paths[index]),
                shared=False,
                size=self.shard_token_counts[index],
                dtype=torch.uint8,
            )
            self._mapped_mask_shards[index] = shard
        return shard

    def _read_span(
        self,
        start: int,
        length: int,
        shard_getter: Any,
    ) -> torch.Tensor:
        remaining = length
        cursor = start
        shard_index = bisect.bisect_right(self.shard_ends, cursor)
        pieces: list[torch.Tensor] = []
        while remaining:
            shard_start = 0 if shard_index == 0 else self.shard_ends[shard_index - 1]
            local_start = cursor - shard_start
            take = min(remaining, self.shard_token_counts[shard_index] - local_start)
            pieces.append(shard_getter(shard_index)[local_start : local_start + take])
            cursor += take
            remaining -= take
            shard_index += 1
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if index < 0:
            index += self.example_count
        if index < 0 or index >= self.example_count:
            raise IndexError(index)

        offsets = self._offsets()
        start = int(offsets[index].item())
        end = int(offsets[index + 1].item())
        length = end - start

        tokens = self._read_span(start, length, self._mapped_token_shard).to(torch.long)
        input_ids = tokens[:-1]
        targets = tokens[1:]
        if self.mask_prompt_tokens:
            mask = self._read_span(start, length, self._mapped_mask_shard).to(torch.bool)
            labels = torch.where(mask[1:], targets, -100)
        else:
            labels = targets
        return input_ids, labels


class SFTCollator:
    """Pad variable-length SFT examples to static sequence_length or batch max."""

    def __init__(
        self,
        *,
        pad_id: int,
        sequence_length: int,
        pad_to_max_length: bool = True,
        ignore_index: int = -100,
    ) -> None:
        self.pad_id = pad_id
        self.sequence_length = sequence_length
        self.pad_to_max_length = pad_to_max_length
        self.ignore_index = ignore_index

    def __call__(
        self, batch: list[tuple[torch.Tensor, torch.Tensor]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not batch:
            raise ValueError("SFT batch cannot be empty")
        max_len = max(inputs.numel() for inputs, _ in batch)
        if max_len > self.sequence_length:
            raise ValueError(
                f"SFT example length {max_len} exceeds configured seq_len {self.sequence_length}"
            )
        target_len = self.sequence_length if self.pad_to_max_length else max_len
        input_ids = torch.full((len(batch), target_len), self.pad_id, dtype=torch.long)
        labels = torch.full((len(batch), target_len), self.ignore_index, dtype=torch.long)
        for row, (inputs, targets) in enumerate(batch):
            length = inputs.numel()
            input_ids[row, :length] = inputs
            labels[row, :length] = targets
        return input_ids, labels


class SFTTrainDataLoader(DataLoader[tuple[torch.Tensor, torch.Tensor]]):
    """Shuffled full SFT batches with a reproducible consumed-batch cursor."""

    def __init__(
        self,
        dataset_path: str | Path,
        config: ConfigSFT,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        dataset = SFTDataset(
            Path(dataset_path).expanduser(),
            config.model.seq_len,
            mask_prompt_tokens=config.sft.mask_prompt_tokens,
        )
        if len(dataset) < config.training.batch_size * world_size * config.training.grad_accum_steps:
            raise ValueError("SFT training dataset is too small for one optimizer step")
        generator = torch.Generator().manual_seed(config.training.seed + rank)
        sampler = EpochBatchSampler(
            len(dataset),
            config.training.batch_size,
            config.training.seed,
            rank=rank,
            world_size=world_size,
        )
        collator = SFTCollator(
            pad_id=dataset.pad_id,
            sequence_length=config.model.seq_len,
            pad_to_max_length=config.sft.pad_to_max_length,
        )
        super().__init__(
            dataset,
            batch_sampler=sampler,
            collate_fn=collator,
            **_loader_options(config, generator),  # type: ignore[arg-type]
        )
        logger.info(
            "Loaded SFT training artifact {} ({:,} examples, {:,} tokens)",
            dataset_path,
            len(dataset),
            dataset.total_tokens,
        )

    def set_epoch(self, epoch: int, start_batch: int = 0) -> None:
        """Skip already consumed batches without reading or counting prefetch."""
        self.batch_sampler.set_epoch(epoch, start_batch)  # type: ignore[attr-defined]


class SFTEvalDataLoader(DataLoader[tuple[torch.Tensor, torch.Tensor]]):
    """Ordered SFT evaluation batches, including the final partial batch."""

    def __init__(
        self,
        dataset_path: str | Path,
        config: ConfigSFT,
        *,
        rank: int = 0,
        world_size: int = 1,
        split_name: str = "validation",
    ) -> None:
        dataset = SFTDataset(
            Path(dataset_path).expanduser(),
            config.model.seq_len,
            mask_prompt_tokens=config.sft.mask_prompt_tokens,
        )
        generator = torch.Generator().manual_seed(config.training.seed + rank)
        sampler = ValidationBatchSampler(
            len(dataset),
            config.training.batch_size,
            rank=rank,
            world_size=world_size,
        )
        collator = SFTCollator(
            pad_id=dataset.pad_id,
            sequence_length=config.model.seq_len,
            pad_to_max_length=False,
        )
        super().__init__(
            dataset,
            batch_sampler=sampler,
            collate_fn=collator,
            **_loader_options(config, generator),  # type: ignore[arg-type]
        )
        logger.info(
            "Loaded SFT {} artifact {} ({:,} examples, {:,} tokens)",
            split_name,
            dataset_path,
            len(dataset),
            dataset.total_tokens,
        )
