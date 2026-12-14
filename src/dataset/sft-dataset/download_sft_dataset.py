"""Download and inspect Hugging Face SFT datasets under ~/sft-datasets/."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from tqdm import tqdm

try:
    from src.dataset import download_hf_dataset
except ModuleNotFoundError:
    _dataset_dir = str(Path(__file__).resolve().parents[1])
    if _dataset_dir not in sys.path:
        sys.path.insert(0, _dataset_dir)
    import download_hf_dataset


DEFAULT_REPO_ID = "DeepMount00/due-chiacchiere"
DEFAULT_ROOT_DIR = Path("~/sft-datasets")
INSPECTION_FILENAME = "download_inspection.json"
FILTER_STATE_FILENAME = ".filtered_download_state.json"
FILTER_SUMMARY_FILENAME = "filter_download_summary.json"
IGNORED_METADATA_FILENAMES = frozenset(
    {
        "metadata.json",
        "download_inspection.json",
        "filter_download_summary.json",
        ".download_state.json",
        ".filtered_download_state.json",
    }
)


def resolve_output_dir(
    repo_id: str,
    root_dir: Path = DEFAULT_ROOT_DIR,
    output_dir: Path | None = None,
) -> Path:
    """Resolve destination directory: explicit --output-dir or <root-dir>/<repo_leaf>."""
    if output_dir is not None:
        return output_dir.expanduser().resolve()
    cleaned = repo_id.strip().rstrip("/")
    repo_leaf = cleaned.split("/")[-1] if cleaned else ""
    if not repo_leaf or repo_leaf in {".", ".."} or "\\" in repo_leaf:
        raise ValueError(f"Cannot derive safe directory name from repo_id: {repo_id!r}")
    return (root_dir.expanduser() / repo_leaf).resolve()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _has_hidden_segment(rel_path: Path) -> bool:
    return any(part.startswith(".") for part in rel_path.parts)


def _discover_data_files(output_dir: Path) -> list[Path]:
    candidates: list[Path] = []
    for path in sorted(output_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(output_dir)
        if _has_hidden_segment(rel):
            continue
        if path.name in IGNORED_METADATA_FILENAMES:
            continue
        name_lower = path.name.lower()
        if (
            name_lower.endswith(".parquet")
            or name_lower.endswith(".jsonl")
            or name_lower.endswith(".jsonl.gz")
            or name_lower.endswith(".json")
        ):
            candidates.append(path)
    return candidates


def _inspect_parquet(path: Path) -> tuple[int, dict[str, str]]:
    parquet_file = pq.ParquetFile(path)
    if parquet_file.metadata is None:
        raise ValueError(f"Missing Parquet footer metadata in {path}")
    schema = {field.name: str(field.type) for field in parquet_file.schema_arrow}
    return int(parquet_file.metadata.num_rows), schema


def _inspect_jsonl(path: Path) -> tuple[int, dict[str, str]]:
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    row_count = 0
    schema: dict[str, str] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row_count += 1
            if not schema:
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
                if isinstance(obj, dict):
                    schema = {str(k): type(v).__name__ for k, v in obj.items()}
                else:
                    schema = {"<root>": type(obj).__name__}
    return row_count, schema


def _inspect_json(path: Path) -> tuple[int | None, dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        schema: dict[str, str] = {}
        if data and isinstance(data[0], dict):
            schema = {str(k): type(v).__name__ for k, v in data[0].items()}
        elif data:
            schema = {"<root>": type(data[0]).__name__}
        return len(data), schema
    if isinstance(data, dict):
        return 1, {str(k): type(v).__name__ for k, v in data.items()}
    return None, {"<root>": type(data).__name__}


def inspect_downloaded_dataset(output_dir: Path) -> dict[str, Any]:
    """Validate downloaded SFT data files and write download_inspection.json."""
    resolved_dir = output_dir.expanduser().resolve()
    if not resolved_dir.is_dir():
        raise NotADirectoryError(f"Downloaded dataset directory not found: {resolved_dir}")

    data_files = _discover_data_files(resolved_dir)
    file_summaries: list[dict[str, Any]] = []
    merged_schema: dict[str, str] = {}
    total_rows = 0
    rows_known = True

    for path in data_files:
        rel_str = path.relative_to(resolved_dir).as_posix()
        name_lower = path.name.lower()
        size_bytes = path.stat().st_size
        if name_lower.endswith(".parquet"):
            fmt = "parquet"
            rows, schema = _inspect_parquet(path)
        elif name_lower.endswith(".jsonl") or name_lower.endswith(".jsonl.gz"):
            fmt = "jsonl"
            rows, schema = _inspect_jsonl(path)
        else:
            fmt = "json"
            rows, schema = _inspect_json(path)

        if rows is None:
            rows_known = False
        else:
            total_rows += rows
        for col, col_type in schema.items():
            merged_schema.setdefault(col, col_type)

        file_summaries.append(
            {
                "file": rel_str,
                "format": fmt,
                "bytes": size_bytes,
                "rows": rows,
                "schema": schema,
            }
        )

    summary: dict[str, Any] = {
        "output_dir": str(resolved_dir),
        "inspected_at": datetime.now(timezone.utc).isoformat(),
        "data_file_count": len(file_summaries),
        "total_rows": total_rows if rows_known else None,
        "schema": merged_schema,
        "files": file_summaries,
    }
    _atomic_write_json(resolved_dir / INSPECTION_FILENAME, summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def build_hf_download_namespace(
    args: argparse.Namespace,
    output_dir: Path,
) -> argparse.Namespace:
    """Build an argparse.Namespace compatible with download_hf_dataset.download_dataset."""
    return argparse.Namespace(
        repo_id=args.repo_id,
        output_dir=output_dir,
        revision=args.revision,
        token_file=args.token_file,
        allow_insecure_token_file=args.allow_insecure_token_file,
        cache_dir=args.cache_dir,
        chunks=None,
        include=list(args.include),
        exclude=list(args.exclude),
        limit_files=args.limit_files,
        workers=args.workers,
        max_retries=args.max_retries,
        min_free_gb=args.min_free_gb,
        max_total_gb=args.max_total_gb,
        require_finalized=False,
        verify_existing=args.verify_existing,
        skip_parquet_check=True,
        keep_hf_local_cache=args.keep_hf_local_cache,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
    )


def _has_row_filter(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "filter_column", None) or getattr(args, "non_null_column", None))


def _build_filter_spec(args: argparse.Namespace) -> dict[str, Any]:
    values = list(args.filter_value or [])
    if args.filter_ignore_case:
        norm_values = sorted({v.strip().casefold() for v in values})
    else:
        norm_values = list(values)
    return {
        "filter_column": args.filter_column,
        "filter_values": norm_values,
        "filter_ignore_case": bool(args.filter_ignore_case),
        "non_null_columns": list(args.non_null_column or []),
        "filter_combine": args.filter_combine,
    }


def _build_batch_mask(
    batch: pa.RecordBatch,
    *,
    filter_column: str | None,
    filter_values: Sequence[str],
    filter_ignore_case: bool,
    non_null_columns: Sequence[str],
    filter_combine: str,
) -> pa.Array:
    """Compute a non-null Arrow boolean mask array for one RecordBatch."""
    masks: list[pa.Array] = []
    if filter_column is not None:
        col = batch.column(filter_column)
        if pa.types.is_dictionary(col.type):
            col = pc.cast(col, col.type.value_type)
        if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
            col = pc.cast(col, pa.large_string())
        if filter_ignore_case:
            col = pc.utf8_lower(pc.utf8_trim_whitespace(col))
            target_values = [v.strip().lower() for v in filter_values]
        else:
            target_values = list(filter_values)
        value_set = pa.array(target_values, type=col.type)
        eq_mask = pc.is_in(col, value_set=value_set)
        masks.append(pc.fill_null(eq_mask, False))

    for col_name in non_null_columns:
        masks.append(pc.is_valid(batch.column(col_name)))

    if not masks:
        return pa.array([True] * batch.num_rows, type=pa.bool_())

    combined = masks[0]
    combiner = pc.and_kleene if filter_combine == "and" else pc.or_kleene
    for extra in masks[1:]:
        combined = combiner(combined, extra)
    return pc.fill_null(combined, False)


def _filter_parquet_shard(
    raw_path: Path,
    dest_path: Path,
    *,
    filter_column: str | None,
    filter_values: Sequence[str],
    filter_ignore_case: bool,
    non_null_columns: Sequence[str],
    filter_combine: str,
    batch_size: int = 8192,
) -> tuple[int, int]:
    """Stream-filter one Parquet shard atomically. Returns (scanned_rows, matched_rows)."""
    pf = pq.ParquetFile(raw_path)
    schema = pf.schema_arrow
    available = set(schema.names)

    required_cols: list[str] = []
    if filter_column is not None:
        required_cols.append(filter_column)
    required_cols.extend(non_null_columns)
    missing = [c for c in required_cols if c not in available]
    if missing:
        raise ValueError(
            f"Filter column(s) {missing} not found in {raw_path.name}; "
            f"available columns: {schema.names}"
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
        dir=str(dest_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    scanned_rows = 0
    matched_rows = 0
    writer: pq.ParquetWriter | None = None
    try:
        for batch in pf.iter_batches(batch_size=batch_size):
            scanned_rows += batch.num_rows
            if batch.num_rows == 0:
                continue
            mask = _build_batch_mask(
                batch,
                filter_column=filter_column,
                filter_values=filter_values,
                filter_ignore_case=filter_ignore_case,
                non_null_columns=non_null_columns,
                filter_combine=filter_combine,
            )
            filtered = batch.filter(mask)
            if filtered.num_rows > 0:
                if writer is None:
                    writer = pq.ParquetWriter(
                        str(tmp_path),
                        schema,
                        compression="zstd",
                    )
                writer.write_batch(filtered)
                matched_rows += filtered.num_rows

        if writer is not None:
            writer.close()
            writer = None
            with tmp_path.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest_path)
        else:
            tmp_path.unlink(missing_ok=True)
            if dest_path.exists():
                dest_path.unlink()
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        tmp_path.unlink(missing_ok=True)
        raise

    return scanned_rows, matched_rows


def _load_filter_state(output_dir: Path) -> dict[str, Any]:
    state_path = output_dir / FILTER_STATE_FILENAME
    if not state_path.is_file():
        return {}
    try:
        parsed = json.loads(state_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def download_filtered_parquet_dataset(
    args: argparse.Namespace,
    output_dir: Path,
) -> int:
    """Download Parquet shards to scratch, filter rows shard-by-shard, and clean raw shards."""
    cache_dir = download_hf_dataset.configure_hf_cache(args.cache_dir)
    if args.verify_only:
        if not output_dir.is_dir():
            print(f"ERROR: Output directory does not exist: {output_dir}", file=sys.stderr)
            return 1
        summary = inspect_downloaded_dataset(output_dir)
        return 0 if summary["data_file_count"] > 0 else 1

    token = download_hf_dataset.resolve_token(
        args.token_file,
        allow_insecure_token_file=args.allow_insecure_token_file,
    )
    plan = download_hf_dataset.discover_repo_plan(
        repo_id=args.repo_id,
        revision=args.revision,
        token=token,
        chunks=None,
        include_patterns=args.include,
        exclude_patterns=args.exclude,
        limit_files=args.limit_files,
        require_finalized=False,
        max_retries=args.max_retries,
    )

    parquet_files = [
        entry for entry in plan.data_files if entry.rel_path.lower().endswith(".parquet")
    ]
    if not parquet_files:
        raise ValueError(
            f"No Parquet files matched in {args.repo_id}@{plan.pinned_sha} "
            f"(include={args.include}, exclude={args.exclude})"
        )

    filter_spec = _build_filter_spec(args)
    total_remote_bytes = sum(entry.size for entry in parquet_files)
    free_bytes = download_hf_dataset._disk_free_bytes(output_dir)

    if args.dry_run:
        report = {
            "mode": "dry-run-filtered",
            "repo_id": plan.repo_id,
            "requested_revision": plan.requested_revision,
            "pinned_sha": plan.pinned_sha,
            "output_dir": str(output_dir),
            "cache_dir": str(cache_dir),
            "matched_parquet_files": len(parquet_files),
            "total_remote_gb": round(total_remote_bytes / download_hf_dataset.GB, 3),
            "filter_spec": filter_spec,
            "filesystem_free_gb": round(free_bytes / download_hf_dataset.GB, 2),
            "min_free_gb": args.min_free_gb,
            "fits_free_space": free_bytes >= int(args.min_free_gb * download_hf_dataset.GB),
        }
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
        return 0

    min_free_bytes = int(args.min_free_gb * download_hf_dataset.GB)
    max_total_bytes = (
        int(args.max_total_gb * download_hf_dataset.GB)
        if args.max_total_gb is not None
        else None
    )
    print(
        f"Pinned {plan.repo_id}@{plan.pinned_sha[:12]} | "
        f"shards={len(parquet_files)} ({total_remote_bytes / download_hf_dataset.GB:.2f} GB remote) | "
        f"filter={filter_spec} | scratch={cache_dir}",
        flush=True,
    )

    with download_hf_dataset.acquire_directory_lock(output_dir):
        state = _load_filter_state(output_dir)
        if (
            state.get("repo_id") != plan.repo_id
            or state.get("pinned_sha") != plan.pinned_sha
            or state.get("filter_spec") != filter_spec
        ):
            state = {
                "repo_id": plan.repo_id,
                "pinned_sha": plan.pinned_sha,
                "filter_spec": filter_spec,
                "files": {},
            }
        state_files: dict[str, Any] = state.setdefault("files", {})

        total_scanned = 0
        total_matched = 0
        written_files = 0
        skipped_shards = 0

        with tempfile.TemporaryDirectory(
            prefix="sft-raw-shard-", dir=str(cache_dir)
        ) as scratch_str:
            scratch_dir = Path(scratch_str)
            progress = tqdm(parquet_files, desc="Downloading & filtering shards", unit="shard")
            try:
                for entry in progress:
                    dest = download_hf_dataset._validate_rel_path(entry.rel_path, output_dir)
                    recorded = state_files.get(entry.rel_path)
                    if (
                        not args.verify_existing
                        and isinstance(recorded, dict)
                        and recorded.get("source_size") == entry.size
                        and recorded.get("source_sha256") == entry.expected_sha256
                        and (
                            recorded.get("matched_rows", 0) == 0
                            or dest.is_file()
                        )
                    ):
                        total_scanned += int(recorded.get("scanned_rows", 0))
                        total_matched += int(recorded.get("matched_rows", 0))
                        if recorded.get("matched_rows", 0) > 0:
                            written_files += 1
                        skipped_shards += 1
                        continue

                    cur_free = download_hf_dataset._disk_free_bytes(output_dir)
                    if cur_free < min_free_bytes:
                        raise RuntimeError(
                            f"Insufficient free space in {output_dir}: "
                            f"{cur_free / download_hf_dataset.GB:.2f} GB < min_free_gb={args.min_free_gb}"
                        )
                    if max_total_bytes is not None:
                        existing_bytes = download_hf_dataset._compute_existing_output_bytes(
                            output_dir
                        )
                        if existing_bytes >= max_total_bytes:
                            raise RuntimeError(
                                f"Output size budget reached in {output_dir}: "
                                f"{existing_bytes / download_hf_dataset.GB:.2f} GB >= max_total_gb={args.max_total_gb}"
                            )

                    raw_local = download_hf_dataset._hf_download_with_retries(
                        repo_id=plan.repo_id,
                        rel_path=entry.rel_path,
                        revision=plan.pinned_sha,
                        local_dir=scratch_dir,
                        token=token,
                        max_retries=args.max_retries,
                    )
                    try:
                        download_hf_dataset.verify_local_file(
                            raw_local,
                            entry.rel_path,
                            expected_size=entry.size,
                            expected_sha256=entry.expected_sha256,
                            check_parquet=False,
                        )
                        scanned, matched = _filter_parquet_shard(
                            raw_local,
                            dest,
                            filter_column=args.filter_column,
                            filter_values=args.filter_value,
                            filter_ignore_case=args.filter_ignore_case,
                            non_null_columns=args.non_null_column,
                            filter_combine=args.filter_combine,
                        )
                    finally:
                        raw_local.unlink(missing_ok=True)
                        download_hf_dataset._cleanup_local_hf_cache(scratch_dir)

                    total_scanned += scanned
                    total_matched += matched
                    if matched > 0:
                        written_files += 1

                    state_files[entry.rel_path] = {
                        "source_size": entry.size,
                        "source_sha256": entry.expected_sha256,
                        "scanned_rows": scanned,
                        "matched_rows": matched,
                        "written_file": entry.rel_path if matched > 0 else None,
                    }
                    _atomic_write_json(output_dir / FILTER_STATE_FILENAME, state)
                    progress.set_postfix(
                        matched=f"{total_matched:,}",
                        scanned=f"{total_scanned:,}",
                    )
            finally:
                progress.close()

        summary = {
            "repo_id": plan.repo_id,
            "pinned_sha": plan.pinned_sha,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "filter_spec": filter_spec,
            "shards_processed": len(parquet_files),
            "shards_resumed_from_state": skipped_shards,
            "shards_with_matches": written_files,
            "total_scanned_rows": total_scanned,
            "total_matched_rows": total_matched,
        }
        _atomic_write_json(output_dir / FILTER_SUMMARY_FILENAME, summary)
        if not args.keep_hf_local_cache:
            shutil.rmtree(output_dir / ".cache", ignore_errors=True)

    inspect_downloaded_dataset(output_dir)
    return 0


def _is_auth_or_gated_error(exc: Exception) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return True
    text = str(exc).lower()
    return "401" in text or "403" in text or "gated" in text or "authorized" in text


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download a Hugging Face SFT dataset safely into ~/sft-datasets/ "
            "(optionally filtering Parquet rows shard-by-shard) and inspect its schema and row counts."
        )
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face dataset repository ID (default: {DEFAULT_REPO_ID})",
    )
    parser.add_argument(
        "--root-dir",
        type=Path,
        default=DEFAULT_ROOT_DIR,
        help=f"Base directory used when --output-dir is omitted (default: {DEFAULT_ROOT_DIR})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Explicit destination directory (overrides --root-dir/<repo_leaf>)",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Hugging Face branch/tag/commit to pin before downloading (default: main)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=None,
        help=(
            "Path to a chmod 600 file containing your HF token "
            f"(default fallback: HF_TOKEN env var, then {download_hf_dataset.DEFAULT_TOKEN_FILE})"
        ),
    )
    parser.add_argument(
        "--allow-insecure-token-file",
        action="store_true",
        help="Allow reading --token-file even if group/world permissions are set",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Temporary HF cache dir for HF_HOME/HF_XET_CACHE (default: $TMPDIR/hf-cache-$USER)",
    )
    parser.add_argument(
        "--include",
        action="append",
        default=[],
        help="Repeatable glob pattern to include data files",
    )
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Repeatable glob pattern to exclude data files",
    )
    parser.add_argument(
        "--filter-column",
        default=None,
        help="Optional Parquet column name to row-filter shards before saving (e.g. lang_orig)",
    )
    parser.add_argument(
        "--filter-value",
        action="append",
        default=[],
        help="Repeatable accepted value for --filter-column (e.g. --filter-value it)",
    )
    parser.add_argument(
        "--filter-ignore-case",
        action="store_true",
        help="Trim whitespace and compare --filter-value case-insensitively",
    )
    parser.add_argument(
        "--non-null-column",
        action="append",
        default=[],
        help="Repeatable Parquet column name that must be non-null to keep a row",
    )
    parser.add_argument(
        "--filter-combine",
        choices=("and", "or"),
        default="and",
        help="How to combine --filter-column and --non-null-column predicates (default: and)",
    )
    parser.add_argument(
        "--limit-files",
        type=int,
        default=None,
        help="Download at most N data files (useful for smoke tests)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers (default: 4)",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries for transient HTTP errors (default: 5)",
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=2.0,
        help="Minimum free filesystem space to preserve in GB (default: 2.0)",
    )
    parser.add_argument(
        "--max-total-gb",
        type=float,
        default=None,
        help="Optional hard cap on total output-dir size in GB",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Re-verify already-recorded files on disk instead of trusting state metadata",
    )
    parser.add_argument(
        "--keep-hf-local-cache",
        action="store_true",
        help="Keep <output-dir>/.cache/huggingface after completion",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect repo files and sizes without downloading data shards",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Offline integrity audit of files currently in output directory",
    )

    args = parser.parse_args(argv)
    if args.dry_run and args.verify_only:
        parser.error("--dry-run and --verify-only cannot be used together")
    if bool(args.filter_column) != bool(args.filter_value):
        parser.error("--filter-column and --filter-value must be provided together")
    if args.limit_files is not None and args.limit_files < 1:
        parser.error("--limit-files must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.max_retries < 1:
        parser.error("--max-retries must be >= 1")
    if args.min_free_gb < 0:
        parser.error("--min-free-gb must be >= 0")
    if args.max_total_gb is not None and args.max_total_gb <= 0:
        parser.error("--max-total-gb must be > 0")
    return args


def download_sft_dataset(args: argparse.Namespace) -> int:
    """Download the requested SFT dataset and inspect its downloaded files."""
    output_dir = resolve_output_dir(args.repo_id, args.root_dir, args.output_dir)
    try:
        if _has_row_filter(args):
            return download_filtered_parquet_dataset(args, output_dir)
        hf_args = build_hf_download_namespace(args, output_dir)
        rc = download_hf_dataset.download_dataset(hf_args)
    except Exception as exc:
        if _is_auth_or_gated_error(exc):
            print(
                f"Access denied for '{args.repo_id}' ({exc}).\n"
                "Gated datasets require:\n"
                f"  1. Accepting the dataset terms on https://huggingface.co/datasets/{args.repo_id}\n"
                "  2. Providing a Hugging Face token via HF_TOKEN or a chmod 600 ~/.secrets/hf_token file.",
                file=sys.stderr,
                flush=True,
            )
            return 1
        raise

    if rc == 0 and not args.dry_run and not args.verify_only:
        inspect_downloaded_dataset(output_dir)
    return rc


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return download_sft_dataset(args)


if __name__ == "__main__":
    sys.exit(main())
