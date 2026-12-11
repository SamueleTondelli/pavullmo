"""Download and inspect Hugging Face SFT datasets under ~/sft-datasets/."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

import pyarrow.parquet as pq

try:
    from src.dataset import download_hf_dataset
except ModuleNotFoundError:
    _dataset_dir = str(Path(__file__).resolve().parent)
    if _dataset_dir not in sys.path:
        sys.path.insert(0, _dataset_dir)
    import download_hf_dataset


DEFAULT_REPO_ID = "DeepMount00/due-chiacchiere"
DEFAULT_ROOT_DIR = Path("~/sft-datasets")
INSPECTION_FILENAME = "download_inspection.json"
IGNORED_METADATA_FILENAMES = frozenset(
    {
        "metadata.json",
        "download_inspection.json",
        ".download_state.json",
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
            "and inspect its schema and row counts."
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
    hf_args = build_hf_download_namespace(args, output_dir)
    try:
        rc = download_hf_dataset.download_dataset(hf_args)
    except Exception as exc:
        if _is_auth_or_gated_error(exc):
            print(
                f"Access denied for '{args.repo_id}' ({exc}).\n"
                "Gated datasets such as DeepMount00/due-chiacchiere require:\n"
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
