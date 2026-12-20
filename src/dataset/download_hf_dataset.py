"""Safely download and verify Hugging Face dataset shards with quota protection.

Designed for shared HPC environments (such as Curiosity v2 Lustre/NFS storage):
- Never accepts tokens on the CLI; reads ``HF_TOKEN``/``HUGGING_FACE_HUB_TOKEN``
  or a strict ``chmod 600`` token file (default ``~/.secrets/hf_token``).
- Redirects ``HF_HOME``, ``HF_XET_CACHE``, ``HF_HUB_CACHE``, and
  ``HF_ASSETS_CACHE`` onto local scratch before importing ``huggingface_hub``
  so user home quotas are never exhausted by Xet or Hub blob caches.
- Downloads directly into ``--output-dir`` (avoiding duplicate Hub blobs) and
  cleans up ``.cache/huggingface`` on clean completion.
- Supports ``TorteLLM/fw2-hq-filtered`` chunk manifests (``runs/chunk-XX/manifest.json``
  and top-level ``manifest.json``), ``--dry-run``, ``--chunks``, ``--limit-files``,
  ``--max-total-gb``, ``--min-free-gb``, Lustre-safe locking, atomic resume
  state, triple verification (size, SHA-256, Parquet footer), and offline
  ``--verify-only`` audits.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import socket
import stat
import sys
import tempfile
import threading
import time
from typing import Any

import pyarrow.parquet as pq


GB = 1_000_000_000
DEFAULT_TOKEN_FILE = Path.home() / ".secrets" / "hf_token"
STATE_FILENAME = ".download_state.json"
LOCK_FILENAME = ".download.lock"
PIDLOCK_FILENAME = ".download.pidlock"
CHUNK_MANIFEST_RE = re.compile(r"^runs/chunk-(\d+)/manifest\.json$")
EXIT_BUDGET_REACHED = 2


@dataclass(frozen=True)
class RepoFilePlan:
    """One repository file to inspect, download, or verify."""

    rel_path: str
    size: int
    lfs_sha256: str | None = None
    manifest_sha256: str | None = None
    chunk: int | None = None
    is_metadata: bool = False

    @property
    def expected_sha256(self) -> str | None:
        return self.manifest_sha256 or self.lfs_sha256


@dataclass(frozen=True)
class RepoDiscoveryPlan:
    """Resolved immutable repository snapshot and selected file plan."""

    repo_id: str
    requested_revision: str
    pinned_sha: str
    finalized: bool
    top_manifest: dict[str, Any] | None
    chunk_manifests: dict[int, dict[str, Any]]
    metadata_files: list[RepoFilePlan]
    data_files: list[RepoFilePlan]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _ensure_private_dir(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise PermissionError(f"Refusing symlink cache directory: {path}")
    path.mkdir(exist_ok=True, mode=0o700)
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"Cache path is not a regular directory: {path}")
    if st.st_uid != os.getuid():
        raise PermissionError(f"Cache directory is not owned by current user: {path}")
    if (st.st_mode & 0o077) != 0:
        raise PermissionError(
            f"Refusing group/world accessible cache directory {path} ({oct(st.st_mode & 0o777)})"
        )
    return path


def _validate_rel_path(rel_path: str, root: Path | None = None) -> Path:
    if (
        not isinstance(rel_path, str)
        or not rel_path
        or "\x00" in rel_path
        or "\\" in rel_path
        or rel_path.startswith("/")
        or ":" in rel_path.split("/", 1)[0]
    ):
        raise ValueError(f"Unsafe relative path: {rel_path!r}")
    raw_segments = rel_path.split("/")
    if any(part in ("", ".", "..") for part in raw_segments):
        raise ValueError(f"Unsafe relative path segments: {rel_path!r}")
    parts = PurePosixPath(rel_path).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Unsafe relative path segments: {rel_path!r}")
    if root is None:
        return Path(*parts)
    resolved_root = root.resolve()
    current = root
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing symlink directory in path: {current}")
    target = current / parts[-1]
    if target.is_symlink():
        raise ValueError(f"Refusing symlink target in path: {target}")
    if not _is_relative_to(target.resolve(), resolved_root):
        raise ValueError(f"Relative path escapes root {root}: {rel_path!r}")
    return target


def configure_hf_cache(cache_dir: Path | None) -> Path:
    """Redirect Hugging Face caches off $HOME before importing huggingface_hub."""
    used_shared_temp_default = False
    if cache_dir is not None:
        resolved = cache_dir.expanduser().resolve()
    else:
        existing_home = os.environ.get("HF_HOME", "").strip()
        home_dir = Path.home().resolve()
        if existing_home:
            candidate = Path(existing_home).expanduser().resolve()
            if not _is_relative_to(candidate, home_dir):
                resolved = candidate
            else:
                resolved = (
                    Path(os.environ.get("TMPDIR") or "/tmp")
                    / f"hf-cache-{os.getuid()}"
                )
                used_shared_temp_default = True
        else:
            resolved = (
                Path(os.environ.get("TMPDIR") or "/tmp")
                / f"hf-cache-{os.getuid()}"
            )
            used_shared_temp_default = True

    if used_shared_temp_default:
        _ensure_private_dir(resolved)
        (resolved / "xet").mkdir(exist_ok=True, mode=0o700)
        (resolved / "hub").mkdir(exist_ok=True, mode=0o700)
        (resolved / "assets").mkdir(exist_ok=True, mode=0o700)
    else:
        (resolved / "xet").mkdir(parents=True, exist_ok=True)
        (resolved / "hub").mkdir(parents=True, exist_ok=True)
        (resolved / "assets").mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(resolved)
    os.environ["HF_XET_CACHE"] = str(resolved / "xet")
    os.environ["HF_HUB_CACHE"] = str(resolved / "hub")
    os.environ["HF_ASSETS_CACHE"] = str(resolved / "assets")
    return resolved


def load_token_from_file(path: Path, *, allow_insecure: bool = False) -> str:
    """Load a Hugging Face token from disk after verifying restrictive permissions."""
    resolved = path.expanduser()
    if not resolved.is_file():
        raise FileNotFoundError(f"Hugging Face token file not found: {resolved}")

    mode = resolved.stat().st_mode
    if not allow_insecure and (mode & 0o077) != 0:
        raise PermissionError(
            f"Refusing to read token file with permissive mode {oct(mode & 0o777)}: "
            f"{resolved}. Run: chmod 600 {resolved}"
        )

    token = resolved.read_text(encoding="utf-8").strip()
    if not token:
        raise ValueError(f"Hugging Face token file is empty: {resolved}")
    return token


def resolve_token(
    token_file: Path | None, *, allow_insecure_token_file: bool = False
) -> str | None:
    """Resolve an HF token safely without ever taking it as a CLI flag."""
    if token_file is not None:
        return load_token_from_file(
            token_file, allow_insecure=allow_insecure_token_file
        )

    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_key, "").strip()
        if value:
            return value

    default_path = Path.home() / ".secrets" / "hf_token"
    if default_path.exists():
        return load_token_from_file(
            default_path, allow_insecure=allow_insecure_token_file
        )

    import huggingface_hub

    return huggingface_hub.get_token()


def parse_chunks_spec(spec: str) -> list[int]:
    """Parse chunk specs like '1,3,5-6' into sorted unique 1-based integers."""
    if not spec or not spec.strip():
        raise ValueError("--chunks specification cannot be empty")
    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Invalid empty item in --chunks: {spec!r}")
        if "-" in part:
            start_str, sep, end_str = part.partition("-")
            if "-" in end_str or not start_str.isdigit() or not end_str.isdigit():
                raise ValueError(f"Invalid chunk range {part!r} in --chunks")
            start, end = int(start_str), int(end_str)
            if start < 1 or end < start:
                raise ValueError(f"Invalid chunk range {part!r}: must satisfy 1 <= a <= b")
            selected.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid chunk number {part!r} in --chunks")
            value = int(part)
            if value < 1:
                raise ValueError(f"Chunk numbers must be >= 1, got {value}")
            selected.add(value)
    return sorted(selected)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using streaming OS digests."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write JSON with fsync to prevent corrupt state files on interruption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def acquire_directory_lock(output_dir: Path) -> Iterator[None]:
    """Prevent concurrent download jobs from mutating the same output directory.

    Uses ``fcntl.flock`` and transparently falls back to an atomic ``O_CREAT|O_EXCL``
    PID lockfile if the underlying parallel filesystem (e.g., Lustre without
    ``-o flock``) returns ``ENOSYS`` or ``EOPNOTSUPP``.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / LOCK_FILENAME
    pidlock_path = output_dir / PIDLOCK_FILENAME

    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
    flock_acquired = False
    used_pidlock = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                existing = ""
                try:
                    existing = lock_path.read_text(encoding="utf-8").strip()
                except OSError:
                    pass
                detail = f" ({existing})" if existing else ""
                raise RuntimeError(
                    f"Another download is already running in {output_dir}{detail}"
                ) from exc
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
                raise

            os.close(fd)
            fd = -1
            try:
                pid_fd = os.open(
                    str(pidlock_path),
                    os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                    0o666,
                )
            except FileExistsError as lock_exc:
                existing = ""
                try:
                    existing = pidlock_path.read_text(encoding="utf-8").strip()
                except OSError:
                    pass
                detail = f" ({existing})" if existing else ""
                raise RuntimeError(
                    f"Lockfile {pidlock_path} already exists{detail}; "
                    "verify no job is running before removing it"
                ) from lock_exc
            used_pidlock = True
            try:
                meta = {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "started_at": _utc_now(),
                }
                os.write(pid_fd, (json.dumps(meta) + "\n").encode("utf-8"))
            finally:
                os.close(pid_fd)
        else:
            flock_acquired = True
            try:
                os.ftruncate(fd, 0)
                os.lseek(fd, 0, os.SEEK_SET)
                meta = {
                    "host": socket.gethostname(),
                    "pid": os.getpid(),
                    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                    "started_at": _utc_now(),
                }
                os.write(fd, (json.dumps(meta) + "\n").encode("utf-8"))
            except OSError:
                pass

        yield
    finally:
        if used_pidlock:
            pidlock_path.unlink(missing_ok=True)
        elif fd >= 0:
            if flock_acquired:
                try:
                    fcntl.flock(fd, fcntl.LOCK_UN)
                except OSError:
                    pass
            os.close(fd)


def _match_patterns(rel_path: str, patterns: Sequence[str]) -> bool:
    name = Path(rel_path).name
    for pattern in patterns:
        if "/" in pattern:
            if fnmatch.fnmatchcase(rel_path, pattern):
                return True
        elif fnmatch.fnmatchcase(name, pattern) or fnmatch.fnmatchcase(rel_path, pattern):
            return True
    return False


def _is_retryable_hf_error(exc: Exception) -> bool:
    from huggingface_hub.errors import HfHubHTTPError

    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (400, 401, 403, 404, 422):
            return False
    if isinstance(exc, (FileNotFoundError, PermissionError, ValueError)):
        return False
    return True


def _hf_download_with_retries(
    *,
    repo_id: str,
    rel_path: str,
    revision: str,
    local_dir: Path,
    token: str | None,
    max_retries: int,
) -> Path:
    import huggingface_hub

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            downloaded = huggingface_hub.hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                repo_type="dataset",
                revision=revision,
                local_dir=str(local_dir),
                token=token,
            )
            return Path(downloaded)
        except Exception as exc:
            last_error = exc
            if not _is_retryable_hf_error(exc) or attempt >= max_retries:
                raise
            wait_seconds = min(60, 2**attempt)
            print(
                f"[retry {attempt}/{max_retries}] {rel_path}: "
                f"{type(exc).__name__}: {exc} (sleep {wait_seconds}s)",
                flush=True,
            )
            time.sleep(wait_seconds)
    assert last_error is not None
    raise last_error


def verify_local_file(
    path: Path,
    rel_path: str,
    *,
    expected_size: int | None,
    expected_sha256: str | None,
    check_parquet: bool = True,
) -> tuple[int, str]:
    """Verify size, SHA-256 digest, and Parquet/JSON readability for a local file."""
    if path.is_symlink():
        raise ValueError(f"Refusing symlink file {rel_path}: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Expected file missing: {path}")

    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise ValueError(
            f"Size mismatch for {rel_path}: got {actual_size} bytes, expected {expected_size}"
        )

    actual_sha256 = sha256_file(path)
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 mismatch for {rel_path}: got {actual_sha256}, expected {expected_sha256}"
        )

    if check_parquet and rel_path.endswith(".parquet"):
        parquet_file = pq.ParquetFile(path)
        if parquet_file.metadata is None:
            raise ValueError(f"Missing Parquet footer metadata in {rel_path}")
        if rel_path.startswith("data/") and "text" not in parquet_file.schema_arrow.names:
            raise ValueError(
                f"Expected 'text' column in {rel_path}, found {parquet_file.schema_arrow.names}"
            )
    elif rel_path.endswith(".json"):
        json.loads(path.read_text(encoding="utf-8"))

    return actual_size, actual_sha256


def _extract_tree_entries(tree_items: Any) -> list[tuple[str, int, str | None]]:
    entries: list[tuple[str, int, str | None]] = []
    for item in tree_items:
        rel_path = getattr(item, "rfilename", None)
        if rel_path is None:
            rel_path = getattr(item, "path", None)
        size = getattr(item, "size", None)
        if rel_path is None or not isinstance(size, int):
            continue
        _validate_rel_path(rel_path)
        lfs = getattr(item, "lfs", None)
        lfs_sha256 = getattr(lfs, "sha256", None) if lfs is not None else None
        entries.append((rel_path, size, lfs_sha256))
    entries.sort(key=lambda row: row[0])
    return entries


def _chunk_shard_names(manifest: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for shard in manifest.get("assigned_shards", []):
        names.add(Path(str(shard)).name)
    for fname in manifest.get("completed_shards", {}):
        names.add(Path(str(fname)).name)
    return names


def discover_repo_plan(
    *,
    repo_id: str,
    revision: str,
    token: str | None,
    chunks: list[int] | None,
    include_patterns: Sequence[str],
    exclude_patterns: Sequence[str],
    limit_files: int | None,
    require_finalized: bool,
    max_retries: int,
) -> RepoDiscoveryPlan:
    """Pin revision, inspect repo tree & manifests in a temp dir, and select files."""
    import huggingface_hub

    api = huggingface_hub.HfApi(token=token)
    info = api.dataset_info(repo_id, revision=revision, token=token)
    pinned_sha = getattr(info, "sha", None)
    if not pinned_sha:
        raise ValueError(f"Could not resolve immutable commit SHA for {repo_id}@{revision}")

    raw_entries = _extract_tree_entries(
        api.list_repo_tree(
            repo_id,
            repo_type="dataset",
            revision=pinned_sha,
            recursive=True,
            token=token,
        )
    )
    if not raw_entries:
        raise ValueError(f"No files found in dataset {repo_id}@{pinned_sha}")

    entry_map = {rel: (size, lfs_sha) for rel, size, lfs_sha in raw_entries}

    top_manifest: dict[str, Any] | None = None
    chunk_manifests: dict[int, dict[str, Any]] = {}
    chunk_manifest_paths: dict[int, str] = {}

    manifest_rel_paths: list[str] = []
    if "manifest.json" in entry_map:
        manifest_rel_paths.append("manifest.json")
    for rel_path, _, _ in raw_entries:
        if match := CHUNK_MANIFEST_RE.match(rel_path):
            chunk_num = int(match.group(1))
            chunk_manifest_paths[chunk_num] = rel_path
            manifest_rel_paths.append(rel_path)

    with tempfile.TemporaryDirectory(prefix="hf-manifest-") as tmp_str:
        tmp_dir = Path(tmp_str)
        for rel_path in manifest_rel_paths:
            local_manifest = _hf_download_with_retries(
                repo_id=repo_id,
                rel_path=rel_path,
                revision=pinned_sha,
                local_dir=tmp_dir,
                token=token,
                max_retries=max_retries,
            )
            size, lfs_sha = entry_map[rel_path]
            verify_local_file(
                local_manifest,
                rel_path,
                expected_size=size,
                expected_sha256=lfs_sha,
                check_parquet=False,
            )
            parsed = json.loads(local_manifest.read_text(encoding="utf-8"))
            if rel_path == "manifest.json":
                top_manifest = parsed
            elif match := CHUNK_MANIFEST_RE.match(rel_path):
                chunk_num = int(parsed.get("chunk") or match.group(1))
                chunk_manifests[chunk_num] = parsed

    finalized = bool(top_manifest and top_manifest.get("status") == "completed")

    # Map every shard filename -> (chunk_num, output_bytes, output_sha256)
    shard_to_chunk: dict[str, int] = {}
    shard_manifest_info: dict[str, tuple[int | None, str | None]] = {}
    for chunk_num, manifest in sorted(chunk_manifests.items()):
        for fname in _chunk_shard_names(manifest):
            shard_to_chunk[fname] = chunk_num
        for fname, info_dict in manifest.get("completed_shards", {}).items():
            key = Path(str(fname)).name
            out_bytes = info_dict.get("output_bytes")
            out_sha = info_dict.get("output_sha256")
            shard_manifest_info[key] = (
                int(out_bytes) if out_bytes is not None else None,
                str(out_sha) if out_sha else None,
            )

    # Cross-check HF tree metadata against chunk manifests before planning downloads.
    for rel_path, size, lfs_sha in raw_entries:
        if rel_path.startswith("data/") and rel_path.endswith(".parquet"):
            fname = Path(rel_path).name
            if fname in shard_manifest_info:
                m_bytes, m_sha = shard_manifest_info[fname]
                if m_bytes is not None and m_bytes != size:
                    raise ValueError(
                        f"Metadata mismatch for {rel_path}: Hub size={size} != chunk manifest output_bytes={m_bytes}"
                    )
                if m_sha is not None and lfs_sha is not None and m_sha != lfs_sha:
                    raise ValueError(
                        f"Checksum mismatch for {rel_path}: Hub LFS sha256={lfs_sha} != chunk manifest output_sha256={m_sha}"
                    )

    if require_finalized:
        chunk_status = {
            c: m.get("status", "unknown") for c, m in sorted(chunk_manifests.items())
        }
        if not finalized:
            raise ValueError(
                f"Dataset {repo_id}@{pinned_sha} is not finalized yet "
                f"(top-level manifest status={top_manifest.get('status') if top_manifest else 'missing'!r}, "
                f"chunk statuses={chunk_status}). Re-run without --require-finalized to inspect or fetch available chunks."
            )
        expected_chunks = int(top_manifest.get("num_chunks") or len(chunk_manifests) or 0)
        if expected_chunks and len(chunk_manifests) < expected_chunks:
            raise ValueError(
                f"Dataset {repo_id}@{pinned_sha} reports num_chunks={expected_chunks} "
                f"but only {len(chunk_manifests)} chunk manifests exist."
            )
        for chunk_num, manifest in sorted(chunk_manifests.items()):
            if manifest.get("status") != "completed":
                raise ValueError(
                    f"Chunk {chunk_num} manifest has status={manifest.get('status')!r}, expected 'completed'"
                )
            missing_data = [
                f"data/{Path(s).name}"
                for s in manifest.get("assigned_shards", [])
                if f"data/{Path(s).name}" not in entry_map
            ]
            if missing_data:
                raise ValueError(
                    f"Finalized dataset missing {len(missing_data)} shards in chunk {chunk_num} "
                    f"(first 3: {missing_data[:3]})"
                )

    if chunks is not None:
        missing_chunks = [c for c in chunks if c not in chunk_manifests]
        if missing_chunks:
            raise ValueError(
                f"Requested chunk(s) {missing_chunks} do not have manifests in {repo_id}@{pinned_sha} "
                f"(available: {sorted(chunk_manifests)})"
            )

    selected_chunk_set = set(chunks) if chunks is not None else None
    metadata_files: list[RepoFilePlan] = []
    data_files: list[RepoFilePlan] = []

    for rel_path, size, lfs_sha in raw_entries:
        if rel_path in ("manifest.json", "README.md"):
            metadata_files.append(
                RepoFilePlan(
                    rel_path=rel_path,
                    size=size,
                    lfs_sha256=lfs_sha,
                    is_metadata=True,
                )
            )
            continue

        if match := CHUNK_MANIFEST_RE.match(rel_path):
            manifest_chunk = int(match.group(1))
            if selected_chunk_set is None or manifest_chunk in selected_chunk_set:
                metadata_files.append(
                    RepoFilePlan(
                        rel_path=rel_path,
                        size=size,
                        lfs_sha256=lfs_sha,
                        chunk=manifest_chunk,
                        is_metadata=True,
                    )
                )
            continue

        if rel_path.startswith(".") and not (
            include_patterns and _match_patterns(rel_path, include_patterns)
        ):
            continue

        fname = Path(rel_path).name
        file_chunk = shard_to_chunk.get(fname) if rel_path.startswith("data/") else None
        if selected_chunk_set is not None and file_chunk not in selected_chunk_set:
            continue

        if include_patterns and not _match_patterns(rel_path, include_patterns):
            continue
        if exclude_patterns and _match_patterns(rel_path, exclude_patterns):
            continue

        _, m_sha = shard_manifest_info.get(fname, (None, None))
        data_files.append(
            RepoFilePlan(
                rel_path=rel_path,
                size=size,
                lfs_sha256=lfs_sha,
                manifest_sha256=m_sha,
                chunk=file_chunk,
                is_metadata=False,
            )
        )

    if limit_files is not None:
        data_files = data_files[:limit_files]

    return RepoDiscoveryPlan(
        repo_id=repo_id,
        requested_revision=revision,
        pinned_sha=pinned_sha,
        finalized=finalized,
        top_manifest=top_manifest,
        chunk_manifests=chunk_manifests,
        metadata_files=metadata_files,
        data_files=data_files,
    )


def _compute_existing_output_bytes(output_dir: Path) -> int:
    if not output_dir.exists():
        return 0
    total = 0
    for root, dirs, files in os.walk(output_dir):
        dirs[:] = [d for d in dirs if d != ".cache"]
        for name in files:
            if name in (STATE_FILENAME, LOCK_FILENAME, PIDLOCK_FILENAME) or name.endswith(".tmp"):
                continue
            try:
                total += (Path(root) / name).stat().st_size
            except OSError:
                pass
    return total


def _load_state(output_dir: Path) -> dict[str, Any]:
    state_path = output_dir / STATE_FILENAME
    if not state_path.is_file():
        return {"version": 1, "files": {}}
    data = json.loads(state_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        raise ValueError(f"Corrupted download state file: {state_path}")
    return data


def _disk_free_bytes(output_dir: Path) -> int:
    probe = output_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def _is_entry_already_verified(
    output_dir: Path,
    entry: RepoFilePlan,
    state_files: dict[str, Any],
) -> bool:
    dest = output_dir / entry.rel_path
    if not dest.is_file():
        return False
    if dest.stat().st_size != entry.size:
        return False
    recorded = state_files.get(entry.rel_path)
    if not isinstance(recorded, dict):
        return False
    if recorded.get("size") != entry.size:
        return False
    if entry.expected_sha256 and recorded.get("sha256") != entry.expected_sha256:
        return False
    return bool(recorded.get("sha256"))


def run_dry_run(
    plan: RepoDiscoveryPlan,
    *,
    output_dir: Path,
    max_total_gb: float | None,
    min_free_gb: float,
) -> int:
    """Print an exact, read-only sizing and chunk completion report."""
    state_files = _load_state(output_dir).get("files", {}) if output_dir.exists() else {}
    all_selected = plan.metadata_files + plan.data_files

    verified_count = 0
    verified_bytes = 0
    remaining_count = 0
    remaining_bytes = 0
    remaining_delta_bytes = 0

    for entry in all_selected:
        dest = output_dir / entry.rel_path
        if _is_entry_already_verified(output_dir, entry, state_files):
            verified_count += 1
            verified_bytes += entry.size
        else:
            remaining_count += 1
            remaining_bytes += entry.size
            on_disk = dest.stat().st_size if dest.is_file() else 0
            remaining_delta_bytes += max(0, entry.size - on_disk)

    existing_bytes = _compute_existing_output_bytes(output_dir)
    projected_total_bytes = existing_bytes + remaining_delta_bytes
    free_bytes = _disk_free_bytes(output_dir)

    chunk_summary: dict[str, Any] = {}
    for chunk_num, manifest in sorted(plan.chunk_manifests.items()):
        assigned = len(manifest.get("assigned_shards", []))
        completed = len(manifest.get("completed_shards", {}))
        present_in_repo = sum(
            1 for f in plan.data_files if f.chunk == chunk_num
        )
        chunk_summary[f"{chunk_num:02d}"] = {
            "status": manifest.get("status", "unknown"),
            "assigned_shards": assigned,
            "completed_shards": completed,
            "selected_repo_shards": present_in_repo,
        }

    fits_budget = (
        None
        if max_total_gb is None
        else projected_total_bytes <= int(max_total_gb * GB)
    )
    fits_free_space = free_bytes >= remaining_delta_bytes + int(min_free_gb * GB)

    report = {
        "mode": "dry-run",
        "repo_id": plan.repo_id,
        "requested_revision": plan.requested_revision,
        "pinned_sha": plan.pinned_sha,
        "finalized": plan.finalized,
        "output_dir": str(output_dir),
        "chunks": chunk_summary,
        "selected_metadata_files": len(plan.metadata_files),
        "selected_data_files": len(plan.data_files),
        "already_verified_files": verified_count,
        "already_verified_gb": round(verified_bytes / GB, 3),
        "remaining_files": remaining_count,
        "remaining_download_gb": round(remaining_bytes / GB, 3),
        "existing_output_gb": round(existing_bytes / GB, 3),
        "projected_total_gb": round(projected_total_bytes / GB, 3),
        "max_total_gb": max_total_gb,
        "fits_max_total_gb": fits_budget,
        "filesystem_free_gb": round(free_bytes / GB, 2),
        "min_free_gb": min_free_gb,
        "fits_free_space": fits_free_space,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


def run_verify_only(
    *,
    output_dir: Path,
    chunks: list[int] | None,
    require_finalized: bool,
    skip_parquet_check: bool,
) -> int:
    """Offline integrity audit of downloaded shards against local manifests & state."""
    if not output_dir.is_dir():
        print(f"ERROR: Output directory does not exist: {output_dir}", file=sys.stderr)
        return 1

    state_files = _load_state(output_dir).get("files", {})
    top_manifest_path = output_dir / "manifest.json"
    top_manifest = (
        json.loads(top_manifest_path.read_text(encoding="utf-8"))
        if top_manifest_path.is_file()
        else None
    )

    chunk_manifests: dict[int, dict[str, Any]] = {}
    chunk_manifest_rels: dict[int, str] = {}
    for manifest_path in sorted((output_dir / "runs").glob("chunk-*/manifest.json")):
        rel = manifest_path.relative_to(output_dir).as_posix()
        if match := CHUNK_MANIFEST_RE.match(rel):
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            chunk_id = int(parsed.get("chunk") or match.group(1))
            chunk_manifests[chunk_id] = parsed
            chunk_manifest_rels[chunk_id] = rel

    manifest_shards: dict[str, tuple[int | None, str | None, int]] = {}
    for chunk_num, manifest in sorted(chunk_manifests.items()):
        for fname, info in manifest.get("completed_shards", {}).items():
            key = Path(str(fname)).name
            manifest_shards[key] = (
                int(info["output_bytes"]) if info.get("output_bytes") is not None else None,
                str(info["output_sha256"]) if info.get("output_sha256") else None,
                chunk_num,
            )

    errors: list[str] = []
    if require_finalized:
        if not top_manifest or top_manifest.get("status") != "completed":
            errors.append("Top-level manifest.json missing or status != 'completed'")
        expected_chunks = int(top_manifest.get("num_chunks") or 0) if top_manifest else 0
        if expected_chunks and len(chunk_manifests) < expected_chunks:
            errors.append(
                f"Expected {expected_chunks} chunk manifests, found {len(chunk_manifests)}"
            )
        target_chunks = chunks if chunks is not None else sorted(chunk_manifests)
        for chunk_num in target_chunks:
            manifest = chunk_manifests.get(chunk_num)
            if not manifest:
                errors.append(f"Missing local manifest for chunk {chunk_num}")
                continue
            if manifest.get("status") != "completed":
                errors.append(f"Chunk {chunk_num} status is {manifest.get('status')!r}, not 'completed'")
            for shard in manifest.get("assigned_shards", []):
                shard_rel = f"data/{Path(str(shard)).name}"
                if not (output_dir / shard_rel).is_file():
                    errors.append(f"Missing assigned shard on disk: {shard_rel}")

    selected_chunks = set(chunks) if chunks is not None else None
    local_data_files = sorted(
        p.relative_to(output_dir).as_posix()
        for p in (output_dir / "data").rglob("*.parquet")
    ) if (output_dir / "data").is_dir() else []

    if not local_data_files and not state_files:
        errors.append(f"No downloaded data files or {STATE_FILENAME} found in {output_dir}")

    files_to_check: list[str] = []
    seen_check: set[str] = set()

    def add_check(rel: str) -> None:
        if rel not in seen_check:
            seen_check.add(rel)
            files_to_check.append(rel)

    if top_manifest_path.is_file():
        add_check("manifest.json")
    for c_num in sorted(chunk_manifests):
        if selected_chunks is None or c_num in selected_chunks:
            rel = chunk_manifest_rels[c_num]
            if (output_dir / rel).is_file():
                add_check(rel)

    for rel in local_data_files:
        fname = Path(rel).name
        if selected_chunks is not None:
            chunk_num = manifest_shards.get(fname, (None, None, None))[2]
            if chunk_num not in selected_chunks:
                continue
        add_check(rel)

    # Also include every tracked file from .download_state.json (including deleted shards)
    # so removed files are detected by --verify-only rather than silently ignored.
    for rel in sorted(state_files):
        if selected_chunks is not None:
            if rel.startswith("data/"):
                chunk_num = manifest_shards.get(Path(rel).name, (None, None, None))[2]
                if chunk_num not in selected_chunks:
                    continue
            else:
                continue
        add_check(rel)

    verified_files = 0
    verified_bytes = 0
    for rel in files_to_check:
        path = _validate_rel_path(rel, output_dir)
        state_entry = state_files.get(rel) if isinstance(state_files.get(rel), dict) else None
        m_size, m_sha, _ = manifest_shards.get(Path(rel).name, (None, None, None))
        s_size = int(state_entry["size"]) if state_entry and state_entry.get("size") is not None else None
        s_sha = str(state_entry["sha256"]) if state_entry and state_entry.get("sha256") else None

        if m_size is not None and s_size is not None and m_size != s_size:
            errors.append(f"{rel}: manifest size {m_size} != state size {s_size}")
            continue
        if m_sha is not None and s_sha is not None and m_sha != s_sha:
            errors.append(f"{rel}: manifest sha256 {m_sha} != state sha256 {s_sha}")
            continue

        expected_size = m_size if m_size is not None else s_size
        expected_sha = m_sha or s_sha
        if rel.startswith("data/") and (expected_size is None or expected_sha is None):
            errors.append(f"{rel}: untracked shard without manifest or state checksum")
            continue

        try:
            actual_size, _ = verify_local_file(
                path,
                rel,
                expected_size=expected_size,
                expected_sha256=expected_sha,
                check_parquet=not skip_parquet_check,
            )
            verified_files += 1
            verified_bytes += actual_size
        except Exception as exc:
            errors.append(f"{rel}: {exc}")

    summary = {
        "mode": "verify-only",
        "output_dir": str(output_dir),
        "verified_files": verified_files,
        "verified_gb": round(verified_bytes / GB, 3),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0 if not errors else 1


def _cleanup_local_hf_cache(output_dir: Path) -> None:
    hf_cache = output_dir / ".cache" / "huggingface"
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)
    parent_cache = output_dir / ".cache"
    if parent_cache.is_dir():
        try:
            next(parent_cache.iterdir())
        except StopIteration:
            parent_cache.rmdir()


def download_dataset(args: argparse.Namespace) -> int:
    cache_dir = configure_hf_cache(args.cache_dir)
    if args.verify_only:
        chunks = parse_chunks_spec(args.chunks) if args.chunks else None
        return run_verify_only(
            output_dir=args.output_dir.expanduser().resolve(),
            chunks=chunks,
            require_finalized=args.require_finalized,
            skip_parquet_check=args.skip_parquet_check,
        )

    if not args.repo_id:
        raise ValueError("--repo-id is required unless --verify-only is specified")

    chunks = parse_chunks_spec(args.chunks) if args.chunks else None
    output_dir = args.output_dir.expanduser().resolve()
    token = resolve_token(
        args.token_file, allow_insecure_token_file=args.allow_insecure_token_file
    )

    plan = discover_repo_plan(
        repo_id=args.repo_id,
        revision=args.revision,
        token=token,
        chunks=chunks,
        include_patterns=args.include,
        exclude_patterns=args.exclude,
        limit_files=args.limit_files,
        require_finalized=args.require_finalized,
        max_retries=args.max_retries,
    )

    if args.dry_run:
        return run_dry_run(
            plan,
            output_dir=output_dir,
            max_total_gb=args.max_total_gb,
            min_free_gb=args.min_free_gb,
        )

    all_targets = plan.metadata_files + plan.data_files
    print(
        f"Pinned {plan.repo_id}@{plan.pinned_sha[:12]} "
        f"(finalized={plan.finalized}, metadata={len(plan.metadata_files)}, "
        f"data={len(plan.data_files)}, cache_dir={cache_dir})",
        flush=True,
    )

    max_total_bytes = int(args.max_total_gb * GB) if args.max_total_gb is not None else None
    min_free_bytes = int(args.min_free_gb * GB)

    with acquire_directory_lock(output_dir):
        state = _load_state(output_dir)
        state["repo_id"] = plan.repo_id
        state["revision"] = plan.pinned_sha
        state_files: dict[str, Any] = state.setdefault("files", {})

        state_lock = threading.Lock()
        to_download: list[RepoFilePlan] = []
        skipped_count = 0

        for entry in all_targets:
            dest = _validate_rel_path(entry.rel_path, output_dir)
            already_recorded = _is_entry_already_verified(output_dir, entry, state_files)
            if already_recorded and not args.verify_existing:
                skipped_count += 1
                continue

            if dest.is_file() and dest.stat().st_size == entry.size:
                try:
                    actual_size, actual_sha = verify_local_file(
                        dest,
                        entry.rel_path,
                        expected_size=entry.size,
                        expected_sha256=entry.expected_sha256,
                        check_parquet=not args.skip_parquet_check,
                    )
                except Exception as exc:
                    print(
                        f"[corrupt existing] {entry.rel_path}: {exc}; removing for re-download",
                        flush=True,
                    )
                    dest.unlink(missing_ok=True)
                else:
                    state_files[entry.rel_path] = {
                        "size": actual_size,
                        "sha256": actual_sha,
                        "revision": plan.pinned_sha,
                        "verified_at": _utc_now(),
                    }
                    atomic_write_json(output_dir / STATE_FILENAME, state)
                    skipped_count += 1
                    continue
            elif dest.exists():
                dest.unlink(missing_ok=True)

            to_download.append(entry)

        if not to_download:
            print(
                f"All {len(all_targets)} selected files already verified in {output_dir}.",
                flush=True,
            )
            if not args.keep_hf_local_cache:
                _cleanup_local_hf_cache(output_dir)
            return 0

        reserved_bytes = _compute_existing_output_bytes(output_dir)
        in_flight_bytes = 0
        budget_stop_reason: str | None = None
        abort_requested = False

        total_pending = len(to_download)
        completed_count = 0

        def process_one(entry: RepoFilePlan) -> tuple[str, int, float]:
            nonlocal reserved_bytes, in_flight_bytes, budget_stop_reason
            dest = _validate_rel_path(entry.rel_path, output_dir)
            needed = 0
            acquired_reservation = False
            try:
                with state_lock:
                    if abort_requested:
                        raise RuntimeError("download aborted due to earlier failure")
                    if budget_stop_reason is not None:
                        raise _BudgetExceeded(budget_stop_reason)
                    on_disk = dest.stat().st_size if dest.is_file() else 0
                    needed = max(0, entry.size - on_disk)
                    free_bytes = _disk_free_bytes(output_dir)
                    available_free = free_bytes - in_flight_bytes
                    if available_free < needed + min_free_bytes:
                        budget_stop_reason = (
                            f"Stopping before {entry.rel_path}: filesystem free space "
                            f"{available_free / GB:.2f} GB < needed {needed / GB:.2f} GB + "
                            f"--min-free-gb {args.min_free_gb:.2f} GB"
                        )
                        raise _BudgetExceeded(budget_stop_reason)
                    if max_total_bytes is not None and reserved_bytes + needed > max_total_bytes:
                        budget_stop_reason = (
                            f"Stopping before {entry.rel_path}: projected total "
                            f"{(reserved_bytes + needed) / GB:.2f} GB > --max-total-gb "
                            f"{args.max_total_gb:.2f} GB"
                        )
                        raise _BudgetExceeded(budget_stop_reason)
                    reserved_bytes += needed
                    in_flight_bytes += needed
                    acquired_reservation = True

                t0 = time.perf_counter()
                try:
                    downloaded_path = _hf_download_with_retries(
                        repo_id=plan.repo_id,
                        rel_path=entry.rel_path,
                        revision=plan.pinned_sha,
                        local_dir=output_dir,
                        token=token,
                        max_retries=args.max_retries,
                    )
                    try:
                        actual_size, actual_sha = verify_local_file(
                            downloaded_path,
                            entry.rel_path,
                            expected_size=entry.size,
                            expected_sha256=entry.expected_sha256,
                            check_parquet=not args.skip_parquet_check,
                        )
                    except Exception:
                        downloaded_path.unlink(missing_ok=True)
                        raise
                except BaseException:
                    dest.unlink(missing_ok=True)
                    if acquired_reservation:
                        with state_lock:
                            reserved_bytes = max(0, reserved_bytes - needed)
                    raise

                elapsed = time.perf_counter() - t0
                with state_lock:
                    state_files[entry.rel_path] = {
                        "size": actual_size,
                        "sha256": actual_sha,
                        "revision": plan.pinned_sha,
                        "verified_at": _utc_now(),
                    }
                    atomic_write_json(output_dir / STATE_FILENAME, state)
                return entry.rel_path, actual_size, elapsed
            finally:
                if acquired_reservation:
                    with state_lock:
                        in_flight_bytes = max(0, in_flight_bytes - needed)

        # Download metadata files first so chunk manifests are always on disk locally.
        metadata_pending = [e for e in to_download if e.is_metadata]
        data_pending = [e for e in to_download if not e.is_metadata]

        for batch in (metadata_pending, data_pending):
            if not batch:
                continue
            max_workers = 1 if batch is metadata_pending else min(args.workers, len(batch))
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futures = [pool.submit(process_one, entry) for entry in batch]
                try:
                    for future in as_completed(futures):
                        try:
                            rel_path, actual_size, elapsed = future.result()
                        except _BudgetExceeded as exc:
                            print(f"[budget] {exc}", flush=True)
                            for pending in futures:
                                pending.cancel()
                            for pending in futures:
                                if not pending.cancelled():
                                    try:
                                        pending.result()
                                    except _BudgetExceeded:
                                        pass
                            return EXIT_BUDGET_REACHED
                        completed_count += 1
                        print(
                            f"[{completed_count:03d}/{total_pending:03d}] {rel_path} "
                            f"({actual_size / 1e6:.1f} MB in {elapsed:.1f}s)",
                            flush=True,
                        )
                except BaseException:
                    with state_lock:
                        abort_requested = True
                    for pending in futures:
                        pending.cancel()
                    raise

        if not args.keep_hf_local_cache:
            _cleanup_local_hf_cache(output_dir)

        print(
            f"Completed: downloaded={completed_count}, skipped_verified={skipped_count}, "
            f"output_gb={_compute_existing_output_bytes(output_dir) / GB:.2f} GB",
            flush=True,
        )
        return 0


class _BudgetExceeded(RuntimeError):
    """Internal control-flow signal when a space or --max-total-gb guardrail trips."""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--repo-id",
        help="Hugging Face dataset repo ID (e.g. TorteLLM/fw2-hq-filtered)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for downloaded dataset files",
    )
    parser.add_argument(
        "--revision",
        default="main",
        help="Git branch/tag/commit on Hugging Face to pin before downloading (default: main)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        help=(
            "Path to a chmod 600 file containing the HF token "
            f"(default fallback: HF_TOKEN env var, then {DEFAULT_TOKEN_FILE})"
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
        help="Temporary HF cache dir for HF_HOME/HF_XET_CACHE (default: $TMPDIR/hf-cache-$USER)",
    )
    parser.add_argument(
        "--chunks",
        help="1-indexed chunk subset to select (e.g. '1,3' or '1-3')",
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
        help="Download at most N data files (useful for smoke tests)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Concurrent download workers (default: 2)",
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
        default=20.0,
        help="Minimum free filesystem space to preserve in GB (1 GB = 10^9 B, default: 20.0)",
    )
    parser.add_argument(
        "--max-total-gb",
        type=float,
        help="Hard cap on total output-dir size in GB (1 GB = 10^9 B) for NFS/Lustre quotas",
    )
    parser.add_argument(
        "--require-finalized",
        action="store_true",
        help="Fail unless top-level manifest.json has status=='completed' and all shards exist",
    )
    parser.add_argument(
        "--verify-existing",
        action="store_true",
        help="Re-verify already-recorded files on disk instead of trusting state metadata",
    )
    parser.add_argument(
        "--skip-parquet-check",
        action="store_true",
        help="Skip PyArrow Parquet footer and 'text' column validation",
    )
    parser.add_argument(
        "--keep-hf-local-cache",
        action="store_true",
        help="Keep <output-dir>/.cache/huggingface after completion",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect repo manifests, chunk status, and sizes without downloading data shards",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Offline integrity audit of files currently in --output-dir",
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


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    return download_dataset(args)


if __name__ == "__main__":
    sys.exit(main())
