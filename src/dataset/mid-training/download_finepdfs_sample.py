"""Download a small, reproducible subset of HuggingFaceFW/finepdfs-edu (ita_Latn) shards.

Saves raw Parquet shards and a pinned manifest under artifacts/mid-training/finepdfs/raw/
so filtering and quality experiments run locally without repeated downloads.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "mid-training" / "finepdfs" / "raw"
DEFAULT_REPO_ID = "HuggingFaceFW/finepdfs-edu"
DEFAULT_SUBDIR = "data/ita_Latn/train"

# Keep HF cache inside artifacts/ so home quotas are never touched.
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "artifacts" / "cache" / "huggingface"))


def _load_hf_token() -> str | None:
    for env_var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(env_var, "").strip()
        if value:
            return value
    token_file = Path.home() / ".secrets" / "hf_token"
    if token_file.is_file():
        value = token_file.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def list_remote_shards(
    repo_id: str = DEFAULT_REPO_ID,
    subdir: str = DEFAULT_SUBDIR,
    revision: str = "main",
    token: str | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Return pinned commit SHA and sorted list of Parquet shard metadata."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(repo_id, revision=revision)
    pinned_sha = info.sha or revision
    entries = api.list_repo_tree(
        repo_id,
        path_in_repo=subdir,
        repo_type="dataset",
        revision=pinned_sha,
        recursive=False,
    )
    shards = sorted(
        (
            {
                "path": item.rfilename,
                "filename": Path(item.rfilename).name,
                "size": item.size,
                "sha256": getattr(getattr(item, "lfs", None), "sha256", None),
            }
            for item in entries
            if getattr(item, "rfilename", "").endswith(".parquet")
        ),
        key=lambda x: x["filename"],
    )
    if not shards:
        raise ValueError(f"No Parquet shards found in {repo_id}/{subdir}@{pinned_sha}")
    return pinned_sha, shards


def select_shards(
    shards: list[dict[str, Any]],
    *,
    num_shards: int,
    indices: list[int] | None,
) -> list[dict[str, Any]]:
    """Select explicit indices or evenly spaced shards across the split."""
    total = len(shards)
    if indices is not None:
        selected = []
        for idx in indices:
            if not 0 <= idx < total:
                raise ValueError(f"Shard index {idx} out of range [0, {total - 1}]")
            selected.append(shards[idx])
        return selected

    if num_shards <= 0:
        raise ValueError("--num-shards must be >= 1")
    if num_shards >= total:
        return list(shards)
    if num_shards == 1:
        return [shards[0]]
    # Evenly spaced across the shard list for representative coverage.
    chosen = sorted({round(i * (total - 1) / (num_shards - 1)) for i in range(num_shards)})
    return [shards[i] for i in chosen]


def download_shard(
    repo_id: str,
    revision: str,
    shard: dict[str, Any],
    output_dir: Path,
    *,
    token: str | None = None,
    force: bool = False,
    show_progress: bool = True,
) -> Path:
    """Download one Parquet shard atomically via streaming HTTP into output_dir."""
    import pyarrow.parquet as pq
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    from tqdm import tqdm

    dest = output_dir / shard["filename"]
    expected_size = shard["size"]
    if dest.is_file() and not force:
        if expected_size is None or dest.stat().st_size == expected_size:
            pq.ParquetFile(dest)  # Verify readable footer
            return dest

    output_dir.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".parquet.part")
    offset = part.stat().st_size if (part.is_file() and not force) else 0
    if force and part.exists():
        part.unlink()
        offset = 0

    url = hf_hub_url(repo_id, shard["path"], repo_type="dataset", revision=revision)
    headers = build_hf_headers(token=token)
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    mode = "ab" if offset > 0 else "wb"
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as resp:
        resp.raise_for_status()
        if offset > 0 and resp.status_code != 206:
            offset = 0
            mode = "wb"
        with (
            part.open(mode) as fh,
            tqdm(
                total=expected_size,
                initial=offset,
                unit="B",
                unit_scale=True,
                desc=shard["filename"],
                disable=not show_progress,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                if chunk:
                    fh.write(chunk)
                    pbar.update(len(chunk))
            fh.flush()
            os.fsync(fh.fileno())

    if expected_size is not None and part.stat().st_size != expected_size:
        raise IOError(
            f"Incomplete download for {shard['filename']}: "
            f"got {part.stat().st_size} bytes, expected {expected_size}"
        )
    pq.ParquetFile(part)  # Verify complete Parquet footer before publishing
    part.replace(dest)
    return dest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--subdir", default=DEFAULT_SUBDIR)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--num-shards",
        type=int,
        default=2,
        help="number of evenly spaced shards to download (default: 2)",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default=None,
        help="optional comma-separated shard indices (overrides --num-shards), e.g. '0,5'",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="list available remote shards and sizes without downloading",
    )
    parser.add_argument("--force", action="store_true", help="re-download existing shards")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    token = _load_hf_token()
    pinned_sha, shards = list_remote_shards(
        repo_id=args.repo_id,
        subdir=args.subdir,
        revision=args.revision,
        token=token,
    )
    total_bytes = sum(s["size"] or 0 for s in shards)
    print(
        f"{args.repo_id}/{args.subdir} @ {pinned_sha[:12]}: "
        f"{len(shards)} shards, {total_bytes / 1e9:.2f} GB total"
    )

    if args.list_only:
        for i, s in enumerate(shards):
            mb = (s["size"] or 0) / 1e6
            print(f"  [{i:3d}] {s['filename']} ({mb:7.1f} MB)")
        return 0

    indices = (
        [int(x.strip()) for x in args.indices.split(",") if x.strip()]
        if args.indices is not None
        else None
    )
    chosen = select_shards(shards, num_shards=args.num_shards, indices=indices)
    chosen_bytes = sum(s["size"] or 0 for s in chosen)
    print(
        f"Selected {len(chosen)} shard(s) ({chosen_bytes / 1e6:.1f} MB) -> {args.output_dir}"
    )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict[str, Any]] = []
    for shard in chosen:
        local_path = download_shard(
            args.repo_id,
            pinned_sha,
            shard,
            output_dir,
            token=token,
            force=args.force,
        )
        downloaded.append({**shard, "local_file": local_path.name})

    manifest = {
        "repo_id": args.repo_id,
        "subdir": args.subdir,
        "pinned_sha": pinned_sha,
        "total_remote_shards": len(shards),
        "total_remote_bytes": total_bytes,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "shards": downloaded,
    }
    manifest_path = output_dir / "manifest.json"
    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_manifest.replace(manifest_path)
    print(f"Saved manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
