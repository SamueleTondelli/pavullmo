"""Upload filtered mid-training Parquet datasets to Hugging Face under TorteLLM.

Generates a Hugging Face dataset card (README.md with YAML data_files metadata)
and SHA-256 manifest.json locally, then uploads shards under data/*.parquet
plus README.md and manifest.json to the target dataset repository.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FINEPDFS_DIR = PROJECT_ROOT / "artifacts" / "mid-training" / "finepdfs" / "filtered_docling_edu15"
WIKIPEDIA_DIR = PROJECT_ROOT / "artifacts" / "mid-training" / "wikipedia" / "filtered_min512"

PRESETS: dict[str, dict[str, Any]] = {
    "finepdfs": {
        "local_dir": FINEPDFS_DIR,
        "repo_id": "TorteLLM/finepdfs-edu-ita-midtrain",
        "title": "FinePDFs-Edu Italian (Filtered for Mid-Training)",
        "license": "odc-by",
        "upstream_note": (
            "Filtered subset of `HuggingFaceFW/finepdfs-edu` (`ita_Latn`, `train`) "
            "prepared for Italian mid-training and context-length extension."
        ),
    },
    "wikipedia": {
        "local_dir": WIKIPEDIA_DIR,
        "repo_id": "TorteLLM/wikipedia-ita-midtrain",
        "title": "Italian Wikipedia 20231101 (Filtered for Mid-Training)",
        "license": "cc-by-sa-4.0",
        "upstream_note": (
            "Filtered and tail-cleaned subset of `wikimedia/wikipedia` (`20231101.it`, `train`) "
            "prepared for Italian mid-training and context-length extension."
        ),
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(local_dir: Path, repo_id: str) -> dict[str, Any]:
    summary_path = local_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"summary.json not found in {local_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    shards_dir = local_dir / "shards"
    reports_dir = local_dir / "reports"
    shard_files = sorted(p for p in shards_dir.glob("*.parquet") if p.is_file())
    if not shard_files:
        raise FileNotFoundError(f"No .parquet shards found in {shards_dir}")

    files: list[dict[str, Any]] = []
    for shard_path in shard_files:
        pf = pq.ParquetFile(shard_path)
        rep_path = reports_dir / f"{shard_path.stem}.json"
        rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.is_file() else {}
        files.append(
            {
                "path": f"data/{shard_path.name}",
                "size": shard_path.stat().st_size,
                "sha256": sha256_file(shard_path),
                "rows": pf.metadata.num_rows,
                "sp_tokens": rep.get("accepted_sp_tokens"),
                "text_bytes": rep.get("accepted_text_bytes"),
            }
        )

    manifest = {
        "repo_id": repo_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "repo_id": summary["repo_id"],
            "subdir": summary["subdir"],
            "pinned_sha": summary["pinned_sha"],
        },
        "tokenizer_used_for_counts": summary.get("tokenizer"),
        "filter_config": summary["config"],
        "totals": summary["totals"],
        "rejections": summary.get("rejections", {}),
        "files": files,
    }
    return manifest


def build_readme(
    manifest: dict[str, Any],
    *,
    title: str,
    license_id: str,
    upstream_note: str,
) -> str:
    totals = manifest["totals"]
    source = manifest["source"]
    cfg = manifest["filter_config"]
    files = manifest["files"]
    total_parquet_bytes = sum(f["size"] for f in files)

    lines = [
        "---",
        "language:",
        "- it",
        f"license: {license_id}",
        "task_categories:",
        "- text-generation",
        "configs:",
        "- config_name: default",
        "  data_files:",
        "  - split: train",
        "    path: data/*.parquet",
        "---",
        "",
        f"# {title}",
        "",
        upstream_note,
        "",
        "## Provenance & Totals",
        "",
        f"- **Upstream:** `{source['repo_id']}` (`{source['subdir']}` @ `{source['pinned_sha'][:12]}`)",
        f"- **Shards:** {len(files)} Parquet files under `data/` ({total_parquet_bytes / 1e6:.1f} MB total, zstd)",
        f"- **Documents:** {totals['accepted_docs']:,} / {totals['raw_docs']:,} ({totals['doc_retention_pct']}%)",
        f"- **Pure UTF-8 text:** {totals['accepted_text_bytes'] / 1e6:.1f} MB",
        f"- **Tokens (`production_16k` 16,384 BPE):** **{totals['accepted_sp_tokens']:,}** "
        f"({totals['accepted_sp_tokens'] / 1e6:.2f}M, {totals['bytes_per_sp_token']} B/tok)",
        f"- **Long-doc tokens:** `>=1024`: **{totals['ge_1024_tokens'] / 1e6:.2f}M** | "
        f"`>=2048`: **{totals['ge_2048_tokens'] / 1e6:.2f}M** | "
        f"`>=4096`: **{totals['ge_4096_tokens'] / 1e6:.2f}M**",
        "",
        "## Filtering Configuration",
        "",
        "```json",
        json.dumps(cfg, indent=2),
        "```",
        "",
        "## Schema",
        "",
        "Raw text is stored in the `text` column alongside per-document quality and length metadata "
        "(including `sp_token_count` for easy length-based upsampling at mix/tokenization time).",
        "",
        "See `manifest.json` for per-shard SHA-256 checksums, byte sizes, and row/token counts.",
        "",
    ]
    return "\n".join(lines)


def prepare_metadata(preset_name: str, local_dir: Path, repo_id: str) -> tuple[Path, Path]:
    preset = PRESETS[preset_name]
    manifest = build_manifest(local_dir, repo_id)
    readme = build_readme(
        manifest,
        title=preset["title"],
        license_id=preset["license"],
        upstream_note=preset["upstream_note"],
    )
    upload_meta_dir = local_dir / "hf_metadata"
    upload_meta_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = upload_meta_dir / "manifest.json"
    readme_path = upload_meta_dir / "README.md"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    readme_path.write_text(readme, encoding="utf-8")
    return readme_path, manifest_path


def upload_dataset(
    preset_name: str,
    *,
    local_dir: Path,
    repo_id: str,
    private: bool = True,
    prepare_only: bool = False,
) -> None:
    readme_path, manifest_path = prepare_metadata(preset_name, local_dir, repo_id)
    shards_dir = local_dir / "shards"
    shard_count = len(list(shards_dir.glob("*.parquet")))
    print(
        f"[{preset_name}] Prepared {readme_path.name} and {manifest_path.name} "
        f"for {repo_id} ({shard_count} shards, private={private})",
        flush=True,
    )
    if prepare_only:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    operations = [
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
        CommitOperationAdd(path_in_repo="manifest.json", path_or_fileobj=str(manifest_path)),
    ]
    for shard_path in sorted(shards_dir.glob("*.parquet")):
        operations.append(
            CommitOperationAdd(
                path_in_repo=f"data/{shard_path.name}",
                path_or_fileobj=str(shard_path),
            )
        )

    print(
        f"[{preset_name}] Uploading {len(operations)} files to https://huggingface.co/datasets/{repo_id} ...",
        flush=True,
    )
    commit = api.create_commit(
        repo_id=repo_id,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Upload filtered {preset_name} mid-training Parquet shards ({shard_count} files)",
    )
    print(f"[{preset_name}] Uploaded! Commit: {commit.commit_url}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="+",
        choices=("finepdfs", "wikipedia", "all"),
        help="dataset preset(s) to upload",
    )
    parser.add_argument("--public", action="store_true", help="create public repo instead of private")
    parser.add_argument("--prepare-only", action="store_true", help="generate README/manifest locally without uploading")
    parser.add_argument("--repo-id", type=str, default=None, help="override repo_id (only with a single target)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    targets = ["finepdfs", "wikipedia"] if "all" in args.targets else list(dict.fromkeys(args.targets))
    if args.repo_id and len(targets) != 1:
        raise ValueError("--repo-id can only be used with a single target")

    for name in targets:
        preset = PRESETS[name]
        repo_id = args.repo_id or preset["repo_id"]
        upload_dataset(
            name,
            local_dir=preset["local_dir"],
            repo_id=repo_id,
            private=not args.public,
            prepare_only=args.prepare_only,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
