"""Unit tests for safe, resumable Hugging Face dataset downloads."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.dataset import download_hf_dataset as dl


def _parquet_bytes(texts: list[str]) -> bytes:
    table = pa.table({"text": texts, "language_score": [0.99] * len(texts)})
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _FakeHubRepo:
    """In-memory fake Hugging Face dataset repo supporting HfApi + hf_hub_download."""

    def __init__(
        self,
        *,
        sha: str = "a" * 40,
        finalized: bool = True,
        shard_blobs: dict[str, bytes] | None = None,
        use_lfs_hashes: bool = True,
    ) -> None:
        self.sha = sha
        self.files: dict[str, bytes] = {}
        self.use_lfs_hashes = use_lfs_hashes
        self.download_calls: list[str] = []

        if shard_blobs is None:
            shard_blobs = {
                "data/000_00000.parquet": _parquet_bytes(["ciao mondo uno", "testo italiano due"]),
                "data/000_00001.parquet": _parquet_bytes(["altro testo valido", "quattro parole qui"]),
                "data/000_00002.parquet": _parquet_bytes(["terzo shard chunk due", "ancora italiano"]),
            }

        chunk1_shards = [p for p in sorted(shard_blobs) if p.endswith(("00000.parquet", "00001.parquet"))]
        chunk2_shards = [p for p in sorted(shard_blobs) if p not in chunk1_shards]

        for rel_path, blob in shard_blobs.items():
            self.files[rel_path] = blob

        chunk1_manifest = {
            "status": "completed",
            "chunk": 1,
            "num_chunks": 2,
            "assigned_shards": [f"ita_Latn/{Path(p).name}" for p in chunk1_shards],
            "completed_shards": {
                Path(p).name: {
                    "output_sha256": _sha256_bytes(shard_blobs[p]),
                    "output_bytes": len(shard_blobs[p]),
                }
                for p in chunk1_shards
            },
        }
        chunk2_manifest = {
            "status": "completed" if finalized else "running",
            "chunk": 2,
            "num_chunks": 2,
            "assigned_shards": [f"ita_Latn/{Path(p).name}" for p in chunk2_shards],
            "completed_shards": {
                Path(p).name: {
                    "output_sha256": _sha256_bytes(shard_blobs[p]),
                    "output_bytes": len(shard_blobs[p]),
                }
                for p in chunk2_shards
            },
        }
        self.files["runs/chunk-01/manifest.json"] = (
            json.dumps(chunk1_manifest, indent=2).encode("utf-8")
        )
        self.files["runs/chunk-02/manifest.json"] = (
            json.dumps(chunk2_manifest, indent=2).encode("utf-8")
        )
        if finalized:
            self.files["manifest.json"] = json.dumps(
                {"status": "completed", "num_chunks": 2}, indent=2
            ).encode("utf-8")
        self.files["README.md"] = b"# Fake FW2-HQ Filtered\n"

    def make_api(self):
        repo = self

        class FakeApi:
            def __init__(self, *args, **kwargs):
                pass

            def dataset_info(self, repo_id, *, revision=None, token=None):
                return SimpleNamespace(id=repo_id, sha=repo.sha)

            def list_repo_tree(self, repo_id, *, repo_type=None, revision=None, recursive=False, token=None):
                entries = [SimpleNamespace(path="data")]
                for rel_path, blob in sorted(repo.files.items()):
                    lfs = (
                        SimpleNamespace(sha256=_sha256_bytes(blob))
                        if repo.use_lfs_hashes
                        else None
                    )
                    entries.append(SimpleNamespace(path=rel_path, size=len(blob), lfs=lfs))
                return entries

        return FakeApi

    def make_download(self, *, override_blobs: dict[str, bytes] | None = None, create_local_cache: bool = False):
        repo = self
        overrides = override_blobs or {}

        def fake_hf_hub_download(
            repo_id,
            filename,
            *,
            repo_type=None,
            revision=None,
            local_dir=None,
            token=None,
            **kwargs,
        ):
            repo.download_calls.append(filename)
            blob = overrides.get(filename, repo.files[filename])
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
            if create_local_cache:
                cache_marker = Path(local_dir) / ".cache" / "huggingface" / "download" / f"{filename}.metadata"
                cache_marker.parent.mkdir(parents=True, exist_ok=True)
                cache_marker.write_text("cached", encoding="utf-8")
            return str(dest)

        return fake_hf_hub_download


class DownloadHfDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.cache_dir = self.root / "scratch_cache"

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_token_file_permissions_and_env_precedence(self) -> None:
        secret = "hf_secret_do_not_leak_12345"
        token_path = self.root / "hf_token"
        token_path.write_text(f"{secret}\n", encoding="utf-8")
        os.chmod(token_path, 0o644)

        with self.assertRaises(PermissionError):
            dl.load_token_from_file(token_path)

        os.chmod(token_path, 0o600)
        self.assertEqual(dl.load_token_from_file(token_path), secret)

        # HF_TOKEN takes precedence when --token-file is omitted.
        fake_home = self.root / "fake_home"
        (fake_home / ".secrets").mkdir(parents=True)
        default_token = fake_home / ".secrets" / "hf_token"
        default_token.write_text("hf_default_file_token\n", encoding="utf-8")
        os.chmod(default_token, 0o600)

        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ, {"HF_TOKEN": "hf_env_token"}, clear=False
        ):
            self.assertEqual(dl.resolve_token(None), "hf_env_token")

        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ, {"HF_TOKEN": "", "HUGGING_FACE_HUB_TOKEN": ""}, clear=False
        ):
            self.assertEqual(dl.resolve_token(None), "hf_default_file_token")

        # Confirm token never lands in .download_state.json
        repo = _FakeHubRepo()
        out_dir = self.root / "out_token"
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ):
            rc = dl.main(
                [
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--token-file", str(token_path),
                    "--cache-dir", str(self.cache_dir),
                    "--min-free-gb", "0",
                    "--limit-files", "1",
                ]
            )
        self.assertEqual(rc, 0)
        state_text = (out_dir / dl.STATE_FILENAME).read_text(encoding="utf-8")
        self.assertNotIn(secret, state_text)

    def test_dry_run_is_read_only_and_reports_chunks(self) -> None:
        repo = _FakeHubRepo()
        out_dir = self.root / "does_not_exist_yet"
        buf = io.StringIO()
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ), patch("sys.stdout", buf):
            rc = dl.main(
                [
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--cache-dir", str(self.cache_dir),
                    "--dry-run",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertFalse(out_dir.exists())
        report = json.loads(buf.getvalue())
        self.assertEqual(report["pinned_sha"], repo.sha)
        self.assertTrue(report["finalized"])
        self.assertEqual(report["selected_data_files"], 3)
        self.assertEqual(report["chunks"]["01"]["selected_repo_shards"], 2)
        self.assertEqual(report["chunks"]["02"]["selected_repo_shards"], 1)

    def test_require_finalized_blocks_incomplete_repo(self) -> None:
        repo = _FakeHubRepo(finalized=False)
        out_dir = self.root / "unfinalized"
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ):
            with self.assertRaisesRegex(ValueError, "not finalized"):
                dl.main(
                    [
                        "--repo-id", "TorteLLM/fw2-hq-filtered",
                        "--output-dir", str(out_dir),
                        "--cache-dir", str(self.cache_dir),
                        "--require-finalized",
                    ]
                )
        self.assertFalse((out_dir / "data").exists())

    def test_chunks_limit_resume_cache_cleanup_and_verify_only(self) -> None:
        repo = _FakeHubRepo()
        out_dir = self.root / "resumable"

        # First pass: chunk 1, limit 1 file.
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download(create_local_cache=True)
        ):
            rc = dl.main(
                [
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--cache-dir", str(self.cache_dir),
                    "--min-free-gb", "0",
                    "--chunks", "1",
                    "--limit-files", "1",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertTrue((out_dir / "data/000_00000.parquet").is_file())
        self.assertFalse((out_dir / "data/000_00001.parquet").exists())
        self.assertFalse((out_dir / "data/000_00002.parquet").exists())
        self.assertFalse((out_dir / ".cache").exists())

        # Second pass: chunk 1 without limit; shard 00000 must be skipped!
        repo.download_calls.clear()
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download(create_local_cache=True)
        ):
            rc = dl.main(
                [
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--cache-dir", str(self.cache_dir),
                    "--min-free-gb", "0",
                    "--chunks", "1",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertNotIn("data/000_00000.parquet", repo.download_calls)
        self.assertIn("data/000_00001.parquet", repo.download_calls)
        self.assertFalse((out_dir / "data/000_00002.parquet").exists())
        self.assertFalse((out_dir / ".cache").exists())

        # Offline --verify-only passes with zero network imports/calls.
        rc_verify = dl.main(
            [
                "--output-dir", str(out_dir),
                "--cache-dir", str(self.cache_dir),
                "--chunks", "1",
                "--verify-only",
            ]
        )
        self.assertEqual(rc_verify, 0)

        # Tamper with shard 00000 -> --verify-only must fail.
        shard0 = out_dir / "data/000_00000.parquet"
        raw = bytearray(shard0.read_bytes())
        raw[len(raw) // 2] ^= 0xFF
        shard0.write_bytes(bytes(raw))

        rc_tampered = dl.main(
            [
                "--output-dir", str(out_dir),
                "--cache-dir", str(self.cache_dir),
                "--chunks", "1",
                "--verify-only",
            ]
        )
        self.assertEqual(rc_tampered, 1)

    def test_corrupted_download_is_quarantined_and_deleted(self) -> None:
        # Case A: wrong bytes -> SHA-256 mismatch -> deleted.
        repo = _FakeHubRepo()
        out_dir = self.root / "corrupt_sha"
        valid_bytes = repo.files["data/000_00000.parquet"]
        bad_same_size = b"X" * len(valid_bytes)
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download",
            repo.make_download(override_blobs={"data/000_00000.parquet": bad_same_size}),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                dl.main(
                    [
                        "--repo-id", "TorteLLM/fw2-hq-filtered",
                        "--output-dir", str(out_dir),
                        "--cache-dir", str(self.cache_dir),
                        "--min-free-gb", "0",
                        "--limit-files", "1",
                    ]
                )
        self.assertFalse((out_dir / "data/000_00000.parquet").exists())

        # Case B: non-Parquet bytes when repo omits LFS & chunk hashes -> Parquet footer check catches & deletes.
        bad_payload = b"not-a-parquet-file" * 100
        simple_repo = _FakeHubRepo(
            shard_blobs={"data/000_00000.parquet": bad_payload},
            use_lfs_hashes=False,
        )
        # Drop chunk manifest sha so only size + Parquet check apply.
        simple_repo.files["runs/chunk-01/manifest.json"] = json.dumps(
            {"status": "completed", "chunk": 1, "assigned_shards": ["000_00000.parquet"], "completed_shards": {}}
        ).encode("utf-8")
        out_dir_pq = self.root / "corrupt_parquet"
        with patch("huggingface_hub.HfApi", simple_repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", simple_repo.make_download()
        ):
            with self.assertRaises(Exception):
                dl.main(
                    [
                        "--repo-id", "TorteLLM/fw2-hq-filtered",
                        "--output-dir", str(out_dir_pq),
                        "--cache-dir", str(self.cache_dir),
                        "--min-free-gb", "0",
                        "--limit-files", "1",
                    ]
                )
        self.assertFalse((out_dir_pq / "data/000_00000.parquet").exists())

    def test_max_total_gb_budget_guardrail(self) -> None:
        # Build 2 shards large enough to isolate a strict --max-total-gb boundary.
        shard_a = _parquet_bytes([
            f"doc a {i} " + hashlib.sha256(f"a-{i}".encode()).hexdigest()
            for i in range(600)
        ])
        shard_b = _parquet_bytes([
            f"doc b {i} " + hashlib.sha256(f"b-{i}".encode()).hexdigest()
            for i in range(600)
        ])
        self.assertGreater(len(shard_a), 20_000)
        repo = _FakeHubRepo(
            shard_blobs={
                "data/000_00000.parquet": shard_a,
                "data/000_00001.parquet": shard_b,
            }
        )
        out_dir = self.root / "budget_cap"
        cap_bytes = len(shard_a) + len(shard_b) - 1000
        # Add room for the tiny JSON/README metadata files.
        cap_bytes += sum(
            len(b) for p, b in repo.files.items() if not p.startswith("data/")
        )
        cap_gb = cap_bytes / dl.GB

        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ):
            rc = dl.main(
                [
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--cache-dir", str(self.cache_dir),
                    "--workers", "1",
                    "--min-free-gb", "0",
                    "--max-total-gb", f"{cap_gb:.9f}",
                ]
            )
        self.assertEqual(rc, dl.EXIT_BUDGET_REACHED)
        self.assertTrue((out_dir / "data/000_00000.parquet").is_file())
        self.assertFalse((out_dir / "data/000_00001.parquet").exists())

    def test_directory_lock_and_lustre_enosys_fallback(self) -> None:
        lock_dir = self.root / "locked_dir"

        with dl.acquire_directory_lock(lock_dir):
            with self.assertRaisesRegex(RuntimeError, "already running"):
                with dl.acquire_directory_lock(lock_dir):
                    pass

        # Simulate Lustre without -o flock (ENOSYS) -> falls back to .download.pidlock.
        with patch.object(
            dl.fcntl,
            "flock",
            side_effect=OSError(errno.ENOSYS, "Function not implemented"),
        ):
            with dl.acquire_directory_lock(lock_dir):
                self.assertTrue((lock_dir / dl.PIDLOCK_FILENAME).is_file())
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    with dl.acquire_directory_lock(lock_dir):
                        pass
                # Contention must NOT delete the live holder's PID lockfile.
                self.assertTrue((lock_dir / dl.PIDLOCK_FILENAME).is_file())
                with self.assertRaisesRegex(RuntimeError, "already exists"):
                    with dl.acquire_directory_lock(lock_dir):
                        pass
                self.assertTrue((lock_dir / dl.PIDLOCK_FILENAME).is_file())
            self.assertFalse((lock_dir / dl.PIDLOCK_FILENAME).exists())

    def test_parse_chunks_spec_and_cache_redirection(self) -> None:
        self.assertEqual(dl.parse_chunks_spec("3,1,5-6,3"), [1, 3, 5, 6])
        for bad in ("", "0", "4-2", "1,abc", "1-2-3"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                dl.parse_chunks_spec(bad)

        fake_home = self.root / "home_dir"
        fake_home.mkdir()
        tmp_scratch = self.root / "nvme_tmp"
        with patch.object(Path, "home", return_value=fake_home), patch.dict(
            os.environ,
            {"HF_HOME": str(fake_home / ".cache/huggingface"), "TMPDIR": str(tmp_scratch)},
            clear=False,
        ):
            chosen = dl.configure_hf_cache(None)
            self.assertFalse(dl._is_relative_to(chosen, fake_home))
            self.assertEqual(Path(os.environ["HF_XET_CACHE"]), chosen / "xet")

    def test_verify_only_detects_deleted_tracked_shard_and_unpadded_chunk_manifest(self) -> None:
        repo = _FakeHubRepo()
        # Rename chunk-01 manifest to unpadded chunk-1/manifest.json to test dynamic discovery.
        c1_bytes = repo.files.pop("runs/chunk-01/manifest.json")
        repo.files["runs/chunk-1/manifest.json"] = c1_bytes
        out_dir = self.root / "verify_deleted"

        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ):
            rc = dl.main([
                "--repo-id", "TorteLLM/fw2-hq-filtered",
                "--output-dir", str(out_dir),
                "--cache-dir", str(self.cache_dir),
                "--workers", "1",
                "--min-free-gb", "0",
            ])
        self.assertEqual(rc, 0)

        # Delete a tracked shard on disk: --verify-only must fail even when another shard exists.
        (out_dir / "data/000_00000.parquet").unlink()
        rc_missing = dl.main([
            "--output-dir", str(out_dir),
            "--cache-dir", str(self.cache_dir),
            "--verify-only",
            "--require-finalized",
        ])
        self.assertEqual(rc_missing, 1)

    def test_corrupt_existing_shard_is_not_double_counted_in_max_total_gb(self) -> None:
        repo = _FakeHubRepo()
        out_dir = self.root / "corrupt_rescan"
        out_dir.mkdir(parents=True)
        shard_rel = "data/000_00000.parquet"
        # Same size as expected, but corrupted bytes so pre-scan unlinks it before reservation.
        (out_dir / "data").mkdir(parents=True)
        (out_dir / shard_rel).write_bytes(b"X" * len(repo.files[shard_rel]))

        exact_total = sum(len(b) for b in repo.files.values())
        # Cap above (exact_total + small state JSON) but strictly below (exact_total + corrupt shard size).
        cap_bytes = exact_total + len(repo.files[shard_rel]) // 2
        cap_gb = cap_bytes / dl.GB

        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", repo.make_download()
        ):
            rc = dl.main([
                "--repo-id", "TorteLLM/fw2-hq-filtered",
                "--output-dir", str(out_dir),
                "--cache-dir", str(self.cache_dir),
                "--workers", "1",
                "--min-free-gb", "0",
                "--max-total-gb", f"{cap_gb:.9f}",
            ])
        self.assertEqual(rc, 0)

    def test_in_flight_bytes_enforces_min_free_gb_across_concurrent_workers(self) -> None:
        import threading

        blob = _parquet_bytes(["testo valido uno", "testo valido due"])
        repo = _FakeHubRepo(
            shard_blobs={
                "data/000_00000.parquet": blob,
                "data/000_00001.parquet": blob,
                "data/000_00002.parquet": blob,
            }
        )
        out_dir = self.root / "inflight_budget"
        base_download = repo.make_download()
        entered = threading.Event()
        release = threading.Event()
        data_downloads = 0
        lock = threading.Lock()

        def gated_download(**kwargs):
            nonlocal data_downloads
            if kwargs["filename"].startswith("data/"):
                with lock:
                    data_downloads += 1
                    first = data_downloads == 1
                if first:
                    entered.set()
                    release.wait(timeout=2)
            return base_download(**kwargs)

        def fake_free(_path):
            # Enough for ~1.5 shards, never enough for 2 simultaneous in-flight shards.
            return int(len(blob) * 1.5)

        def async_release():
            if entered.wait(timeout=2):
                # Allow worker 2 time to hit state_lock while worker 1 is still in-flight.
                import time
                time.sleep(0.05)
                release.set()

        t = threading.Thread(target=async_release, daemon=True)
        t.start()
        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", gated_download
        ), patch.object(dl, "_disk_free_bytes", side_effect=fake_free):
            rc = dl.main([
                "--repo-id", "TorteLLM/fw2-hq-filtered",
                "--output-dir", str(out_dir),
                "--cache-dir", str(self.cache_dir),
                "--workers", "2",
                "--min-free-gb", "0",
            ])
        t.join(timeout=2)
        self.assertEqual(rc, dl.EXIT_BUDGET_REACHED)
        self.assertEqual(data_downloads, 1)

    def test_non_budget_worker_error_cancels_remaining_queued_shards(self) -> None:
        import threading

        blob = _parquet_bytes(["uno", "due"])
        repo = _FakeHubRepo(
            shard_blobs={
                f"data/000_{i:05d}.parquet": blob for i in range(6)
            }
        )
        out_dir = self.root / "cancel_on_err"
        base_download = repo.make_download()
        started: list[str] = []
        started_lock = threading.Lock()
        first_failed = threading.Event()

        def failing_download(**kwargs):
            fname = kwargs["filename"]
            if fname.startswith("data/"):
                with started_lock:
                    started.append(fname)
                    idx = len(started)
                if idx == 1:
                    first_failed.set()
                    raise ValueError("simulated hash failure")
                first_failed.wait(timeout=2)
                import time
                time.sleep(0.05)
            return base_download(**kwargs)

        with patch("huggingface_hub.HfApi", repo.make_api()), patch(
            "huggingface_hub.hf_hub_download", failing_download
        ):
            with self.assertRaisesRegex(ValueError, "simulated hash failure"):
                dl.main([
                    "--repo-id", "TorteLLM/fw2-hq-filtered",
                    "--output-dir", str(out_dir),
                    "--cache-dir", str(self.cache_dir),
                    "--workers", "2",
                    "--min-free-gb", "0",
                    "--max-retries", "1",
                ])
        # Queued shards beyond the initial 2 in-flight slots must not have all run.
        self.assertLess(len(started), 6)


if __name__ == "__main__":
    unittest.main()
