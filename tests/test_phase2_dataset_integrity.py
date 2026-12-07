"""Phase 2 regression tests for dataset integrity, volume validation, cleanup, and Curiosity scripts."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import tomllib
import unittest
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from src.dataset import (
    build_dataset,
    clean_dataset,
    create_modal_volume,
    document_pool,
    extra_dataset,
    language_quality,
    production_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]


class MetadataValidationAndDocIdTests(unittest.TestCase):
    def test_build_dataset_rejects_bool_nan_and_inf_scores(self):
        source = build_dataset.SOURCES["fineweb2"]
        counters: dict[str, int] = {}
        rows = [
            {"text": "Testo valido ma punteggio booleano.", "language": "ita", "language_score": True},
            {"text": "Testo valido ma punteggio NaN.", "language": "ita", "language_score": float("nan")},
            {"text": "Testo valido ma punteggio infinito.", "language": "ita", "language_score": float("inf")},
            {"text": "Testo italiano accettato regolarmente.", "language": "ita", "language_score": 0.99},
        ]
        accepted = list(
            build_dataset.iter_accepted_documents(
                rows,
                source,
                min_language_score=0.98,
                counters=counters,
            )
        )
        self.assertEqual(len(accepted), 1)
        self.assertEqual(counters["documents_accepted"], 1)
        self.assertEqual(counters["rejected_language_score"], 3)

    def test_clean_and_production_reject_bool_nan_and_inf_scores(self):
        for mod in (clean_dataset, production_pipeline):
            for key, field, good_lang in (
                ("web", "language", "ita"),
                ("edu_pdf", "full_doc_lid", "ita_Latn"),
            ):
                score_field = "language_score" if key == "web" else "full_doc_lid_score"
                spec = mod.SOURCES[key]
                for bad_score in (True, False, float("nan"), float("inf"), float("-inf")):
                    counters: Counter[str] = Counter()
                    passed = mod.source_metadata_passes(
                        spec,
                        {field: good_lang, score_field: bad_score},
                        counters,
                    )
                    self.assertFalse(passed, (mod.__name__, key, bad_score))
                    self.assertEqual(counters["rejected_language"], 1)
                counters = Counter()
                self.assertTrue(
                    mod.source_metadata_passes(spec, {field: good_lang, score_field: 0.99}, counters)
                )

    def test_verified_raw_rows_preserves_canonical_doc_id_without_double_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            source_dir = raw_dir / "web"
            source_dir.mkdir(parents=True)
            schema = pa.schema([
                ("document_id", pa.string()),
                ("text", pa.string()),
                ("metadata_json", pa.string()),
            ])
            pq.write_table(
                pa.Table.from_pylist(
                    [{"document_id": "web:text:abc123", "text": "Ciao mondo italiano.", "metadata_json": "{}"}],
                    schema=schema,
                ),
                source_dir / "sample.parquet",
            )
            rows = list(clean_dataset.verified_raw_rows(raw_dir, "web"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(clean_dataset.stable_document_id(clean_dataset.SOURCES["web"], rows[0]), "web:text:abc123")


class ChunkingAndZeroChunkTests(unittest.TestCase):
    def test_paragraph_chunks_resets_added_size_after_flush_and_zero_chunks_not_counted(self):
        for mod in (clean_dataset, production_pipeline):
            text = ("a" * 10) + "\n\n" + ("b" * 10) + "\n\n" + ("c" * 8)
            chunks = mod.paragraph_chunks(text, max_characters=20)
            self.assertEqual(chunks, ["a" * 10, ("b" * 10) + "\n\n" + ("c" * 8)])

            short_chunks_doc = (
                "Parola italiana lunga "
                + (" " * 120)
                + "con lettere valide per passare il filtro ma spazi interni collassati sotto soglia."
            )
            self.assertGreaterEqual(len(short_chunks_doc), mod.MIN_CHARACTERS)
            counters: Counter[str] = Counter()
            emitted = list(mod.accepted_chunks(mod.SOURCES["wiki"], {"text": short_chunks_doc}, counters))
            self.assertEqual(emitted, [])
            self.assertEqual(counters["documents_accepted"], 0)
            self.assertEqual(counters["rejected_short"], 1)


class MaterializeResumeTests(unittest.TestCase):
    def test_resume_validates_signature_checksum_and_inventory_and_strips_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "docs"
            tmp_dir = root / ".docs.tmp"

            targets = {"train": {"web": 64, "wiki": 64}}
            available_mixes = {"balanced": {"web": 0.5, "wiki": 0.5}}

            def fake_chunks_partial(source, *, partition, holdout_permille, seed, buffer_size, counters):
                if source.key == "web":
                    yield "doc-web-1", "Paragrafo italiano web uno abbastanza lungo da superare la soglia minima."
                    return
                raise RuntimeError("injected interruption on wiki")

            with patch("src.dataset.production_pipeline.iter_partition_chunks", side_effect=fake_chunks_partial):
                with self.assertRaisesRegex(RuntimeError, "injected interruption"):
                    production_pipeline.materialize_documents(
                        output_dir=out_dir,
                        byte_targets=targets,
                        shard_bytes=1024,
                        holdout_permille=20,
                        seed=42,
                        buffer_size=100,
                        overwrite=False,
                        resume=False,
                        available_mixes=available_mixes,
                    )

            checkpoint_path = tmp_dir / "train" / "web" / ".complete.json"
            self.assertTrue(checkpoint_path.is_file())
            self.assertIn("resume_signature", json.loads(checkpoint_path.read_text(encoding="utf-8")))

            def fake_chunks_finish(source, *, partition, holdout_permille, seed, buffer_size, counters):
                if source.key == "wiki":
                    yield "doc-wiki-1", "Paragrafo italiano wiki uno abbastanza lungo da superare la soglia minima."
                    return
                raise AssertionError("completed web source should have been reused from checkpoint")

            # Mismatched seed/holdout_permille/buffer_size must fail resume.
            for bad_kwargs in (
                {"seed": 99},
                {"holdout_permille": 30},
                {"buffer_size": 200},
            ):
                with self.subTest(bad_kwargs=bad_kwargs), patch(
                    "src.dataset.production_pipeline.iter_partition_chunks", side_effect=fake_chunks_finish
                ), self.assertRaisesRegex(ValueError, "resume parameters changed"):
                    production_pipeline.materialize_documents(
                        output_dir=out_dir,
                        byte_targets=targets,
                        shard_bytes=1024,
                        holdout_permille=bad_kwargs.get("holdout_permille", 20),
                        seed=bad_kwargs.get("seed", 42),
                        buffer_size=bad_kwargs.get("buffer_size", 100),
                        overwrite=False,
                        resume=True,
                        available_mixes=available_mixes,
                    )

            # Unexpected extra file must fail resume.
            extra_file = tmp_dir / "train" / "web" / "stray.parquet"
            extra_file.write_bytes(b"extra")
            with patch("src.dataset.production_pipeline.iter_partition_chunks", side_effect=fake_chunks_finish), \
                    self.assertRaisesRegex(ValueError, "inventory mismatch"):
                production_pipeline.materialize_documents(
                    output_dir=out_dir,
                    byte_targets=targets,
                    shard_bytes=1024,
                    holdout_permille=20,
                    seed=42,
                    buffer_size=100,
                    overwrite=False,
                    resume=True,
                    available_mixes=available_mixes,
                )
            extra_file.unlink()

            # Corrupt shard bytes must fail SHA-256 check on resume.
            shard_file = tmp_dir / "train" / "web" / "part-00000.parquet"
            original_shard_bytes = shard_file.read_bytes()
            shard_file.write_bytes(b"corrupted" + original_shard_bytes[9:])
            with patch("src.dataset.production_pipeline.iter_partition_chunks", side_effect=fake_chunks_finish), \
                    self.assertRaisesRegex(ValueError, "checksum mismatch"):
                production_pipeline.materialize_documents(
                    output_dir=out_dir,
                    byte_targets=targets,
                    shard_bytes=1024,
                    holdout_permille=20,
                    seed=42,
                    buffer_size=100,
                    overwrite=False,
                    resume=True,
                    available_mixes=available_mixes,
                )
            shard_file.write_bytes(original_shard_bytes)

            # Intact resume succeeds and strips resume_signature from published manifest.json.
            with patch("src.dataset.production_pipeline.iter_partition_chunks", side_effect=fake_chunks_finish):
                production_pipeline.materialize_documents(
                    output_dir=out_dir,
                    byte_targets=targets,
                    shard_bytes=1024,
                    holdout_permille=20,
                    seed=42,
                    buffer_size=100,
                    overwrite=False,
                    resume=True,
                    available_mixes=available_mixes,
                )

            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertNotIn("resume_signature", manifest["partitions"]["train"]["web"])


class ModalVolumeValidationTests(unittest.TestCase):
    def _build_valid_dataset_dir(self, root: Path) -> None:
        for name in create_modal_volume.EXPECTED_ARTIFACTS:
            builder = build_dataset.ArtifactBuilder(root, name, shard_tokens=8, overwrite=False)
            builder.writer.write([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
            builder.finish({})

    def test_validate_artifact_rejects_symlinks_storage_sha_tokens_and_extra_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_dataset_dir(root)
            total_tokens, total_bytes, total_files = create_modal_volume.validate_dataset_dir(root)
            self.assertEqual(total_tokens, 50)
            self.assertEqual(total_bytes, 100)
            self.assertGreaterEqual(total_files, 10)

            art = root / "train_web"
            # Unexpected extra file.
            extra = art / "stray.txt"
            extra.write_text("stray", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inventory mismatch"):
                create_modal_volume.validate_artifact(art)
            extra.unlink()

            # Bad storage metadata.
            meta_path = art / "metadata.json"
            original_meta = meta_path.read_text(encoding="utf-8")
            bad_storage = json.loads(original_meta)
            bad_storage["storage"]["dtype"] = "int16"
            meta_path.write_text(json.dumps(bad_storage), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "storage metadata"):
                create_modal_volume.validate_artifact(art)

            # Bad shard tokens.
            bad_tokens = json.loads(original_meta)
            bad_tokens["shards"][0]["tokens"] = 999
            meta_path.write_text(json.dumps(bad_tokens), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid token count"):
                create_modal_volume.validate_artifact(art)

            # Bad shard sha256.
            bad_sha = json.loads(original_meta)
            bad_sha["shards"][0]["sha256"] = "0" * 64
            meta_path.write_text(json.dumps(bad_sha), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                create_modal_volume.validate_artifact(art)
            meta_path.write_text(original_meta, encoding="utf-8")

            # Symlink artifact dir.
            sym_art = root / "symlink_art"
            sym_art.symlink_to(art)
            with self.assertRaisesRegex(ValueError, "cannot be a symlink"):
                create_modal_volume.validate_artifact(sym_art)

    def test_upload_dataset_only_uploads_expected_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._build_valid_dataset_dir(root)
            (root / "rogue_dir").mkdir()
            (root / "rogue_dir" / "secret.txt").write_text("secret", encoding="utf-8")
            (root / "stray_root.txt").write_text("stray", encoding="utf-8")

            put_calls: list[tuple[Path, str]] = []

            class FakeBatchUpload:
                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def put_directory(self, local_path: Path, remote_path: str) -> None:
                    put_calls.append((local_path, remote_path))

            class FakeVolume:
                def batch_upload(self, force: bool = False):
                    return FakeBatchUpload()

            fake_modal = ModuleType("modal")
            fake_modal.Volume = SimpleNamespace(from_name=lambda *a, **kw: FakeVolume())

            with patch.dict(sys.modules, {"modal": fake_modal}):
                create_modal_volume.upload_dataset(root, "vol", None, False)

            self.assertEqual(
                put_calls,
                [(root / name, f"/{name}") for name in create_modal_volume.EXPECTED_ARTIFACTS],
            )


class CleanupAndUriTests(unittest.TestCase):
    def test_artifact_builder_zero_tokens_and_abort_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            builder = build_dataset.ArtifactBuilder(root, "train_web", shard_tokens=8, overwrite=False)
            self.assertTrue(builder.temporary_dir.exists())
            with self.assertRaisesRegex(RuntimeError, "0-token"):
                builder.finish({})
            builder.abort()
            self.assertFalse(builder.temporary_dir.exists())
            self.assertFalse((root / "train_web").exists())

    def test_document_pool_asymmetric_split_and_bool_weight_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            docs = root / "corpus"
            docs.mkdir()
            (docs / "manifest.json").write_text(
                json.dumps({
                    "format_version": 2,
                    "partitioning": {"validation_buckets_per_1000": 10, "test_buckets_per_1000": 20},
                }),
                encoding="utf-8",
            )
            out_pool = root / "pool"
            with self.assertRaisesRegex(ValueError, "asymmetric"):
                document_pool.export_document_pool(docs, out_pool)
            self.assertFalse(out_pool.with_name(".pool.pool.tmp").exists())
            self.assertFalse(out_pool.exists())

            pool = root / "valid_pool"
            pool.mkdir()
            (pool / "manifest.json").write_text(
                json.dumps({
                    "format_version": 2,
                    "document_pool": {"scope": "test"},
                    "partitions": {"train": {k: {"text_bytes": 1000} for k in clean_dataset.SOURCES}},
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Weights must specify"):
                document_pool.select_document_pool(
                    pool,
                    root / "selected",
                    10,
                    {"web": True, "wiki": 0, "books": 0, "edu_pdf": 0},
                )

    def test_extra_dataset_handles_special_uri_chars_and_closes_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            special_extra = root / "extra?part#1"
            special_exclude = root / "exclude?part#2"
            special_exclude.mkdir()
            (special_exclude / "manifest.json").write_text(json.dumps({"format_version": 2}), encoding="utf-8")
            sqlite3.connect(special_exclude / "dedup.sqlite").close()

            model_dir = root / "glotlid"
            model_dir.mkdir()
            (model_dir / "model.json").write_text(json.dumps({"sha256": "abc"}), encoding="utf-8")

            special_extra.mkdir()
            (special_extra / "state.json").write_text(
                json.dumps({
                    "status": "cleaning",
                    "download_bytes_reserved": 0,
                    "download_limit_bytes": 1000,
                    "batches": [],
                    "active_shard": "shard0",
                }),
                encoding="utf-8",
            )
            db = sqlite3.connect(special_extra / "dedup.sqlite")
            db.execute("CREATE TABLE progress (shard TEXT PRIMARY KEY, rows_done INTEGER)")
            db.execute("INSERT INTO progress VALUES ('shard0', 42)")
            db.commit()
            db.close()

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                extra_dataset.run(argparse.Namespace(
                    output_dir=special_extra,
                    exclude_pool=special_exclude,
                    status=True,
                ))
            self.assertEqual(json.loads(buf.getvalue())["active_shard_documents_checked"], 42)

            run_dir = root / "extra_fail?q#h"
            with self.assertRaisesRegex(RuntimeError, "boom"):
                extra_dataset.run(
                    argparse.Namespace(
                        output_dir=run_dir,
                        exclude_pool=special_exclude,
                        model_dir=model_dir,
                        max_download_gb=1.0,
                        max_shards=1,
                        min_free_gb=0.0,
                        seed=2026,
                        status=False,
                    ),
                    catalog_loader=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
                    predictor=object(),
                )
            state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "failed")
            self.assertIn("boom", state["error"])

    def test_language_quality_verifies_sample_json_before_mkdir_and_cleans_sample_pdfs_tmp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_dir = root / "sample"
            sample_dir.mkdir()
            parquet_path = sample_dir / "sample.parquet"
            pq.write_table(
                pa.Table.from_pylist([{"document_id": "d1", "text": "Ciao", "metadata_json": "{}"}]),
                parquet_path,
            )
            (sample_dir / "sample.json").write_text(
                json.dumps({"hashes": {"sample.parquet": "0" * 64}}),
                encoding="utf-8",
            )
            report_dir = root / "audit_out"
            with self.assertRaisesRegex(ValueError, "sampling manifest"):
                language_quality.run(parquet_path, report_dir, count=1)
            self.assertFalse(report_dir.exists())

            pdf_dir = root / "pdfs_out"
            fake_stream = SimpleNamespace(
                shuffle=lambda seed, buffer_size: iter([{"id": "1", "text": "Doc 1"}])
            )
            fake_hf_api = SimpleNamespace(dataset_info=lambda *a, **kw: SimpleNamespace(sha="rev1"))
            with patch("datasets.load_dataset", return_value=fake_stream), \
                    patch("huggingface_hub.HfApi", return_value=fake_hf_api):
                with self.assertRaisesRegex(ValueError, "Source exhausted after 1/5"):
                    language_quality.sample_pdfs(pdf_dir, count=5, seed=1, buffer=2)
            self.assertFalse(pdf_dir.exists())
            self.assertFalse(pdf_dir.with_name(".pdfs_out.tmp").exists())


class CuriositySbatchTests(unittest.TestCase):
    def _make_exec(self, path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def test_pretrain_ddp_injects_extends_for_config_and_omits_for_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home_dir = root / "home"
            team_dir = root / "team"
            bin_dir = root / "bin"
            repo = root / "repo"
            home_dir.mkdir()
            team_dir.mkdir()
            bin_dir.mkdir()
            (repo / "scripts/curiosity").mkdir(parents=True)
            for script in ("common.sh", "pretrain_ddp.sbatch"):
                src = ROOT / "scripts/curiosity" / script
                dst = repo / "scripts/curiosity" / script
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                dst.chmod(0o755)

            self._make_exec(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\necho 'GPU 0: NVIDIA B300'\n")
            self._make_exec(
                repo / ".venv/bin/python",
                f"#!{sys.executable}\nimport os, runpy, sys\nexec(sys.stdin.read()) if sys.argv[1:] == ['-'] else None\n",
            )
            self._make_exec(
                repo / ".venv/bin/torchrun",
                f"#!{sys.executable}\n"
                "import json, os, shutil, sys\n"
                "args = sys.argv[1:]\n"
                "with open(os.environ['ARGS_OUT'], 'w', encoding='utf-8') as f:\n"
                "    json.dump(args, f)\n"
                "if '--extends' in args:\n"
                "    idx = args.index('--extends')\n"
                "    shutil.copyfile(args[idx + 1], os.environ['PRESET_OUT'])\n",
            )

            args_out = root / "args_cfg.json"
            preset_out = root / "preset.toml"
            base_env = {
                "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                "HOME": str(home_dir),
                "USER": os.environ.get("USER", "tester"),
                "ALLOW_LOGIN_NODE": "1",
                "SLURM_JOB_ID": "910001",
                "REPO_DIR": str(repo),
                "CURIOSITY_TEAM_DIR": str(team_dir),
                "ARGS_OUT": str(args_out),
                "PRESET_OUT": str(preset_out),
            }
            res_cfg = subprocess.run(
                [
                    "bash",
                    str(repo / "scripts/curiosity/pretrain_ddp.sbatch"),
                    "--config",
                    "my_cfg",
                    "--override",
                    "name=run1",
                ],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_cfg.returncode, 0, res_cfg.stderr)
            argv_cfg = json.loads(args_out.read_text(encoding="utf-8"))
            self.assertIn("--extends", argv_cfg)
            extends_idx = argv_cfg.index("--extends")
            config_idx = argv_cfg.index("--config")
            self.assertLess(extends_idx, config_idx)
            preset = tomllib.loads(preset_out.read_text(encoding="utf-8"))
            self.assertEqual(preset["runtime"]["dataset_dir"], f"{team_dir}/datasets/tokens")
            self.assertEqual(preset["runtime"]["output_dir"], f"{team_dir}/runs")
            self.assertEqual(preset["runtime"]["runs_csv"], f"{team_dir}/results/pretrain_runs.csv")
            self.assertNotIn("runtime.dataset_dir=", res_cfg.stdout)

            args_resume = root / "args_resume.json"
            resume_env = {**base_env, "ARGS_OUT": str(args_resume)}
            res_resume = subprocess.run(
                [
                    "bash",
                    str(repo / "scripts/curiosity/pretrain_ddp.sbatch"),
                    "--resume",
                    "/abs/step.pt",
                    "--override",
                    "name=run2",
                ],
                env=resume_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_resume.returncode, 0, res_resume.stderr)
            argv_resume = json.loads(args_resume.read_text(encoding="utf-8"))
            self.assertNotIn("--extends", argv_resume)

    def test_download_fw2hq_respects_hf_token_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home_dir = root / "home"
            team_dir = root / "team"
            repo = root / "repo"
            secrets = home_dir / ".secrets"
            secrets.mkdir(parents=True)
            default_token = secrets / "hf_token"
            default_token.write_text("hf_file_secret", encoding="utf-8")
            default_token.chmod(0o600)
            explicit_token = root / "explicit_token"
            explicit_token.write_text("hf_explicit_secret", encoding="utf-8")
            explicit_token.chmod(0o600)
            team_dir.mkdir()
            (repo / "scripts/curiosity").mkdir(parents=True)
            for script in ("common.sh", "download_fw2hq.sbatch"):
                src = ROOT / "scripts/curiosity" / script
                dst = repo / "scripts/curiosity" / script
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                dst.chmod(0o755)
            args_out = root / "dl_args.json"
            self._make_exec(
                repo / ".venv/bin/python",
                f"#!{sys.executable}\nimport json, os, sys\n"
                "with open(os.environ['DL_ARGS_OUT'], 'w', encoding='utf-8') as f:\n"
                "    json.dump(sys.argv[1:], f)\n",
            )

            base_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "HOME": str(home_dir),
                "USER": os.environ.get("USER", "tester"),
                "ALLOW_LOGIN_NODE": "1",
                "SLURM_JOB_ID": "910002",
                "REPO_DIR": str(repo),
                "CURIOSITY_TEAM_DIR": str(team_dir),
                "DRY_RUN": "1",
                "DL_ARGS_OUT": str(args_out),
            }
            res_env_token = subprocess.run(
                ["bash", str(repo / "scripts/curiosity/download_fw2hq.sbatch")],
                env={**base_env, "HF_TOKEN": "hf_from_env"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_env_token.returncode, 0, res_env_token.stderr)
            self.assertNotIn("--token-file", json.loads(args_out.read_text(encoding="utf-8")))

            res_explicit = subprocess.run(
                ["bash", str(repo / "scripts/curiosity/download_fw2hq.sbatch")],
                env={**base_env, "HF_TOKEN": "hf_from_env", "HF_TOKEN_FILE": str(explicit_token)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(res_explicit.returncode, 0, res_explicit.stderr)
            argv_explicit = json.loads(args_out.read_text(encoding="utf-8"))
            self.assertIn("--token-file", argv_explicit)
            self.assertEqual(argv_explicit[argv_explicit.index("--token-file") + 1], str(explicit_token))

    def test_bench_bs_sweep_rejects_glob_batch_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home_dir = root / "home"
            team_dir = root / "team"
            bin_dir = root / "bin"
            repo = root / "repo"
            home_dir.mkdir()
            team_dir.mkdir()
            bin_dir.mkdir()
            (repo / "scripts/curiosity").mkdir(parents=True)
            for script in ("common.sh", "bench_bs_sweep.sbatch"):
                src = ROOT / "scripts/curiosity" / script
                dst = repo / "scripts/curiosity" / script
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                dst.chmod(0o755)
            self._make_exec(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\necho 'GPU 0: NVIDIA B300'\n")
            marker = root / "should_not_run"
            self._make_exec(
                repo / ".venv/bin/python",
                f"#!/usr/bin/env bash\ntouch '{marker}'\n",
            )
            self._make_exec(
                repo / ".venv/bin/torchrun",
                f"#!/usr/bin/env bash\ntouch '{marker}'\n",
            )
            res = subprocess.run(
                ["bash", str(repo / "scripts/curiosity/bench_bs_sweep.sbatch")],
                env={
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "HOME": str(home_dir),
                    "USER": os.environ.get("USER", "tester"),
                    "ALLOW_LOGIN_NODE": "1",
                    "SLURM_JOB_ID": "910003",
                    "REPO_DIR": str(repo),
                    "CURIOSITY_TEAM_DIR": str(team_dir),
                    "BATCH_SIZES": "*",
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 2, res.stderr)
            self.assertIn("Invalid batch size entry", res.stderr)
            self.assertFalse(marker.exists())


if __name__ == "__main__":
    unittest.main()
