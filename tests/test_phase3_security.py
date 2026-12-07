"""Phase 3 security and safety hardening regression tests."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from components.data import TokenBlockDataset
from pavullmo import pretrain
from src.dataset import (
    build_dataset,
    clean_dataset,
    document_pool,
    download_hf_dataset as dl,
    production_pipeline,
)
from src.scaling import fit_scaling

ROOT = Path(__file__).resolve().parents[1]


class RemoteCodeOptInTests(unittest.TestCase):
    def test_parquet_pipelines_never_enable_trust_remote_code(self):
        fake_ds = MagicMock()
        fake_ds.shuffle.return_value = iter(())

        with patch("src.dataset.clean_dataset.load_dataset", return_value=fake_ds) as ld_clean:
            clean_dataset.source_rows(clean_dataset.SOURCES["web"], seed=1, buffer_size=10)
        self.assertNotIn("trust_remote_code", ld_clean.call_args.kwargs)

        with patch("src.dataset.production_pipeline.load_dataset", return_value=fake_ds) as ld_prod:
            production_pipeline.source_rows(production_pipeline.SOURCES["web"], seed=1, buffer_size=10)
        self.assertNotIn("trust_remote_code", ld_prod.call_args.kwargs)

        with patch("src.dataset.build_dataset.load_dataset", return_value=fake_ds) as ld_fineweb:
            build_dataset.source_stream(build_dataset.SOURCES["fineweb2"], "train", "main")
        self.assertNotIn("trust_remote_code", ld_fineweb.call_args.kwargs)

    def test_legacy_clean_mc4_it_requires_opt_in_and_40_char_sha(self):
        mc4 = build_dataset.SOURCES["clean_mc4_it"]
        with patch("src.dataset.build_dataset.load_dataset") as ld:
            with self.assertRaisesRegex(ValueError, "--trust-remote-code"):
                build_dataset.source_stream(mc4, "train", "main")
            with self.assertRaisesRegex(ValueError, "--trust-remote-code"):
                build_dataset.dataset_stream("train", "main")
            with self.assertRaisesRegex(ValueError, "40-character"):
                build_dataset.source_stream(mc4, "train", "main", trust_remote_code=True)
            with self.assertRaisesRegex(ValueError, "40-character"):
                build_dataset.source_stream(mc4, "train", "deadbeef", trust_remote_code=True)
            ld.assert_not_called()

            pinned = "a" * 40
            fake_ds = MagicMock()
            fake_ds.shuffle.return_value = fake_ds
            ld.return_value = fake_ds
            build_dataset.source_stream(mc4, "train", pinned, trust_remote_code=True)
            self.assertIs(ld.call_args.kwargs.get("trust_remote_code"), True)


class PathTraversalAndSymlinkTests(unittest.TestCase):
    def test_downloader_rel_path_validation_blocks_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "out"
            outside = Path(tmp) / "outside"
            root.mkdir()
            outside.mkdir()
            (outside / "secret.parquet").write_bytes(b"secret")

            for bad in ("", "/abs/path", "../escape", "data/../../escape", "a\\b", "data/./file", "a\x00b"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    dl._validate_rel_path(bad)

            with self.assertRaises(ValueError):
                dl._extract_tree_entries([SimpleNamespace(rfilename="../escape", size=10, lfs=None)])

            (root / "linkdir").symlink_to(outside)
            with self.assertRaises(ValueError):
                dl._validate_rel_path("linkdir/secret.parquet", root)

            (root / ".download_state.json").write_text(
                json.dumps({"files": {"../escape.parquet": {"size": 10, "sha256": "0" * 64}}}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unsafe relative path"):
                dl.run_verify_only(
                    output_dir=root,
                    chunks=None,
                    require_finalized=False,
                    skip_parquet_check=True,
                )

    def test_token_block_dataset_rejects_traversal_symlinks_and_bool_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside_bin = root / "outside.bin"
            outside_bin.write_bytes(np.arange(16, dtype="<u2").tobytes())

            for bad_name in ("../outside.bin", "sub/shard.bin", "..", ""):
                art = root / "art_bad_name"
                art.mkdir(exist_ok=True)
                (art / "metadata.json").write_text(
                    json.dumps({
                        "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                        "token_count": 16,
                        "shards": [{"file": bad_name, "tokens": 16}],
                    }),
                    encoding="utf-8",
                )
                with self.subTest(bad_name=bad_name), self.assertRaises(ValueError):
                    TokenBlockDataset(art, 4)

            sym_art = root / "art_symlink_shard"
            sym_art.mkdir()
            (sym_art / "tokens-00000.bin").symlink_to(outside_bin)
            (sym_art / "metadata.json").write_text(
                json.dumps({
                    "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                    "token_count": 16,
                    "shards": [{"file": "tokens-00000.bin", "tokens": 16}],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "symlink"):
                TokenBlockDataset(sym_art, 4)

            bool_art = root / "art_bool_tokens"
            bool_art.mkdir()
            (bool_art / "tokens-00000.bin").write_bytes(b"\x01\x00")
            (bool_art / "metadata.json").write_text(
                json.dumps({
                    "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                    "token_count": 1,
                    "shards": [{"file": "tokens-00000.bin", "tokens": True}],
                }),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "token count"):
                TokenBlockDataset(bool_art, 4)

    def test_artifact_builder_and_fit_scaling_reject_traversal_and_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "datasets"
            out_dir.mkdir()
            outside = root / "outside"
            outside.mkdir()

            for bad_name in ("", ".", "..", "../escape", "sub/name", "a\\b", "a\x00b"):
                with self.subTest(bad_name=bad_name), self.assertRaises(ValueError):
                    build_dataset.ArtifactBuilder(out_dir, bad_name, 8, overwrite=True)

            (out_dir / ".sym.tmp").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                build_dataset.ArtifactBuilder(out_dir, "sym", 8, overwrite=True)

            (out_dir / "sym_final").symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "symlink"):
                build_dataset.ArtifactBuilder(out_dir, "sym_final", 8, overwrite=True)

            real_val = root / "real_val"
            real_val.mkdir()
            (real_val / "metadata.json").write_text(
                json.dumps({"token_count": 10, "source_text_byte_count": 40}),
                encoding="utf-8",
            )
            (out_dir / "validation_sym").symlink_to(real_val)
            with self.assertRaisesRegex(ValueError, "invalid tokenizer"):
                fit_scaling.validation_bpb_scale(out_dir, "8k\x00bad")
            with self.assertRaisesRegex(ValueError, "symlink"):
                fit_scaling.validation_bpb_scale(out_dir, "sym")


class SqliteUriEscapingTests(unittest.TestCase):
    def test_export_document_pool_handles_question_and_hash_in_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            corpus = root / "corpus?v=1#frag"
            corpus.mkdir()
            manifest = {
                "format_version": 2,
                "partitioning": {"seed": 42, "validation_buckets_per_1000": 20, "test_buckets_per_1000": 20},
                "partitions": {},
            }
            (corpus / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            db = sqlite3.connect(corpus / "dedup.sqlite")
            db.execute("CREATE TABLE documents (hash TEXT PRIMARY KEY, source TEXT, id TEXT, chunks TEXT)")
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?)",
                ("h" * 64, "web", "web:1", json.dumps(["Testo italiano nel corpus."])),
            )
            db.commit()
            db.close()

            pool_dir = root / "pool?out#1"
            document_pool.export_document_pool(corpus, pool_dir)
            self.assertTrue((pool_dir / "manifest.json").is_file())


class SharedTmpHardeningTests(unittest.TestCase):
    def test_configure_hf_cache_creates_private_uid_dir_and_rejects_unsafe_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir()
            tmp_root = root / "shared_tmp"
            tmp_root.mkdir()

            with patch.object(Path, "home", return_value=fake_home), \
                    patch.dict(os.environ, {"TMPDIR": str(tmp_root), "HF_HOME": ""}, clear=False):
                chosen = dl.configure_hf_cache(None)
                self.assertEqual(chosen, tmp_root / f"hf-cache-{os.getuid()}")
                self.assertEqual(os.lstat(chosen).st_mode & 0o777, 0o700)

            chosen.chmod(0o777)
            with patch.object(Path, "home", return_value=fake_home), \
                    patch.dict(os.environ, {"TMPDIR": str(tmp_root), "HF_HOME": ""}, clear=False):
                with self.assertRaises(PermissionError):
                    dl.configure_hf_cache(None)

            tmp_root_sym = root / "shared_tmp_sym"
            tmp_root_sym.mkdir()
            outside = root / "outside"
            outside.mkdir()
            (tmp_root_sym / f"hf-cache-{os.getuid()}").symlink_to(outside)
            with patch.object(Path, "home", return_value=fake_home), \
                    patch.dict(os.environ, {"TMPDIR": str(tmp_root_sym), "HF_HOME": ""}, clear=False):
                with self.assertRaises(PermissionError):
                    dl.configure_hf_cache(None)

    def test_fit_scaling_does_not_create_predictable_tmp_mplconfigdir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                key: val
                for key, val in os.environ.items()
                if key not in {"MPLCONFIGDIR"}
            }
            env["XDG_CONFIG_HOME"] = "/nonexistent/readonly"
            env["HOME"] = str(root)
            env["TMPDIR"] = str(root)
            res = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import os; from src.scaling import fit_scaling; print(os.environ.get('MPLCONFIGDIR', ''))",
                ],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            mpl_dir = res.stdout.strip()
            self.assertNotIn("pavullmo-matplotlib-", mpl_dir)
            self.assertFalse((root / f"pavullmo-matplotlib-{os.getuid()}").exists())
            if mpl_dir:
                self.assertTrue(Path(mpl_dir).name.startswith("matplotlib-"))

    def test_common_sh_setup_job_scratch_uses_unique_0700_mktemp_with_unset_user(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            seen_paths: list[str] = []
            for _ in range(2):
                res = subprocess.run(
                    [
                        "bash",
                        "-euo",
                        "pipefail",
                        "-c",
                        (
                            f'source "{ROOT / "scripts/curiosity/common.sh"}"\n'
                            "setup_job_scratch\n"
                            'printf "%s %s\\n" "$JOB_SCRATCH" "$(stat -c \'%a\' "$JOB_SCRATCH")"\n'
                        ),
                    ],
                    env={
                        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "HOME": str(home),
                        "SLURM_JOB_ID": "990111",
                    },
                    capture_output=True,
                    text=True,
                    check=True,
                )
                scratch_path, mode = res.stdout.strip().split()
                self.assertEqual(mode, "700")
                self.assertIn("-990111-", Path(scratch_path).name)
                seen_paths.append(scratch_path)
            self.assertNotEqual(seen_paths[0], seen_paths[1])


class CuriosityEnvAndOverrideInjectionTests(unittest.TestCase):
    def _make_exec(self, path: Path, body: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)

    def test_curiosity_scripts_reject_arithmetic_injection_and_quote_overrides(self):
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
            for script in ("common.sh", "pretrain_ddp.sbatch", "bench_bs_sweep.sbatch", "profile_nsys_b300.sbatch"):
                src = ROOT / "scripts/curiosity" / script
                dst = repo / "scripts/curiosity" / script
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                dst.chmod(0o755)

            self._make_exec(bin_dir / "nvidia-smi", "#!/usr/bin/env bash\necho 'GPU 0: NVIDIA B300'\n")
            captured_args_file = root / "captured_args.json"
            self._make_exec(
                repo / ".venv/bin/python",
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "if sys.argv[1:] == ['-']:\n"
                "    exec(sys.stdin.read())\n"
                "elif len(sys.argv) > 1 and sys.argv[1].endswith('pretrain.py'):\n"
                "    with open(os.environ['CAPTURED_ARGS'], 'w', encoding='utf-8') as f:\n"
                "        json.dump(sys.argv[2:], f)\n",
            )
            self._make_exec(repo / ".venv/bin/torchrun", f"#!{sys.executable}\npass\n")
            self._make_exec(
                bin_dir / "nsys",
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "if args and args[0] == 'profile':\n"
                "    out = next(a.split('=', 1)[1] for a in args if a.startswith('--output='))\n"
                "    pathlib.Path(out + '.nsys-rep').write_bytes(b'rep')\n"
                "    idx = next(i for i, a in enumerate(args) if a.endswith('pretrain.py'))\n"
                "    with open(os.environ['CAPTURED_NSYS_ARGS'], 'w', encoding='utf-8') as f:\n"
                "        json.dump(args[idx + 1:], f)\n",
            )

            pwned = root / "pwned"
            evil_nproc = f"a[$(touch {pwned})]"
            for script_name, extra_args in (
                ("pretrain_ddp.sbatch", ["--config", "c"]),
                ("bench_bs_sweep.sbatch", []),
                ("profile_nsys_b300.sbatch", []),
            ):
                with self.subTest(script=script_name):
                    res = subprocess.run(
                        ["bash", str(repo / "scripts/curiosity" / script_name), *extra_args],
                        env={
                            "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                            "HOME": str(home_dir),
                            "USER": os.environ.get("USER", "tester"),
                            "ALLOW_LOGIN_NODE": "1",
                            "SLURM_JOB_ID": "990200",
                            "REPO_DIR": str(repo),
                            "CURIOSITY_TEAM_DIR": str(team_dir),
                            "NPROC_PER_NODE": evil_nproc,
                        },
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(res.returncode, 2, res.stderr)
                    self.assertFalse(pwned.exists())

            # Inject semicolon into TRAIN_DATASET; confirm bench_bs_sweep quotes it safely.
            bench_res = subprocess.run(
                ["bash", str(repo / "scripts/curiosity/bench_bs_sweep.sbatch")],
                env={
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "HOME": str(home_dir),
                    "USER": os.environ.get("USER", "tester"),
                    "ALLOW_LOGIN_NODE": "1",
                    "SLURM_JOB_ID": "990201",
                    "REPO_DIR": str(repo),
                    "CURIOSITY_TEAM_DIR": str(team_dir),
                    "NPROC_PER_NODE": "1",
                    "BATCH_SIZES": "16",
                    "TRAIN_DATASET": 'foo;training.max_steps=999 "bar"',
                    "CAPTURED_ARGS": str(captured_args_file),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(bench_res.returncode, 0, bench_res.stderr)
            bench_args = json.loads(captured_args_file.read_text(encoding="utf-8"))
            override_groups = [bench_args[i + 1] for i, a in enumerate(bench_args) if a == "--override"]
            parsed = pretrain.parse_overrides(override_groups)
            self.assertEqual(parsed["train_dataset.path"], 'foo;training.max_steps=999 "bar"')
            self.assertEqual(parsed["training.max_steps"], 25)

            # Confirm profile_nsys_b300 quotes semicolon override without injection.
            nsys_args_file = root / "captured_nsys_args.json"
            nsys_res = subprocess.run(
                ["bash", str(repo / "scripts/curiosity/profile_nsys_b300.sbatch")],
                env={
                    "PATH": f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
                    "HOME": str(home_dir),
                    "USER": os.environ.get("USER", "tester"),
                    "ALLOW_LOGIN_NODE": "1",
                    "SLURM_JOB_ID": "990202",
                    "REPO_DIR": str(repo),
                    "CURIOSITY_TEAM_DIR": str(team_dir),
                    "NPROC_PER_NODE": "1",
                    "TRAIN_DATASET": "foo;training.max_steps=999",
                    "CAPTURED_NSYS_ARGS": str(nsys_args_file),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(nsys_res.returncode, 0, nsys_res.stderr)
            nsys_args = json.loads(nsys_args_file.read_text(encoding="utf-8"))
            nsys_groups = [nsys_args[i + 1] for i, a in enumerate(nsys_args) if a == "--override"]
            parsed_nsys = pretrain.parse_overrides(nsys_groups)
            self.assertEqual(parsed_nsys["train_dataset.path"], "foo;training.max_steps=999")
            self.assertEqual(parsed_nsys["training.max_steps"], 16)


if __name__ == "__main__":
    unittest.main()
