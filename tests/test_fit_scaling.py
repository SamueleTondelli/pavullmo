"""Unit tests for scaling-law fitting, BPB metadata/flags, and CSV validation."""

from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import ModelConfig
from src.scaling import fit_scaling


class FitScalingTests(unittest.TestCase):
    def test_validation_bpb_scale_new_metadata_empty_tokenizer_and_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            val_16k = root / "validation_16k"
            val_16k.mkdir()
            (val_16k / "metadata.json").write_text(
                json.dumps({"token_count": 1000, "source_text_byte_count": 4000}),
                encoding="utf-8",
            )
            scale, tok, raw_bytes = fit_scaling.validation_bpb_scale(root, "16k")
            self.assertEqual((tok, raw_bytes), (1000, 4000))
            self.assertAlmostEqual(scale, 1000 / (4000 * math.log(2.0)))

            # Empty tokenizer string maps to validation/ rather than validation_/.
            val_plain = root / "validation"
            val_plain.mkdir()
            (val_plain / "metadata.json").write_text(
                json.dumps({"token_count": 500, "source_text_byte_count": 2000}),
                encoding="utf-8",
            )
            scale_plain, tok_plain, bytes_plain = fit_scaling.validation_bpb_scale(root, "")
            self.assertEqual((tok_plain, bytes_plain), (500, 2000))
            self.assertAlmostEqual(scale_plain, 500 / (2000 * math.log(2.0)))

            # Legacy metadata without source_text_byte_count works with explicit --source-bytes
            # and --validation-dir overrides, and errors cleanly without them.
            legacy_dir = root / "custom_validation"
            legacy_dir.mkdir()
            (legacy_dir / "metadata.json").write_text(
                json.dumps({"token_count": 800}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "--source-bytes"):
                fit_scaling.validation_bpb_scale(root, "ignored", validation_dir=legacy_dir)

            scale_override, tok_ov, bytes_ov = fit_scaling.validation_bpb_scale(
                root,
                "ignored",
                validation_dir=legacy_dir,
                source_bytes=3200,
            )
            self.assertEqual((tok_ov, bytes_ov), (800, 3200))
            self.assertAlmostEqual(scale_override, 800 / (3200 * math.log(2.0)))

    def test_validation_bpb_scale_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for bad in ("../escape", "nested/dir", "a\\b", ".."):
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid tokenizer"):
                    fit_scaling.validation_bpb_scale(root, bad)

    def test_read_scaling_data_rejects_truncated_csv_row(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = Path(folder) / "scaling.csv"
            csv_path.write_text(
                "tokenizer,parameters,train_tokens,validation_loss\n"
                "16k,1000,10000,3.1\n"
                "\n"
                "16k\n",
                encoding="utf-8",
            )
            # An empty line yields row['tokenizer'] = None (DictReader skips blank lines usually,
            # whereas a row without header-matching fields or malformed line can yield None).
            csv_path.write_text(
                "parameters,train_tokens,validation_loss,tokenizer\n"
                "1000,10000,3.1\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "missing tokenizer column value"):
                fit_scaling.read_scaling_data(csv_path, "16k")

    def test_parse_args_accepts_validation_dir_and_source_bytes(self):
        with patch(
            "sys.argv",
            [
                "fit_scaling.py",
                "--csv",
                "in.csv",
                "--tokenizer",
                "16k",
                "--plot-bpb",
                "--validation-dir",
                "custom_val",
                "--source-bytes",
                "12345",
            ],
        ):
            args = fit_scaling.parse_args()
        self.assertEqual(args.validation_dir, Path("custom_val"))
        self.assertEqual(args.source_bytes, 12345)

    def test_exact_flops_breakdown_isoflops_bootstrap_and_leave_largest_out(self):
        cfg = ModelConfig(
            vocab_size=16384, n_blocks=4, embed_dim=64, attn_heads=4, num_kv_heads=2,
            ffn_dim=256, seq_len=128, canon_layers=False,
        )
        bd = fit_scaling.exact_flops_breakdown(cfg)
        self.assertEqual(bd["head_flops_per_token"], 6 * 16384 * 64)
        self.assertEqual(bd["attention_flops_per_token"], 6 * 4 * 128 * 64)
        self.assertEqual(fit_scaling.exact_flops_per_token(cfg), sum([
            bd["linear_block_flops_per_token"],
            bd["head_flops_per_token"],
            bd["attention_flops_per_token"],
            bd["canon_flops_per_token"],
        ]))

        # Synthetic smooth scaling dataset across multiple N and D with near-IsoFLOP buckets
        rows = []
        target_flops = [1e15, 4e15, 1.6e16]
        for n in (1e7, 2e7, 4e7, 8e7):
            fpt = 6.0 * n + 1e7
            for c_budget in target_flops:
                d = c_budget / fpt
                loss = (300.0 * (n ** -0.34) + 800.0 * (d ** -0.28)) ** 0.9 + 1.8
                rows.append((n, d, loss, fpt))

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "extended_scaling.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["tokenizer", "parameters", "train_tokens", "validation_loss", "total_parameters", "flops_per_token"])
                for n, d, loss, fpt in rows:
                    writer.writerow(["16k", int(n), int(d), loss, int(n + 1e6), fpt])

            data = fit_scaling.read_scaling_data(csv_path, "16k")
            self.assertIsNotNone(data.flops_per_token)
            iso = fit_scaling.compute_isoflops_summary(data, tolerance=0.12)
            self.assertGreaterEqual(len(iso), 3)
            self.assertTrue(all(bucket["convex"] for bucket in iso))

            boot = fit_scaling.bootstrap_law_fit(
                data, fixed_k=1.0, n_bootstrap=6, restarts=16, seed=42, max_floor=3.0,
            )
            self.assertEqual(boot["successful_draws"], 6)
            self.assertIn("alpha", boot["intervals"])

            loo = fit_scaling.leave_largest_compute_out_audit(
                data, fixed_k=1.0, restarts=32, seed=42, max_floor=3.0,
            )
            self.assertFalse(loo["skipped"])
            self.assertLess(loo["holdout_mape_percent"], 5.0)


if __name__ == "__main__":
    unittest.main()
