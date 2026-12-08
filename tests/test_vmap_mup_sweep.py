from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from components.optimizer import Optimizer
from config import AdamWConfig, ModelConfig, MuonConfig, OptimizerConfig, ScheduleConfig
from model import DecoderTransformer
from pavullmo import vmap_mup_sweep


def _make_dataset_dir(root: Path, name: str, token_count: int = 129) -> Path:
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    tokens = [(idx % 28) + 2 for idx in range(token_count)]
    for idx in range(0, len(tokens), 8):
        tokens[idx] = 1
    (folder / "tokens-0000.bin").write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
    (folder / "metadata.json").write_text(
        json.dumps({
            "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
            "token_count": token_count,
            "tokenizer": {"vocab_size": 32, "sha256": "tok-sha"},
            "shards": [{"file": "tokens-0000.bin", "tokens": token_count, "sha256": "s-sha"}],
        }),
        encoding="utf-8",
    )
    return folder


class VmapMupSweepTests(unittest.TestCase):
    def test_vmap_numerical_parity_against_sequential_optimizer(self):
        mc = ModelConfig(
            vocab_size=32,
            n_blocks=2,
            embed_dim=16,
            attn_heads=2,
            num_kv_heads=1,
            ffn_dim=64,
            seq_len=8,
            qk_norm=True,
            split_qkv_projections=True,
            initialization="gpt_scaled",
        )
        train_batches = vmap_mup_sweep._build_synthetic_batches(
            vocab_size=32, count=6, batch_size=2, seq_len=8, seed=7,
        )
        val_batches = vmap_mup_sweep._build_synthetic_batches(
            vocab_size=32, count=2, batch_size=2, seq_len=8, seed=1007,
        )

        for mode, opt_kind, points in (
            (
                "match_rms_adamw",
                "muon_adamw",
                [
                    vmap_mup_sweep.SweepPoint(lr=0.012, mwd=0.05, mlr=1.0, nlm=1.5, awd=0.0),
                    vmap_mup_sweep.SweepPoint(lr=0.006, mwd=0.025, mlr=0.5, nlm=1.0, awd=0.0),
                ],
            ),
            (
                "adamw",
                "adamw",
                [
                    vmap_mup_sweep.SweepPoint(lr=0.004, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.05),
                    vmap_mup_sweep.SweepPoint(lr=0.002, mwd=0.0, mlr=1.0, nlm=1.5, awd=0.05),
                ],
            ),
        ):
            with self.subTest(mode=mode):
                vmap_rows = vmap_mup_sweep.run_vmap_ensemble(
                    arch=vmap_mup_sweep.ArchitectureSpec("parity", mc),
                    mode=mode,
                    grid=points,
                    train_batches=train_batches,
                    val_batches=val_batches,
                    steps=6,
                    warmup_steps=2,
                    decay_fraction=0.2,
                    grad_accum_steps=1,
                    max_grad_norm=1.0,
                    vmap_chunk=0,
                    seed=42,
                    device=torch.device("cpu"),
                    use_bf16=False,
                )

                for idx, pt in enumerate(points):
                    torch.manual_seed(42)
                    seq_model = DecoderTransformer(mc)
                    seq_opt = Optimizer(
                        OptimizerConfig(
                            kind=opt_kind,
                            lr=pt.lr,
                            norm_lr_multiplier=pt.nlm,
                            adamw=AdamWConfig(fused=False, weight_decay=pt.awd),
                            muon=MuonConfig(
                                weight_decay=pt.mwd,
                                lr_multiplier=pt.mlr,
                                adjust_lr_fn="match_rms_adamw",
                            ),
                            schedule=ScheduleConfig(
                                kind="wsd", warmup_steps=2, decay_fraction=0.2, min_lr=0.0,
                            ),
                        ),
                        seq_model,
                        total_steps=6,
                    )
                    for bx, by in train_batches:
                        seq_model.zero_grad(set_to_none=True)
                        logits = seq_model(bx)
                        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), by.reshape(-1))
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(seq_model.parameters(), 1.0)
                        seq_opt.step_optimizer()
                        seq_opt.step_schedule()

                    with torch.no_grad():
                        seq_val = sum(
                            F.cross_entropy(seq_model(bx).reshape(-1, 32).float(), by.reshape(-1)).item()
                            for bx, by in val_batches
                        ) / len(val_batches)
                        seq_pnorm = math.sqrt(
                            sum(p.detach().float().pow(2).sum().item() for p in seq_model.parameters())
                        )
                    self.assertAlmostEqual(vmap_rows[idx]["val_end"], seq_val, delta=1e-4)
                    self.assertAlmostEqual(vmap_rows[idx]["end_pnorm"], seq_pnorm, delta=1e-3)

    def test_hyperball_invariance_divergence_isolation_and_chunking(self):
        mc = ModelConfig(
            vocab_size=32,
            n_blocks=2,
            embed_dim=16,
            attn_heads=2,
            num_kv_heads=1,
            ffn_dim=64,
            seq_len=8,
            qk_norm=True,
            split_qkv_projections=True,
            initialization="gpt_scaled",
        )
        train_batches = vmap_mup_sweep._build_synthetic_batches(
            vocab_size=32, count=5, batch_size=2, seq_len=8, seed=13,
        )
        val_batches = vmap_mup_sweep._build_synthetic_batches(
            vocab_size=32, count=2, batch_size=2, seq_len=8, seed=1013,
        )
        # Check Frobenius invariance for muon_hyperball against sequential pnorm at LR=0.012
        hb_rows = vmap_mup_sweep.run_vmap_ensemble(
            arch=vmap_mup_sweep.ArchitectureSpec("hb", mc),
            mode="muon_hyperball",
            grid=[
                vmap_mup_sweep.SweepPoint(lr=0.012, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.0),
                vmap_mup_sweep.SweepPoint(lr=0.024, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.0),
            ],
            train_batches=train_batches,
            val_batches=val_batches,
            steps=5,
            warmup_steps=1,
            decay_fraction=0.2,
            grad_accum_steps=1,
            max_grad_norm=1.0,
            vmap_chunk=0,
            seed=99,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        torch.manual_seed(99)
        seq_hb = DecoderTransformer(mc)
        seq_hb_opt = Optimizer(
            OptimizerConfig(
                kind="muon_adamw",
                lr=0.012,
                adamw=AdamWConfig(fused=False, weight_decay=0.0),
                muon=MuonConfig(hyperball=True, weight_decay=0.0),
                schedule=ScheduleConfig(kind="wsd", warmup_steps=1, decay_fraction=0.2, min_lr=0.0),
            ),
            seq_hb,
            total_steps=5,
        )
        for bx, by in train_batches:
            seq_hb.zero_grad(set_to_none=True)
            loss = F.cross_entropy(seq_hb(bx).reshape(-1, 32).float(), by.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(seq_hb.parameters(), 1.0)
            seq_hb_opt.step_optimizer()
            seq_hb_opt.step_schedule()
        seq_pnorm = math.sqrt(sum(p.detach().float().pow(2).sum().item() for p in seq_hb.parameters()))
        self.assertAlmostEqual(hb_rows[0]["end_pnorm"], seq_pnorm, delta=1e-3)

        # Chunking equivalence across vmap_chunk=0 vs vmap_chunk=2
        grid = [
            vmap_mup_sweep.SweepPoint(lr=0.008, mwd=0.05, mlr=1.0, nlm=1.0, awd=0.0),
            vmap_mup_sweep.SweepPoint(lr=0.012, mwd=0.05, mlr=1.0, nlm=1.0, awd=0.0),
            vmap_mup_sweep.SweepPoint(lr=0.024, mwd=0.05, mlr=1.0, nlm=1.0, awd=0.0),
        ]
        unchunked = vmap_mup_sweep.run_vmap_ensemble(
            arch=vmap_mup_sweep.ArchitectureSpec("chunk", mc),
            mode="spectral_mup",
            grid=grid,
            train_batches=train_batches,
            val_batches=val_batches,
            steps=5,
            warmup_steps=1,
            decay_fraction=0.2,
            grad_accum_steps=1,
            max_grad_norm=1.0,
            vmap_chunk=0,
            seed=21,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        chunked = vmap_mup_sweep.run_vmap_ensemble(
            arch=vmap_mup_sweep.ArchitectureSpec("chunk", mc),
            mode="spectral_mup",
            grid=grid,
            train_batches=train_batches,
            val_batches=val_batches,
            steps=5,
            warmup_steps=1,
            decay_fraction=0.2,
            grad_accum_steps=1,
            max_grad_norm=1.0,
            vmap_chunk=2,
            seed=21,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        for a, b in zip(unchunked, chunked):
            self.assertAlmostEqual(a["val_end"], b["val_end"], delta=1e-6)
            self.assertAlmostEqual(a["end_pnorm"], b["end_pnorm"], delta=1e-5)

        # Divergence isolation: absurd LR=1e12 must not taint healthy lr=0.004 sibling
        solo = vmap_mup_sweep.run_vmap_ensemble(
            arch=vmap_mup_sweep.ArchitectureSpec("iso", mc),
            mode="adamw",
            grid=[vmap_mup_sweep.SweepPoint(lr=0.004, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.05)],
            train_batches=train_batches,
            val_batches=val_batches,
            steps=5,
            warmup_steps=1,
            decay_fraction=0.2,
            grad_accum_steps=1,
            max_grad_norm=1.0,
            vmap_chunk=0,
            seed=7,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        paired = vmap_mup_sweep.run_vmap_ensemble(
            arch=vmap_mup_sweep.ArchitectureSpec("iso", mc),
            mode="adamw",
            grid=[
                vmap_mup_sweep.SweepPoint(lr=0.004, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.05),
                vmap_mup_sweep.SweepPoint(lr=1e12, mwd=0.0, mlr=1.0, nlm=1.0, awd=0.05),
            ],
            train_batches=train_batches,
            val_batches=val_batches,
            steps=5,
            warmup_steps=1,
            decay_fraction=0.2,
            grad_accum_steps=1,
            max_grad_norm=1.0,
            vmap_chunk=0,
            seed=7,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        self.assertEqual(paired[0]["status"], "OK")
        self.assertEqual(paired[1]["status"], "DIVERGED")
        self.assertAlmostEqual(paired[0]["val_end"], solo[0]["val_end"], delta=1e-5)

    def test_cli_presets_widths_and_residual_variants(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_dir = _make_dataset_dir(root, "train")
            val_dir = _make_dataset_dir(root, "val", token_count=65)

            for label, extra in (
                (
                    "widths_std",
                    [
                        "--widths", "16,32",
                        "--n-blocks", "2",
                        "--head-dim", "8",
                        "--ffn-mult", "4.0",
                        "--num-kv-ratio", "2",
                        "--seq-len", "8",
                        "--lrs", "0.004,0.012",
                        "--modes", "match_rms_adamw,spectral_mup,muon_hyperball,adamw",
                    ],
                ),
                (
                    "preset_attnres",
                    [
                        "--presets", "olmicro_10m_config",
                        "--vocab-size", "32",
                        "--seq-len", "8",
                        "--residual-kind", "block_attnres",
                        "--attnres-blocks", "2",
                        "--lrs", "0.012",
                        "--modes", "match_rms_adamw",
                    ],
                ),
                (
                    "widths_mhc",
                    [
                        "--widths", "16",
                        "--n-blocks", "2",
                        "--head-dim", "8",
                        "--ffn-mult", "4.0",
                        "--num-kv-ratio", "2",
                        "--seq-len", "8",
                        "--residual-kind", "mhc",
                        "--mhc-streams", "2",
                        "--mhc-sinkhorn-iters", "6",
                        "--eta-lambda-const", "0.0004",
                        "--lrs", "0.01,0.02",
                        "--modes", "match_rms_adamw",
                    ],
                ),
            ):
                with self.subTest(case=label):
                    csv_path = root / f"{label}.csv"
                    json_path = root / f"{label}.json"
                    rows = vmap_mup_sweep.main([
                        *extra,
                        "--steps", "3",
                        "--batch-size", "2",
                        "--val-batches", "2",
                        "--dataset", str(train_dir),
                        "--val-dataset", str(val_dir),
                        "--device", "cpu",
                        "--bf16", "off",
                        "--out-csv", str(csv_path),
                        "--out-json", str(json_path),
                    ])
                    self.assertTrue(csv_path.is_file())
                    self.assertTrue(json_path.is_file())
                    with csv_path.open(encoding="utf-8") as handle:
                        csv_rows = list(csv.DictReader(handle))
                    json_rows = json.loads(json_path.read_text(encoding="utf-8"))
                    self.assertEqual(len(csv_rows), len(rows))
                    self.assertEqual(len(json_rows), len(rows))


if __name__ == "__main__":
    unittest.main()
