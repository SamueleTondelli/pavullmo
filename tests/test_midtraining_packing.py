"""Tests for intra-document masking, per-document RoPE reset, loss masking, and Best-Fit packing."""

from __future__ import annotations

import importlib.util
import json
import random
import struct
import sys
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from config import ModelConfig, PretrainingConfig
from components.checkpoint import matches_training_signature
from components.data import TokenBlockDataset
from components.pretraining_trainer import PretrainingTrainer
from model.model import (
    DecoderTransformer,
    build_intra_doc_mask,
    compute_doc_ids_and_positions,
)
from pavullmo.pretrain import prepare_config


def _load_pack_midtrain():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "dataset"
        / "mid-training"
        / "pack_midtrain.py"
    )
    spec = importlib.util.spec_from_file_location("pack_midtrain", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["pack_midtrain"] = mod
    spec.loader.exec_module(mod)
    return mod


class IntraDocMaskingTests(unittest.TestCase):
    def test_doc_ids_and_position_reset(self):
        # Row 0: [BOS, a, b, EOS, BOS, c, EOS, PAD]
        # Row 1: mid-doc continuation [x, y, EOS, BOS, z, EOS, PAD, PAD]
        inputs = torch.tensor(
            [
                [1, 10, 11, 2, 1, 20, 2, 3],
                [5, 6, 2, 1, 7, 2, 3, 3],
            ],
            dtype=torch.long,
        )
        doc_ids, pos_ids = compute_doc_ids_and_positions(inputs, bos_id=1)
        self.assertEqual(doc_ids[0].tolist(), [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(pos_ids[0].tolist(), [0, 1, 2, 3, 0, 1, 2, 3])
        self.assertEqual(doc_ids[1].tolist(), [0, 0, 0, 1, 1, 1, 1, 1])
        self.assertEqual(pos_ids[1].tolist(), [0, 1, 2, 0, 1, 2, 3, 4])

    def test_packed_second_doc_matches_standalone_cpu(self):
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=32,
            n_blocks=2,
            embed_dim=32,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=64,
            seq_len=32,
            qk_norm=True,
            split_qkv_projections=True,
            dropout=0.0,
        )
        model = DecoderTransformer(cfg).eval()
        doc_a = [1, 4, 5, 6, 7, 2]
        doc_b = [1, 8, 9, 10, 11, 12, 2]
        packed = torch.tensor([doc_a + doc_b], dtype=torch.long)
        standalone_b = torch.tensor([doc_b], dtype=torch.long)

        doc_ids, pos_ids = compute_doc_ids_and_positions(packed, bos_id=1)
        block_mask, attn_mask = build_intra_doc_mask(doc_ids, use_flex=False)
        self.assertIsNone(block_mask)

        with torch.no_grad():
            packed_logits = model(packed, position_ids=pos_ids, attn_mask=attn_mask)
            b_logits = model(standalone_b)

        torch.testing.assert_close(
            packed_logits[:, len(doc_a) :], b_logits, rtol=1e-5, atol=1e-5,
        )

    def test_project_qkv_aligns_qk_dtype_to_value_when_qknorm_upcasts(self):
        cfg = ModelConfig(
            vocab_size=32,
            n_blocks=1,
            embed_dim=16,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=32,
            seq_len=16,
            qk_norm=True,
            peri_ln=True,
            split_qkv_projections=True,
            ffn_bias=False,
            dropout=0.0,
        )
        model = DecoderTransformer(cfg)
        attn = model.layers[0].attn
        # Simulate CUDA BF16 autocast where FP32 q_norm/k_norm promote BF16 Q/K to FP32
        # while V remains BF16 (which flex_attention rejects if unaligned).
        class _UpcastNorm(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module):
                super().__init__()
                self.inner = inner

            def forward(self, t: torch.Tensor) -> torch.Tensor:
                return self.inner(t).to(torch.float32)

        attn.q_norm = _UpcastNorm(attn.q_norm)
        attn.k_norm = _UpcastNorm(attn.k_norm)
        x = torch.randn(2, 8, 16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            q, k, v = attn.project_qkv(x)
        self.assertEqual(v.dtype, torch.bfloat16)
        self.assertEqual(q.dtype, v.dtype)
        self.assertEqual(k.dtype, v.dtype)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FlexAttention test")
    def test_packed_second_doc_matches_standalone_cuda_flex_compiled(self):
        torch.manual_seed(0)
        cfg = ModelConfig(
            vocab_size=64,
            n_blocks=2,
            embed_dim=64,
            attn_heads=4,
            num_kv_heads=2,
            ffn_dim=128,
            seq_len=256,
            qk_norm=True,
            peri_ln=True,
            peri_ln_init="gpt_scaled",
            split_qkv_projections=True,
            ffn_bias=False,
            dropout=0.0,
        )
        model = DecoderTransformer(cfg).cuda().eval()
        compiled = torch.compile(model)
        doc_a = [1] + [4 + (i % 55) for i in range(120)] + [2]  # 122 tokens
        doc_b = [1] + [4 + ((i + 17) % 55) for i in range(132)] + [2]  # 134 tokens -> total 256
        packed = torch.tensor([doc_a + doc_b], dtype=torch.long, device="cuda")
        standalone_b = torch.tensor([doc_b], dtype=torch.long, device="cuda")

        doc_ids, pos_ids = compute_doc_ids_and_positions(packed, bos_id=1)
        block_mask, attn_mask = build_intra_doc_mask(doc_ids, use_flex=True)
        self.assertIsNotNone(block_mask)
        self.assertIsNone(attn_mask)

        with torch.no_grad():
            flex_logits = compiled(packed, position_ids=pos_ids, block_mask=block_mask)
            b_logits = model(standalone_b)

        torch.testing.assert_close(
            flex_logits[:, len(doc_a) :], b_logits, rtol=1e-3, atol=1e-3,
        )

        # Also verify BF16 compiled forward + backward runs cleanly with finite gradients.
        model.train()
        model.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = compiled(packed, position_ids=pos_ids, block_mask=block_mask).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in model.parameters()
        ))


class PretrainingMaskingTrainerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.device_patch = patch(
            "components.generic_trainer._select_device", return_value=torch.device("cpu")
        )
        self.device_patch.start()
        self.trainers: list[PretrainingTrainer] = []

    def tearDown(self):
        for tr in self.trainers:
            tr.close()
        self.device_patch.stop()
        self.directory.cleanup()

    def _write_packed_artifact(self, name: str, blocks: list[list[int]]):
        directory = self.root / "datasets" / name
        directory.mkdir(parents=True)
        stream = [tok for blk in blocks for tok in blk] + [3]  # trailing PAD sentinel
        data = struct.pack(f"<{len(stream)}H", *stream)
        (directory / "tokens-0.bin").write_bytes(data)
        metadata = {
            "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
            "token_count": len(stream),
            "shards": [
                {
                    "file": "tokens-0.bin",
                    "tokens": len(stream),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
            ],
            "tokenizer": {
                "vocab_size": 32,
                "sha256": "tok-sha",
                "special_token_ids": {"unk": 0, "bos": 1, "eos": 2, "pad": 3},
            },
        }
        (directory / "metadata.json").write_text(json.dumps(metadata))

    def test_midtrain_preset_and_loss_masking_and_resume(self):
        # 8-token packed blocks: doc1 (4 toks) + doc2 (3 toks) + PAD (1 tok)
        blocks = [
            [1, 10, 11, 2, 1, 12, 2, 3],
            [1, 13, 14, 15, 2, 1, 16, 2],
            [1, 17, 2, 1, 18, 19, 2, 3],
            [1, 20, 21, 22, 23, 24, 2, 3],
        ]
        self._write_packed_artifact("train", blocks)
        self._write_packed_artifact("val", blocks[:2])

        cfg = PretrainingConfig.from_dict({
            "name": "midtrain_test",
            "train_dataset": {"path": "train"},
            "validation_dataset": {"path": "val"},
            "model": {
                "vocab_size": 32, "n_blocks": 1, "embed_dim": 16, "attn_heads": 4,
                "ffn_dim": 32, "seq_len": 8, "dropout": 0.0,
            },
            "optimizer": {"kind": "adamw", "adamw": {"fused": False}, "schedule": {"warmup_steps": 1}},
            "training": {
                "batch_size": 2, "grad_accum_steps": 1, "epochs": 1,
                "intra_doc_masking": True, "ignore_pad_tokens": True, "z_loss_coefficient": 1e-4,
            },
            "evaluation": {"interval_steps": 1, "steps": 1},
            "runtime": {
                "dataset_dir": str(self.root / "datasets"),
                "output_dir": str(self.root / "runs"),
                "runs_csv": str(self.root / "results.csv"),
                "num_workers": 0, "pin_memory": False, "compile_model": False,
            },
            "logging": {"console": False},
        })
        trainer = PretrainingTrainer(cfg)
        self.trainers.append(trainer)

        # Verify target masking:
        # Block 0: inputs  = [1, 10, 11, 2, 1, 12, 2, 3]
        #          targets = [10, 11, 2, 1, 12, 2, 3, 1]
        # Masked positions:
        #   idx 3 (inputs==2 -> targets==1, EOS->BOS bridge) -> -100
        #   idx 6 (inputs==2 -> targets==3, EOS->PAD)        -> -100
        #   idx 7 (inputs==3 -> targets==1, PAD->next BOS)   -> -100
        # Supervised EOS positions: idx 2 (targets==2) and idx 5 (targets==2) MUST remain 2!
        inputs = torch.tensor([blocks[0]], dtype=torch.long)
        targets = torch.tensor([[10, 11, 2, 1, 12, 2, 3, 1]], dtype=torch.long)
        masked = trainer._mask_targets(inputs, targets)[0].tolist()
        self.assertEqual(masked, [10, 11, 2, -100, 12, 2, -100, -100])

        trainer.train()
        self.assertEqual(trainer.global_step, 2)
        self.assertIsNotNone(trainer.validation_loss)

        # Verify midtrain_4k_config preset resolves cleanly.
        preset = prepare_config(
            "300m_tuned_config",
            None,
            {
                "name": "midtrain_4k_trial",
                "init.base_checkpoint": "runs/base",
                "training.z_loss_coefficient": 1e-4,
            },
            extends=["midtrain_4k_config"],
        )
        self.assertEqual(preset.model.seq_len, 4096)
        self.assertEqual(preset.model.rope_scaling.kind, "yarn")
        self.assertTrue(preset.training.intra_doc_masking)
        self.assertTrue(preset.training.ignore_pad_tokens)
        self.assertAlmostEqual(preset.training.z_loss_coefficient, 1e-4)

        # Backward compatibility: legacy training signature without the two new flags matches default False.
        old_sig = {
            "model": cfg.model.to_dict(),
            "training": {
                k: v for k, v in cfg.training.to_dict().items()
                if k not in {"intra_doc_masking", "ignore_pad_tokens"}
            },
        }
        new_default_sig = {
            "model": cfg.model.to_dict(),
            "training": {
                **old_sig["training"],
                "intra_doc_masking": False,
                "ignore_pad_tokens": False,
            },
        }
        self.assertTrue(matches_training_signature(old_sig, new_default_sig))


class BestFitPackerTests(unittest.TestCase):
    def test_best_fit_packing_invariants_and_token_block_dataset_alignment(self):
        mod = _load_pack_midtrain()
        seq_len = 16
        bos, eos, pad = 1, 2, 3
        packer = mod.BestFitPacker(
            seq_len=seq_len, bos_id=bos, eos_id=eos, pad_id=pad, min_remainder_tokens=4,
        )

        # Mix of short docs, exact-length doc, and long (> seq_len) doc with remainder.
        docs = [
            [bos, 10, 11, 12, 13, 14, 15, eos],          # 8
            [bos, 20, 21, 22, 23, 24, 25, eos],          # 8 (pairs perfectly with above -> 16)
            [bos] + list(range(30, 44)) + [eos],         # 16 exact
            [bos] + list(range(50, 70)) + [eos],         # 22 -> 16 full + 6 remainder (starts at pos 0)
            [bos, 80, 81, 82, 83, 84, 85, 86, 87, eos],  # 10 (fills the 6-tok remainder bin -> 16!)
            [bos, 90, 91, 92, 93, eos],                  # 6 (leftover padded with 10 PADs)
        ]
        for d in docs:
            packer.add_document(d)

        blocks = packer.flush_blocks(random.Random(0))
        self.assertEqual(len(blocks), 5)
        for blk in blocks:
            self.assertEqual(len(blk), seq_len)
            # Every EOS inside a block (except trailing PAD or final position) must be followed by BOS or PAD.
            for i in range(seq_len - 1):
                if blk[i] == eos:
                    self.assertIn(blk[i + 1], (bos, pad))
            # PAD tokens only appear as a contiguous suffix.
            if pad in blk:
                first_pad = blk.index(pad)
                self.assertTrue(all(t == pad for t in blk[first_pad:]))

        # Write to a temp flat_token_stream with 1 trailing PAD sentinel and verify TokenBlockDataset.
        with tempfile.TemporaryDirectory() as tmp:
            art = Path(tmp)
            stream = [tok for blk in blocks for tok in blk] + [pad]
            data = struct.pack(f"<{len(stream)}H", *stream)
            (art / "tokens-0.bin").write_bytes(data)
            meta = {
                "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                "token_count": len(stream),
                "shards": [{"file": "tokens-0.bin", "tokens": len(stream), "sha256": hashlib.sha256(data).hexdigest()}],
                "tokenizer": {"vocab_size": 128, "sha256": "abc"},
            }
            (art / "metadata.json").write_text(json.dumps(meta))
            ds = TokenBlockDataset(art, sequence_length=seq_len)
            self.assertEqual(len(ds), len(blocks))
            for idx, expected_blk in enumerate(blocks):
                x, y = ds[idx]
                self.assertEqual(x.tolist(), expected_blk)
                self.assertEqual(len(y), seq_len)

    def test_source_char_bounds_filter(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        mod = _load_pack_midtrain()
        with tempfile.TemporaryDirectory() as tmp:
            pq_path = Path(tmp) / "sample.parquet"
            pq.write_table(
                pa.Table.from_pydict({"text": ["short", "x" * 100, "y" * 20000]}),
                pq_path,
            )
            src = mod.SourceInput(name="web", path=pq_path, max_tokens=None, min_chars=10, max_chars=15999)
            stats = {"skipped_char_bounds": 0}
            kept = list(mod._iter_source_texts(src, text_column="text", seed=0, stats=stats))
            self.assertEqual(kept, ["x" * 100])
            self.assertEqual(stats["skipped_char_bounds"], 2)


if __name__ == "__main__":
    unittest.main()
