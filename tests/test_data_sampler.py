"""The shared epoch sampler remains restartable with spawned worker prefetch."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from components.data import EpochBatchSampler, TokenBlockDataset


class EpochSamplerTests(unittest.TestCase):
    def test_cursor_ignores_spawned_worker_prefetch(self):
        dataset = TensorDataset(torch.arange(25))
        sampler = EpochBatchSampler(len(dataset), 2, 42)
        epoch_zero = list(sampler)
        loader = DataLoader(
            dataset, batch_sampler=sampler, num_workers=2,
            generator=torch.Generator().manual_seed(42), multiprocessing_context="spawn",
        )
        iterator = iter(loader)
        self.assertEqual(next(iterator)[0].tolist(), epoch_zero[0])
        del iterator
        sampler.set_epoch(0, 1)
        self.assertEqual(list(sampler), epoch_zero[1:])
        sampler.set_epoch(1)
        self.assertNotEqual(list(sampler), epoch_zero)
        self.assertEqual(len(list(sampler)), 12)

    def test_token_block_dataset_rejects_zero_token_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tokens = torch.arange(12, dtype=torch.int64).to(torch.uint16)
            (root / "shard_0.bin").write_bytes(b"")
            (root / "shard_1.bin").write_bytes(tokens.numpy().tobytes())
            (root / "metadata.json").write_text(json.dumps({
                "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
                "token_count": 12,
                "shards": [
                    {"file": "shard_0.bin", "tokens": 0},
                    {"file": "shard_1.bin", "tokens": 12},
                ],
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one token"):
                TokenBlockDataset(root, 4)


if __name__ == "__main__":
    unittest.main()
