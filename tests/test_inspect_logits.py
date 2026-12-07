"""Unit tests for logit inspection CLI and finite-logit JSON responses."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

import torch

from config import ModelConfig
from model import DecoderTransformer
from src.evaluation import inspect_logits


def _fake_tokenizer(vocab_size: int = 16):
    return SimpleNamespace(
        vocab_size=lambda: vocab_size,
        bos_id=lambda: 1,
        eos_id=lambda: 2,
        encode=lambda prompt, out_type=int: [4, 5] if prompt else [],
        id_to_piece=lambda token_id: f"tok_{token_id}",
    )


class InspectLogitsTests(unittest.TestCase):
    def test_parse_args_accepts_model_dir_and_checkpoint(self):
        args = inspect_logits.parse_args(
            ["run_dir", "tok.model", "--checkpoint", "checkpoints/step_00000002.pt", "--port", "9001"]
        )
        self.assertEqual(args.model_dir, Path("run_dir"))
        self.assertEqual(args.tokenizer, Path("tok.model"))
        self.assertEqual(args.checkpoint, Path("checkpoints/step_00000002.pt"))
        self.assertEqual(args.port, 9001)

    def test_step_endpoint_serves_valid_json_and_rejects_nonfinite_logits(self):
        cfg = ModelConfig(
            vocab_size=16,
            n_blocks=1,
            embed_dim=8,
            attn_heads=2,
            ffn_dim=16,
            seq_len=8,
            dropout=0.0,
        )
        model = DecoderTransformer(cfg).eval()
        tokenizer = _fake_tokenizer(16)
        handler_cls = inspect_logits.make_handler(model, tokenizer, torch.device("cpu"), 16, 8)
        handler_cls.log_message = lambda *args, **kwargs: None

        server = HTTPServer(("127.0.0.1", 0), handler_cls)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/api/step"
            req = urllib.request.Request(
                url,
                data=json.dumps({"prompt": "ciao"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
            self.assertFalse(payload["done"])
            self.assertEqual(payload["token_ids"], [1, 4, 5])
            self.assertEqual(len(payload["tokens"]), 16)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        class NanModel(torch.nn.Module):
            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((input_ids.size(0), input_ids.size(1), 16))
                out[0, -1, 0] = float("nan")
                return out

        bad_handler_cls = inspect_logits.make_handler(
            NanModel(), tokenizer, torch.device("cpu"), 16, 8
        )
        bad_handler_cls.log_message = lambda *args, **kwargs: None
        bad_server = HTTPServer(("127.0.0.1", 0), bad_handler_cls)
        bad_thread = threading.Thread(target=bad_server.serve_forever, daemon=True)
        bad_thread.start()
        try:
            url = f"http://127.0.0.1:{bad_server.server_port}/api/step"
            req = urllib.request.Request(
                url,
                data=json.dumps({"prompt": "ciao"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            error_payload = json.loads(ctx.exception.read().decode("utf-8"))
            ctx.exception.close()
            self.assertIn("non-finite logits", error_payload["error"])
        finally:
            bad_server.shutdown()
            bad_server.server_close()
            bad_thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
