"""Checks for local artifact paths, scaling evaluation, and Modal's wrapper interfaces."""
import ast
import csv
import importlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from config import ModelConfig
from config.serialization import dump_toml
from model import DecoderTransformer

ROOT = Path(__file__).resolve().parents[1]


def _write_uint16_artifact(
    root: Path,
    tokens: list[int],
    *,
    vocab_size: int | None = None,
    fixed_evaluation_sample: dict | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    data = torch.tensor(tokens, dtype=torch.uint16).numpy().tobytes()
    (root / "shard_0.bin").write_bytes(data)
    metadata: dict[str, object] = {
        "storage": {"dtype": "uint16", "endianness": "little", "layout": "flat_token_stream"},
        "token_count": len(tokens),
        "shards": [{"file": "shard_0.bin", "tokens": len(tokens)}],
    }
    if vocab_size is not None:
        metadata["tokenizer"] = {"vocab_size": vocab_size}
    if fixed_evaluation_sample is not None:
        metadata["fixed_evaluation_sample"] = fixed_evaluation_sample
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return root


def _fake_modal_module() -> SimpleNamespace:
    class NotFoundError(Exception):
        pass

    class FakeImage:
        def __getattr__(self, _name: str):
            return lambda *args, **kwargs: self

    fake_image_cls = MagicMock()
    fake_image_cls.debian_slim.return_value = FakeImage()

    class FakeVolume:
        def __init__(self) -> None:
            self.commit = MagicMock()
            self.reload = MagicMock()
            self.with_mount_options = MagicMock(return_value=self)

    class FakeApp:
        def __init__(self, name: str, image=None) -> None:
            self.name = name
            self.image = image

        def function(self, *args, **kwargs):
            return lambda fn: fn

        def local_entrypoint(self, *args, **kwargs):
            return lambda fn: fn

    return SimpleNamespace(
        Image=fake_image_cls,
        Volume=SimpleNamespace(from_name=MagicMock(side_effect=lambda *a, **kw: FakeVolume())),
        App=FakeApp,
        Function=MagicMock(),
        is_local=MagicMock(return_value=False),
        exception=SimpleNamespace(NotFoundError=NotFoundError),
        concurrent=lambda *a, **kw: (lambda fn: fn),
        web_server=lambda *a, **kw: (lambda fn: fn),
    )


class RepositoryInterfaceTests(unittest.TestCase):
    def test_modal_paths_work_locally_and_under_root(self):
        modal = SimpleNamespace(is_local=lambda: True)

        wrappers = [
            ('src/scaling/modal_evaluate_base.py', 'LOCAL_EVALUATIONS_CSV', 'scaling_loss.csv'),
        ]
        for relative, setting, filename in wrappers:
            path = ROOT / relative
            # Execute the real module preamble without constructing cloud resources.
            tree = ast.parse(path.read_text())
            preamble = []
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == 'image'
                    for target in node.targets
                ):
                    break
                preamble.append(node)
            code = compile(ast.Module(body=preamble, type_ignores=[]), str(path), 'exec')
            for local in [True, False]:
                with self.subTest(wrapper=relative, local=local), patch.dict('sys.modules', modal=modal), patch.object(modal, 'is_local', return_value=local):
                    namespace = {'__file__': str(path if local else Path('/root') / path.name)}
                    exec(code, namespace)
                    expected = ROOT / 'artifacts/results' / filename if local else Path('/outputs') / filename
                    self.assertEqual(namespace[setting], expected)

    def test_scaling_evaluation_resolves_validation_prefix_with_legacy_string_booleans(self):
        (ROOT / 'artifacts').mkdir(parents=True, exist_ok=True)
        module = importlib.import_module('src.scaling.evaluate_base')
        config = ModelConfig(
            vocab_size=16,
            n_blocks=1,
            embed_dim=8,
            attn_heads=2,
            ffn_dim=16,
            seq_len=4,
            dropout=0.0,
            qk_norm=False,
            split_qkv_projections=False,
            canon_layers=False,
        )
        model = DecoderTransformer(config).eval()
        for prefix in [None, '', 'production_16k']:
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory(dir=ROOT / 'artifacts') as folder:
                root = Path(folder)
                val_name = f'validation_{prefix}' if prefix else 'validation'
                train_name = f'train_{prefix}_smoke' if prefix else 'train_smoke'
                _write_uint16_artifact(root / val_name, [i % 16 for i in range(13)], vocab_size=16)
                (root / train_name).mkdir()
                (root / train_name / 'metadata.json').write_text(json.dumps({'token_count': 100}))

                hyperparameters = {
                    'VOCAB_SIZE': 16,
                    'N_BLOCKS': 1,
                    'EMBED_DIM': 8,
                    'ATTN_HEADS': 2,
                    'FFN_DIM': 16,
                    'DROPOUT': '0.0',
                    'SEQ_LEN': 4,
                    'ROPE_BASE': 10000.0,
                    'QK_NORM': 'False',
                    'SPLIT_QKV_PROJECTIONS': 'False',
                    'CANON_LAYERS': 'False',
                    'DATASET_VARIANT': 'smoke',
                }
                if prefix is not None:
                    hyperparameters['DATASET_PREFIX'] = prefix
                ckpt_path = root / 'legacy.pt'
                torch.save({'hyperparameters': hyperparameters, 'model_state_dict': model.state_dict()}, ckpt_path)

                output = root / 'evaluation.csv'
                with patch('sys.argv', ['evaluate_base', '--model', str(ckpt_path), '--csv', str(output)]), \
                     patch.object(module, 'DATASET_DIR', root), \
                     patch.object(module, 'BATCH_SIZE', 2), \
                     patch.object(module, 'NUM_WORKERS', 0), \
                     patch.object(module, 'PIN_MEMORY', False), \
                     patch.object(module.torch.cuda, 'is_available', return_value=False):
                    module.main()
                with output.open() as file:
                    row = next(csv.DictReader(file))
                self.assertEqual(row['tokenizer'], prefix or '')
                self.assertEqual(row['train_tokens'], '100')
                self.assertEqual(
                    int(row['parameters']),
                    sum(p.numel() for p in model.parameters() if p.requires_grad) - model.embeddings.weight.numel(),
                )
                self.assertGreater(float(row['validation_loss']), 0.0)

    def test_scaling_evaluation_run_directory_checkpoint_selection_and_vocab_check(self):
        module = importlib.import_module('src.scaling.evaluate_base')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run_dir = root / 'runs' / 'scale_run'
            checkpoints = run_dir / 'checkpoints'
            checkpoints.mkdir(parents=True)

            val_dir = _write_uint16_artifact(
                root / 'datasets' / 'validation_16k',
                [i % 16 for i in range(25)],
                vocab_size=16,
                fixed_evaluation_sample={
                    'sequence_length': 4,
                    'block_count': 2,
                    'blocks': [{'start_token': 4}, {'start_token': 12}],
                },
            )
            bad_val_dir = _write_uint16_artifact(
                root / 'datasets' / 'validation_bad',
                [i % 16 for i in range(13)],
                vocab_size=32,
            )

            expected_losses = {}
            for step, rope in ((2, 102.0), (4, 104.0)):
                cfg = ModelConfig(
                    vocab_size=16,
                    n_blocks=1,
                    embed_dim=8,
                    attn_heads=2,
                    ffn_dim=16,
                    seq_len=4,
                    rope_base=rope,
                    dropout=0.0,
                )
                model = DecoderTransformer(cfg).eval()
                toml_text = dump_toml({
                    'name': 'scale_run',
                    'model': cfg.to_dict(),
                    'train_dataset': {'path': 'train_16k'},
                    'validation_dataset': {'path': 'validation_16k'},
                })
                torch.save({
                    'format_version': 1,
                    'full_state': True,
                    'config_toml': toml_text,
                    'trainer_state': {
                        'model': model.state_dict(),
                        'progress': {'tokens_seen': 1000 * step},
                    },
                }, checkpoints / f'step_{step:08d}.pt')

                from components.data import TokenBlockDataset
                ds = TokenBlockDataset(val_dir, 4)
                inputs, targets = zip(*(ds[i] for i in range(len(ds))))
                with torch.no_grad():
                    logits = model(torch.stack(inputs))
                    expected_losses[step] = torch.nn.functional.cross_entropy(
                        logits.flatten(0, 1), torch.stack(targets).flatten()
                    ).item()

            output = root / 'scaling_loss.csv'
            with patch('sys.argv', ['evaluate_base', '--model', str(run_dir), '--csv', str(output)]), \
                 patch.object(module, 'DATASET_DIR', root / 'datasets'), \
                 patch.object(module, 'BATCH_SIZE', 1), \
                 patch.object(module, 'NUM_WORKERS', 0), \
                 patch.object(module, 'PIN_MEMORY', False), \
                 patch.object(module.torch.cuda, 'is_available', return_value=False):
                module.main()

            with patch('sys.argv', [
                'evaluate_base',
                '--model', str(run_dir),
                '--checkpoint', 'checkpoints/step_00000002.pt',
                '--csv', str(output),
            ]), \
                 patch.object(module, 'DATASET_DIR', root / 'datasets'), \
                 patch.object(module, 'BATCH_SIZE', 1), \
                 patch.object(module, 'NUM_WORKERS', 0), \
                 patch.object(module, 'PIN_MEMORY', False), \
                 patch.object(module.torch.cuda, 'is_available', return_value=False):
                module.main()

            with output.open(newline='') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['tokenizer'], '16k')
            self.assertEqual(rows[0]['train_tokens'], '4000')
            self.assertAlmostEqual(float(rows[0]['validation_loss']), expected_losses[4], places=5)
            self.assertEqual(rows[1]['train_tokens'], '2000')
            self.assertAlmostEqual(float(rows[1]['validation_loss']), expected_losses[2], places=5)

            with patch('sys.argv', [
                'evaluate_base',
                '--model', str(run_dir),
                '--dataset', str(bad_val_dir),
                '--csv', str(output),
            ]), \
                 patch.object(module, 'DATASET_DIR', root / 'datasets'), \
                 patch.object(module, 'NUM_WORKERS', 0), \
                 patch.object(module, 'PIN_MEMORY', False), \
                 patch.object(module.torch.cuda, 'is_available', return_value=False):
                with self.assertRaisesRegex(ValueError, 'vocabulary size'):
                    module.main()

    def test_scaling_evaluation_rejects_path_traversal_and_malformed_csv(self):
        module = importlib.import_module('src.scaling.evaluate_base')
        cfg = ModelConfig(vocab_size=16, n_blocks=1, embed_dim=8, attn_heads=2, ffn_dim=16, seq_len=4, qk_norm=True)
        model = DecoderTransformer(cfg).eval()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ckpt_path = root / 'legacy.pt'
            torch.save({
                'hyperparameters': {
                    'VOCAB_SIZE': 16, 'N_BLOCKS': 1, 'EMBED_DIM': 8,
                    'ATTN_HEADS': 2, 'FFN_DIM': 16, 'DROPOUT': 0.0,
                    'SEQ_LEN': 4, 'ROPE_BASE': 10000.0, 'QK_NORM': True,
                    'DATASET_PREFIX': '../escape', 'DATASET_VARIANT': 'smoke',
                },
                'model_state_dict': model.state_dict(),
            }, ckpt_path)
            csv_path = root / 'out.csv'
            with patch('sys.argv', ['evaluate_base', '--model', str(ckpt_path), '--csv', str(csv_path)]), \
                 patch.object(module, 'DATASET_DIR', root), \
                 patch.object(module.torch.cuda, 'is_available', return_value=False):
                with self.assertRaisesRegex(ValueError, 'invalid DATASET_PREFIX'):
                    module.main()

            with self.assertRaisesRegex(ValueError, "must not contain '..'"):
                module._resolve_dataset_child(root, '../escape')

            bad_csv = root / 'bad.csv'
            bad_csv.write_text('wrong,header,columns\n', encoding='utf-8')
            with patch('sys.argv', ['evaluate_base', '--model', str(ckpt_path), '--csv', str(bad_csv)]):
                with self.assertRaisesRegex(ValueError, 'unexpected evaluation CSV columns'):
                    module.main()

    def test_modal_evaluate_base_path_resolution_env_allowlist_and_commit_on_success(self):
        fake_modal = _fake_modal_module()
        with patch.dict(sys.modules, {'modal': fake_modal}):
            sys.modules.pop('src.scaling.modal_evaluate_base', None)
            modal_eval = importlib.import_module('src.scaling.modal_evaluate_base')
            try:
                self.assertEqual(modal_eval._remote_model_path('my_run'), '/outputs/runs/my_run')
                self.assertEqual(modal_eval._remote_model_path('runs/my_run'), '/outputs/runs/my_run')
                self.assertEqual(modal_eval._remote_model_path('legacy.pt'), '/outputs/models/legacy.pt')
                self.assertEqual(modal_eval._remote_model_path('models/legacy.pt'), '/outputs/models/legacy.pt')
                self.assertEqual(modal_eval._remote_model_path('/outputs/runs/my_run'), '/outputs/runs/my_run')
                for bad in ('', '../escape', '/etc/passwd'):
                    with self.subTest(bad=bad), self.assertRaises(ValueError):
                        modal_eval._remote_model_path(bad)

                with self.assertRaisesRegex(ValueError, 'unsupported evaluation environment variables'):
                    modal_eval.evaluate('my_run', {'LD_PRELOAD': '/tmp/evil.so'})

                modal_eval.output_volume.commit.reset_mock()
                with patch('subprocess.run', side_effect=subprocess.CalledProcessError(1, ['cmd'])):
                    with self.assertRaises(subprocess.CalledProcessError):
                        modal_eval.evaluate('my_run', {'BATCH_SIZE': '8'})
                modal_eval.output_volume.commit.assert_not_called()

                modal_eval.output_volume.commit.reset_mock()
                expected_row = {
                    'tokenizer': '16k',
                    'parameters': '100',
                    'train_tokens': '5000',
                    'validation_loss': '2.5',
                }
                with patch.dict(os.environ, {'BATCH_SIZE': 'original'}, clear=False), \
                     patch('subprocess.run') as run_mock, \
                     patch.object(modal_eval, '_read_last_evaluation_result', return_value=expected_row):
                    result = modal_eval.evaluate(
                        'my_run',
                        {'BATCH_SIZE': '16'},
                        checkpoint='checkpoints/step_00000002.pt',
                        dataset='validation_16k',
                        tokenizer='16k',
                        train_tokens=5000,
                    )
                    self.assertEqual(result, expected_row)
                    self.assertEqual(os.environ['BATCH_SIZE'], 'original')
                    cmd = run_mock.call_args.args[0]
                    self.assertIn('--checkpoint', cmd)
                    self.assertIn('--dataset', cmd)
                    self.assertIn('--tokenizer', cmd)
                    self.assertIn('--train-tokens', cmd)
                    passed_env = run_mock.call_args.kwargs['env']
                    self.assertEqual(passed_env['BATCH_SIZE'], '16')
                    self.assertEqual(passed_env['DATASET_DIR'], modal_eval.DATASET_MOUNT_PATH)
                modal_eval.output_volume.commit.assert_called_once_with()
            finally:
                sys.modules.pop('src.scaling.modal_evaluate_base', None)


if __name__ == '__main__':
    unittest.main()
