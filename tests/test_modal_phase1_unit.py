"""Unit tests for check_environment, pretrain_modal, and modal_start_tensorboard without cloud deps."""

from __future__ import annotations

import importlib
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from config import PretrainingConfig
from pavullmo import check_environment


def _fake_modal_module() -> SimpleNamespace:
    class NotFoundError(Exception):
        pass

    class FakeImage:
        def __getattr__(self, _name: str):
            return lambda *args, **kwargs: self

    fake_image_cls = MagicMock()
    fake_image_cls.debian_slim.return_value = FakeImage()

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
        Volume=SimpleNamespace(from_name=MagicMock()),
        App=FakeApp,
        Function=MagicMock(),
        is_local=MagicMock(return_value=False),
        exception=SimpleNamespace(NotFoundError=NotFoundError),
        concurrent=lambda *a, **kw: (lambda fn: fn),
        web_server=MagicMock(return_value=lambda fn: fn),
    )


class CheckEnvironmentTests(unittest.TestCase):
    def test_exits_nonzero_without_cuda_or_bf16(self):
        with patch.object(check_environment.torch.cuda, "is_available", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                check_environment.main()
            self.assertEqual(ctx.exception.code, 1)

        fake_props = SimpleNamespace(name="FakeGPU", major=7, minor=5, total_memory=8 * 2**30)
        with patch.object(check_environment.torch.cuda, "is_available", return_value=True), \
             patch.object(check_environment.torch.cuda, "current_device", return_value=0), \
             patch.object(check_environment.torch.cuda, "get_device_properties", return_value=fake_props), \
             patch.object(check_environment.torch.cuda, "is_bf16_supported", return_value=False):
            with self.assertRaises(SystemExit) as ctx:
                check_environment.main()
            self.assertEqual(ctx.exception.code, 1)


class ModalPhase1StubbedTests(unittest.TestCase):
    def _import_with_fake_modal(self, module_name: str, fake_modal: SimpleNamespace):
        sys.modules.pop(module_name, None)
        module = importlib.import_module(module_name)
        return module

    def test_pretrain_modal_serializes_commits_bounds_join_and_preserves_training_error(self):
        fake_modal = _fake_modal_module()
        with patch.dict(sys.modules, {"modal": fake_modal}):
            pretrain_modal = self._import_with_fake_modal("pavullmo.pretrain_modal", fake_modal)
            try:
                # 1. Serialize periodic publisher commits with checkpoint_saved callbacks.
                in_flight = 0
                max_in_flight = 0
                count_lock = threading.Lock()
                periodic_done = threading.Event()
                volume = MagicMock()

                def slow_commit():
                    nonlocal in_flight, max_in_flight
                    with count_lock:
                        in_flight += 1
                        max_in_flight = max(max_in_flight, in_flight)
                    try:
                        time.sleep(0.02)
                        if volume.commit.call_count >= 1:
                            periodic_done.set()
                    finally:
                        with count_lock:
                            in_flight -= 1

                volume.commit.side_effect = slow_commit
                cfg = PretrainingConfig(name="serial_test")

                def fake_run_training(*args, checkpoint_saved, **kwargs):
                    self.assertTrue(periodic_done.wait(timeout=2), "periodic commit did not fire")
                    for _ in range(3):
                        checkpoint_saved()
                    return {"name": "serial_test", "global_step": 1, "total_steps": 1, "checkpoint": "x"}

                with patch.object(fake_modal.Volume, "from_name", return_value=volume), \
                     patch.object(pretrain_modal, "OUTPUT_COMMIT_SECONDS", 0.005), \
                     patch.object(pretrain_modal, "run_training", side_effect=fake_run_training):
                    result = pretrain_modal.train_remote(cfg.to_toml(), "", {}, "out-vol")
                self.assertEqual(result["name"], "serial_test")
                self.assertEqual(max_in_flight, 1)

                # 2. Preserve original training exception when finally commit also fails.
                failing_vol = MagicMock()
                failing_vol.commit.side_effect = OSError("commit boom")
                with patch.object(fake_modal.Volume, "from_name", return_value=failing_vol), \
                     patch.object(pretrain_modal, "OUTPUT_COMMIT_SECONDS", 60), \
                     patch.object(pretrain_modal, "run_training", side_effect=RuntimeError("train boom")):
                    with self.assertRaisesRegex(RuntimeError, "train boom"):
                        pretrain_modal.train_remote(cfg.to_toml(), "", {}, "out-vol")

                # 3. Raise finally commit error when training succeeded.
                with patch.object(fake_modal.Volume, "from_name", return_value=failing_vol), \
                     patch.object(pretrain_modal, "OUTPUT_COMMIT_SECONDS", 60), \
                     patch.object(pretrain_modal, "run_training", return_value={"ok": True}):
                    with self.assertRaisesRegex(OSError, "commit boom"):
                        pretrain_modal.train_remote(cfg.to_toml(), "", {}, "out-vol")

                # 4. Bounded join(timeout=15) logs warning if worker stays alive.
                fake_thread = MagicMock()
                fake_thread.is_alive.return_value = True
                with patch.object(pretrain_modal, "Thread", return_value=fake_thread), \
                     patch.object(pretrain_modal.logger, "warning") as warn:
                    with pretrain_modal._publish_outputs(MagicMock()):
                        pass
                fake_thread.join.assert_called_once_with(timeout=15)
                warn.assert_called_once()
            finally:
                sys.modules.pop("pavullmo.pretrain_modal", None)

    def test_modal_tensorboard_atomic_rewrite_skip_unchanged_prune_and_exit(self):
        fake_modal = _fake_modal_module()
        with patch.dict(sys.modules, {"modal": fake_modal}):
            tb = self._import_with_fake_modal("pavullmo.modal_start_tensorboard", fake_modal)
            try:
                with tempfile.TemporaryDirectory() as folder:
                    source = Path(folder) / "outputs"
                    cache = Path(folder) / "cache"
                    run_dir = source / "runs/r1/tensorboard"
                    run_dir.mkdir(parents=True)
                    ev1 = run_dir / "events.out.tfevents.1"
                    ev2 = run_dir / "events.out.tfevents.2"
                    ev1.write_bytes(b"hello")
                    ev2.write_bytes(b"second")

                    vol = MagicMock()
                    state: dict[Path, tuple[int, int]] = {}
                    tb._sync_events(vol, source, cache, file_state=state)
                    c1 = cache / "runs/r1/tensorboard/events.out.tfevents.1"
                    c2 = cache / "runs/r1/tensorboard/events.out.tfevents.2"
                    self.assertEqual(c1.read_bytes(), b"hello")
                    self.assertEqual(c2.read_bytes(), b"second")
                    inode_before = c1.stat().st_ino

                    # Unchanged file: skipped (0 bytes copied), inode preserved.
                    with patch.object(tb.shutil, "copyfileobj") as copy_mock:
                        tb._sync_events(vol, source, cache, file_state=state)
                        copy_mock.assert_not_called()

                    # Grown file: appended in-place, same inode.
                    ev1.write_bytes(b"hello world")
                    tb._sync_events(vol, source, cache, file_state=state)
                    self.assertEqual(c1.read_bytes(), b"hello world")
                    self.assertEqual(c1.stat().st_ino, inode_before)

                    # Same-size rewrite with newer mtime_ns while reader holds open fd:
                    # must use atomic replacement (new inode, open reader sees old bytes).
                    with c1.open("rb") as open_reader:
                        ev1.write_bytes(b"HELLO WORLD")
                        old_stat = ev1.stat()
                        os.utime(ev1, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 10_000_000))
                        tb._sync_events(vol, source, cache, file_state=state)
                        self.assertEqual(open_reader.read(), b"hello world")
                    self.assertEqual(c1.read_bytes(), b"HELLO WORLD")
                    self.assertNotEqual(c1.stat().st_ino, inode_before)

                    # Truncation (shorter file): atomic replacement as well.
                    inode_mid = c1.stat().st_ino
                    ev1.write_bytes(b"tiny")
                    tb._sync_events(vol, source, cache, file_state=state)
                    self.assertEqual(c1.read_bytes(), b"tiny")
                    self.assertNotEqual(c1.stat().st_ino, inode_mid)

                    # Pruning deleted source event files removes stale cache file and state key.
                    ev2.unlink()
                    tb._sync_events(vol, source, cache, file_state=state)
                    self.assertFalse(c2.exists())
                    self.assertNotIn(Path("runs/r1/tensorboard/events.out.tfevents.2"), state)

                # Refresh thread exits process cleanly when TensorBoard subprocess dies.
                for exit_code, expected_exit in ((137, 137), (0, 1)):
                    with self.subTest(exit_code=exit_code), tempfile.TemporaryDirectory() as folder:
                        fake_proc = MagicMock()
                        fake_proc.poll.return_value = exit_code
                        fake_proc.returncode = exit_code
                        exited = threading.Event()
                        exit_codes: list[int] = []

                        def fake_os_exit(code: int) -> None:
                            exit_codes.append(code)
                            exited.set()

                        with patch.dict(os.environ, {"TENSORBOARD_OUTPUT_VOLUME": "vol"}), \
                             patch.object(tb, "OUTPUT_MOUNT", str(Path(folder) / "out")), \
                             patch.object(tb, "EVENT_CACHE", str(Path(folder) / "cache")), \
                             patch.object(tb.modal.Volume, "from_name", return_value=MagicMock()), \
                             patch.object(tb.subprocess, "Popen", return_value=fake_proc), \
                             patch.object(tb.os, "_exit", side_effect=fake_os_exit):
                            Path(folder, "out").mkdir(exist_ok=True)
                            tb._serve_tensorboard()
                            self.assertTrue(exited.wait(2), "refresh worker did not exit on process death")
                        self.assertEqual(exit_codes, [expected_exit])

                # Proxy auth is enabled by default on _create_dashboard, and disabled only when public=True.
                fake_modal.web_server.reset_mock()
                tb._create_dashboard("vol")
                self.assertEqual(fake_modal.web_server.call_args.kwargs.get("requires_proxy_auth"), True)
                tb._create_dashboard("vol", public=True)
                self.assertEqual(fake_modal.web_server.call_args.kwargs.get("requires_proxy_auth"), False)

                # _sync_events skips source symlinks (file & dir) and refuses cache symlinks.
                with tempfile.TemporaryDirectory() as folder:
                    src = Path(folder) / "outputs"
                    cache = Path(folder) / "cache"
                    outside = Path(folder) / "outside"
                    outside.mkdir()
                    (outside / "events.out.tfevents.evil").write_bytes(b"secret")
                    (src / "runs/ok/tensorboard").mkdir(parents=True)
                    (src / "runs/ok/tensorboard/events.out.tfevents.ok").write_bytes(b"good")
                    (src / "runs/ok/tensorboard/events.out.tfevents.sym").symlink_to(
                        outside / "events.out.tfevents.evil"
                    )
                    (src / "runs/symdir").symlink_to(outside)

                    tb._sync_events(MagicMock(), src, cache, file_state={})
                    self.assertTrue((cache / "runs/ok/tensorboard/events.out.tfevents.ok").is_file())
                    self.assertFalse((cache / "runs/ok/tensorboard/events.out.tfevents.sym").exists())
                    self.assertFalse((cache / "runs/symdir/events.out.tfevents.evil").exists())

                    (cache / "runs/ok/tensorboard/events.out.tfevents.ok").unlink()
                    (cache / "runs/ok/tensorboard/events.out.tfevents.ok").symlink_to(outside / "pwn")
                    with self.assertRaisesRegex(ValueError, "symlink"):
                        tb._sync_events(MagicMock(), src, cache, file_state={})
            finally:
                sys.modules.pop("pavullmo.modal_start_tensorboard", None)

        fake_modal = _fake_modal_module()
        with patch.dict(sys.modules, {"modal": fake_modal}):
            pm = self._import_with_fake_modal("pavullmo.pretrain_modal", fake_modal)
            try:
                fn_mock = MagicMock()
                fn_mock.remote.return_value = {"name": "c", "global_step": 1, "total_steps": 1, "checkpoint": "x"}
                with patch.object(pm, "train_remote", MagicMock(with_options=MagicMock(return_value=fn_mock))), \
                     patch.object(fake_modal.Volume, "from_name"), \
                     patch.object(pm, "ensure_tensorboard", return_value="https://tb") as ensure_tb:
                    pm.main(config="10m_tuned_config", override="name=c")
                    ensure_tb.assert_called_once_with("pavullmo-training", public=False)
                    ensure_tb.reset_mock()
                    pm.main(config="10m_tuned_config", override="name=c", tensorboard_public=True)
                    ensure_tb.assert_called_once_with("pavullmo-training", public=True)
            finally:
                sys.modules.pop("pavullmo.pretrain_modal", None)


if __name__ == "__main__":
    unittest.main()
