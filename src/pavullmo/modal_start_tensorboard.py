"""Start or reuse a persistent TensorBoard deployment for a Modal output Volume."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import modal

OUTPUT_MOUNT = "/outputs"
EVENT_CACHE = "/tmp/tensorboard-events"
TENSORBOARD_PORT = 6006
REFRESH_SECONDS = 15
FUNCTION_NAME = "tensorboard"

image = modal.Image.debian_slim(python_version="3.12")
if modal.is_local():
    image = image.pip_install("tensorboard==2.21.0")

app = modal.App("pavullmo-tensorboard-launcher")


def tensorboard_app_name(output_volume: str) -> str:
    """Use a bounded, deterministic deployment name for each output Volume."""
    identity = hashlib.sha256(output_volume.encode()).hexdigest()[:16]
    return f"pavullmo-tensorboard-{identity}"


def _write_atomic(source: Path, target: Path) -> None:
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with source.open("rb") as incoming, os.fdopen(fd, "wb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _sync_events(
    volume: modal.Volume,
    source_root: Path,
    cache_root: Path,
    *,
    file_state: dict[Path, tuple[int, int]] | None = None,
) -> None:
    # TensorBoard keeps event files open. Read a local mirror so those handles
    # cannot prevent Volume.reload(), and never copy checkpoints or other outputs.
    if cache_root.is_symlink():
        raise ValueError(f"refusing symlink TensorBoard cache root: {cache_root}")
    print("TensorBoard: reloading output Volume", flush=True)
    volume.reload()
    cache_root.mkdir(parents=True, exist_ok=True)
    source_real = source_root.resolve()
    cache_real = cache_root.resolve()
    files = copied_bytes = 0
    seen_targets: set[Path] = set()
    for source in source_root.rglob("events.out.tfevents.*"):
        rel = source.relative_to(source_root)
        if source.is_symlink() or any(
            (source_root / Path(*rel.parts[:i])).is_symlink()
            for i in range(1, len(rel.parts))
        ):
            continue
        if not source.is_file() or not source.resolve().is_relative_to(source_real):
            continue
        current = cache_root
        for part in rel.parent.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"refusing to sync events through cache symlink: {current}")
            current.mkdir(exist_ok=True)
        target = current / rel.name
        if target.is_symlink():
            raise ValueError(f"refusing to overwrite cache symlink: {target}")
        if not target.parent.resolve().is_relative_to(cache_real):
            raise ValueError(f"cache target escapes cache root: {target}")
        seen_targets.add(target)
        src_stat = source.stat()
        src_size = src_stat.st_size
        src_sig = (src_size, src_stat.st_mtime_ns)
        if (
            file_state is not None
            and file_state.get(rel) == src_sig
            and target.is_file()
            and target.stat().st_size == src_size
        ):
            files += 1
            continue

        target_exists = target.is_file()
        target_size = target.stat().st_size if target_exists else 0
        same_size_changed = (
            file_state is not None
            and rel in file_state
            and file_state[rel] != src_sig
            and target_size == src_size
        )
        if target_exists and target_size <= src_size and not same_size_changed:
            if target_size < src_size:
                with source.open("rb") as incoming, target.open("ab") as outgoing:
                    incoming.seek(target_size)
                    shutil.copyfileobj(incoming, outgoing)
                    copied_bytes += outgoing.tell() - target_size
        else:
            _write_atomic(source, target)
            copied_bytes += src_size

        if file_state is not None:
            file_state[rel] = src_sig
        files += 1

    for cached in list(cache_root.rglob("events.out.tfevents.*")):
        if not cached.is_symlink() and cached.is_file() and cached not in seen_targets:
            cached.unlink(missing_ok=True)
    if file_state is not None:
        for stale_rel in [rel for rel in file_state if (cache_root / rel) not in seen_targets]:
            del file_state[stale_rel]

    print(f"TensorBoard: refreshed {files} event files, copied {copied_bytes} bytes", flush=True)


def _tensorboard_command(cache: Path, port: int) -> list[str]:
    # The native data server avoids scanning large histories in pure Python on
    # every reload. Open event handles remain on the local mirror, not the Volume.
    return [
        sys.executable, "-m", "tensorboard.main", "--logdir", str(cache),
        "--host", "0.0.0.0", "--port", str(port),
        "--reload_interval", "5", "--load_fast=true",
    ]


def _serve_tensorboard() -> None:
    """Modal web-server startup; its container remains warm between training runs."""
    volume = modal.Volume.from_name(os.environ["TENSORBOARD_OUTPUT_VOLUME"])
    source, cache = Path(OUTPUT_MOUNT), Path(EVENT_CACHE)
    file_state: dict[Path, tuple[int, int]] = {}
    _sync_events(volume, source, cache, file_state=file_state)
    process = subprocess.Popen(_tensorboard_command(cache, TENSORBOARD_PORT))

    def refresh() -> None:
        print("TensorBoard: refresh worker started", flush=True)
        while process.poll() is None:
            time.sleep(REFRESH_SECONDS)
            try:
                _sync_events(volume, source, cache, file_state=file_state)
            except Exception:
                logging.exception("Unable to refresh TensorBoard events; retrying next interval")
        print(f"TensorBoard: process exited with code {process.returncode}", flush=True)
        os._exit(process.returncode or 1)

    threading.Thread(target=refresh, daemon=True).start()


def _create_dashboard(output_volume: str, *, public: bool = False) -> modal.App:
    volume = modal.Volume.from_name(output_volume, create_if_missing=True)
    dashboard = modal.App(tensorboard_app_name(output_volume), image=image)
    dashboard.function(
        name=FUNCTION_NAME, cpu=1.0, memory=2048,
        min_containers=1, max_containers=1,
        volumes={OUTPUT_MOUNT: volume.with_mount_options(read_only=True)},
        env={"TENSORBOARD_OUTPUT_VOLUME": output_volume},
    )(modal.concurrent(max_inputs=32)(
        modal.web_server(
            TENSORBOARD_PORT,
            startup_timeout=120,
            requires_proxy_auth=not public,
        )(_serve_tensorboard)
    ))
    return dashboard


def ensure_tensorboard(
    output_volume: str, *, restart: bool = False, public: bool = False
) -> str:
    """Deploy once per Volume, independently of the lifetime of a training App."""
    name = tensorboard_app_name(output_volume)
    if restart:
        _create_dashboard(output_volume, public=public).deploy(strategy="recreate")
    try:
        url = modal.Function.from_name(name, FUNCTION_NAME).get_web_url()
    except modal.exception.NotFoundError:
        _create_dashboard(output_volume, public=public).deploy()
        url = modal.Function.from_name(name, FUNCTION_NAME).get_web_url()
    if not url:
        raise RuntimeError(f"Modal TensorBoard deployment '{name}' has no web URL")
    return url


@app.local_entrypoint()
def main(
    output_volume: str = "pavullmo-training",
    restart: bool = False,
    public: bool = False,
) -> None:
    """Start independently with `modal run .../modal_start_tensorboard.py`."""
    mode = "public" if public else "proxy-auth"
    print(f"TensorBoard ({mode}): {ensure_tensorboard(output_volume, restart=restart, public=public)}")
    print(f"Stop with: modal app stop {tensorboard_app_name(output_volume)}")
