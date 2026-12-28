"""One model's server process: start it, wait until it serves, stop it."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import site
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import hipengine
from hipengine.router.forward import WorkerGone, get_json
from hipengine.router.spec import ModelSpec

_POLL_SECONDS = 0.1
# Beyond the worker's own drain time, for releasing device memory.
_STOP_MARGIN_SECONDS = 20.0


class WorkerFailed(Exception):
    """The worker exited or gave up before it could serve."""


def _worker_command() -> list[str]:
    # -P: the worker runs in the user's directory, which must not supply modules.
    return [sys.executable, "-P", "-m", "hipengine.server"]


def _worker_env(spec: ModelSpec, gpu_env: Mapping[str, str], api_key: str | None) -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if not key.startswith("HIPENGINE_")}
    env.update(spec.env)
    env.update(gpu_env)
    if api_key:
        # Not an argument: those are visible to every user of the machine.
        env["HIPENGINE_API_KEY"] = api_key
    root = str(Path(hipengine.__file__).resolve().parent.parent)
    if root not in site.getsitepackages():
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
    return env


class Worker:
    """A running worker process and the socket it serves on."""

    def __init__(self, process: asyncio.subprocess.Process, socket_path: Path, status_path: Path):
        self._process = process
        self._status_path = status_path
        self.socket_path = str(socket_path)

    @classmethod
    async def start(
        cls,
        spec: ModelSpec,
        *,
        directory: Path,
        label: str,
        gpu_env: Mapping[str, str],
        api_key: str | None,
        log_args: tuple[str, ...],
    ) -> Worker:
        socket_path, status_path = directory / f"{label}.sock", directory / f"{label}.json"
        for stale in (socket_path, status_path):
            stale.unlink(missing_ok=True)
        try:
            process = await asyncio.create_subprocess_exec(
                *_worker_command(), *spec.worker_args, "--eager-load",
                "--served-model-name", spec.name, *log_args,
                "--uds", str(socket_path), "--supervisor-status", str(status_path),
                cwd=spec.cwd,
                env=_worker_env(spec, gpu_env, api_key),
                # The worker exits when this pipe closes, so it cannot outlive
                # the router and keep its GPU memory.
                stdin=asyncio.subprocess.PIPE,
                # Ctrl-C reaches the router alone, which then drains its workers.
                start_new_session=True,
            )
        except OSError as exc:
            raise WorkerFailed(f"cannot start the worker: {exc}") from exc
        return cls(process, socket_path, status_path)

    @property
    def pid(self) -> int:
        return self._process.pid

    async def wait_ready(self) -> None:
        """Return once the model serves. Loading has no time limit of its own."""

        while True:
            if self._process.returncode is not None:
                raise WorkerFailed(self._failure())
            if os.path.exists(self.socket_path):
                try:
                    status, payload = await get_json(self.socket_path, "/ready")
                except WorkerGone:
                    status, payload = 0, {}
                if status == 200:
                    return
                if payload.get("status") == "error":
                    error = payload["startup"]["error"] or {}
                    raise WorkerFailed(f"{error.get('message')}\n{error.get('guidance')}")
            await asyncio.sleep(_POLL_SECONDS)

    def _failure(self) -> str:
        try:
            report: Mapping[str, Any] = json.loads(self._status_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            code = self._process.returncode
            how = f"signal {-code}" if code is not None and code < 0 else f"exit code {code}"
            return f"the worker stopped with {how}; see the output of `hipengine serve`"
        return "\n".join(filter(None, (report["message"], report.get("guidance"))))

    async def wait(self) -> int:
        return await self._process.wait()

    async def stop(self, *, grace_seconds: float) -> None:
        """End the process; its GPU memory is free when this returns."""

        if self._process.returncode is None:
            self._process.send_signal(signal.SIGTERM)
            try:
                await asyncio.wait_for(self._process.wait(), grace_seconds + _STOP_MARGIN_SECONDS)
            except asyncio.TimeoutError:
                self.kill()
                await self._process.wait()
        for path in (Path(self.socket_path), self._status_path):
            path.unlink(missing_ok=True)

    def kill(self) -> None:
        if self._process.returncode is None:
            self._process.kill()
