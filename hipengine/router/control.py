"""How ``hipengine add`` and its siblings reach a running router.

A Unix socket in a directory only its owner can enter. Commands can load any
path on this machine, so they are never reachable over HTTP or with an API key.
One connection carries one JSON request line and one JSON reply line.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import os
import socket
import stat
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from hipengine.router.pool import ModelPool, PoolRefused
from hipengine.router.spec import ModelSpec

_SOCKET = "control.sock"
_LINE_LIMIT = 1 << 20


def runtime_root() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR")
    return Path(base, "hipengine") if base else Path(f"/tmp/hipengine-{os.getuid()}")


class RouterDirectory:
    """The sockets of the router on one port, held for as long as it runs."""

    def __init__(self, port: int) -> None:
        root = runtime_root()
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = root.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise RuntimeError(f"{root} must be a directory that only you can enter")
        self.path = root / str(port)
        self.path.mkdir(mode=0o700, exist_ok=True)
        self._lock = os.open(self.path / "lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC, 0o600)
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(self._lock)
            raise RuntimeError(f"another hipEngine router already uses port {port}") from exc
        # The lock is ours, so what a killed router left here is stale.
        self._clear()

    @property
    def control_path(self) -> Path:
        return self.path / _SOCKET

    def _clear(self) -> None:
        for pattern in ("*.sock", "*.json"):
            for path in self.path.glob(pattern):
                path.unlink(missing_ok=True)

    def close(self) -> None:
        self._clear()
        os.close(self._lock)


class ControlServer:
    def __init__(self, pool: ModelPool, path: Path) -> None:
        self._path = path
        self._server: asyncio.AbstractServer | None = None
        self._running: set[asyncio.Task[Any]] = set()
        self._commands: dict[str, Callable[[Mapping[str, Any]], Awaitable[Any]]] = {
            "add": lambda q: pool.add(ModelSpec.from_json(q["spec"]), replace_holder=q["replace"]),
            "load": lambda q: pool.load(q["name"], replace_holder=q["replace"]),
            "unload": lambda q: pool.unload(q["name"], force=q["force"]),
            "remove": lambda q: pool.remove(q["name"], force=q["force"]),
            "pin": lambda q: self._now(pool.pin(q["name"], q["pinned"])),
            "ps": lambda q: self._now(None),
        }
        self._pool = pool

    @staticmethod
    async def _now(value: Any) -> Any:
        return value

    async def start(self) -> None:
        self._server = await asyncio.start_unix_server(
            self._serve, path=str(self._path), limit=_LINE_LIMIT
        )
        os.chmod(self._path, 0o600)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._path.unlink(missing_ok=True)
        if self._running:
            await asyncio.wait(self._running, timeout=1.0)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = json.loads(await reader.readline())
            # A command runs to its end even if the terminal that sent it closes.
            task = asyncio.ensure_future(self._run(request))
            self._running.add(task)
            task.add_done_callback(self._running.discard)
            writer.write(json.dumps(await asyncio.shield(task)).encode("utf-8") + b"\n")
            await writer.drain()
        except (OSError, ValueError):
            pass
        finally:
            writer.close()

    async def _run(self, request: Mapping[str, Any]) -> dict[str, Any]:
        command = self._commands.get(str(request.get("command")))
        if command is None:
            return {"error": "this router does not know that command; restart it"}
        try:
            model = await command(request)
        except PoolRefused as exc:
            return {"error": str(exc)}
        except (KeyError, TypeError) as exc:
            return {"error": f"malformed command: {exc!r}"}
        return {"name": None if model is None else model.spec.name, "models": self._pool.describe()}


class NoRouter(Exception):
    """There is no router to talk to, or no single one."""


def _connect(path: Path) -> socket.socket | None:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(str(path))
    except OSError:
        connection.close()
        return None
    return connection


def running_ports() -> list[int]:
    ports = []
    for path in sorted(runtime_root().glob(f"*/{_SOCKET}")):
        connection = _connect(path)
        if connection is not None:
            connection.close()
            ports.append(int(path.parent.name))
    return ports


def request(port: int | None, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Send one command to a router and wait for its result."""

    if port is None:
        ports = running_ports()
        if len(ports) > 1:
            raise NoRouter(f"several routers are running; choose one with --port ({ports})")
        if not ports:
            raise NoRouter("no hipEngine router is running; start one with `hipengine serve`")
        port = ports[0]
    connection = _connect(runtime_root() / str(port) / _SOCKET)
    if connection is None:
        raise NoRouter(f"no hipEngine router is running on port {port}")
    with connection, connection.makefile("rwb") as stream:
        stream.write(json.dumps(payload).encode("utf-8") + b"\n")
        stream.flush()
        line = stream.readline()
    if not line:
        raise NoRouter("the router stopped before it answered")
    return json.loads(line)
