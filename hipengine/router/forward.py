"""Pass one HTTP exchange to a worker over its Unix socket, unbuffered."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

import httptools

Send = Callable[[dict[str, Any]], Awaitable[None]]
_READ_BYTES = 1 << 16
_HOP_BY_HOP = frozenset({
    b"connection", b"keep-alive", b"proxy-connection", b"te", b"trailer",
    b"transfer-encoding", b"upgrade", b"expect", b"content-length",
})
# The public server adds its own.
_REPLACED_RESPONSE_HEADERS = frozenset({
    b"connection", b"keep-alive", b"transfer-encoding", b"date", b"server",
})


class WorkerGone(Exception):
    """The worker closed the connection before it finished its response."""


class Exchange:
    """One request to a worker, which either side can end early."""

    def __init__(self) -> None:
        self._writer: asyncio.StreamWriter | None = None
        self.aborted = False
        # Set from the response head.
        self.started = False
        self.event_stream = False
        self._status = 0
        self._headers: list[tuple[bytes, bytes]] = []
        self._chunks: list[bytes] = []
        self._head_complete = False
        self._complete = False
        self._parser = httptools.HttpResponseParser(self)

    def abort(self) -> None:
        """Drop the connection; the worker cancels a request whose client is gone."""

        self.aborted = True
        if self._writer is not None:
            self._writer.transport.abort()

    # httptools callbacks
    def on_header(self, name: bytes, value: bytes) -> None:
        name = name.lower()
        if name == b"content-type" and value.startswith(b"text/event-stream"):
            self.event_stream = True
        if name not in _REPLACED_RESPONSE_HEADERS:
            self._headers.append((name, value))

    def on_headers_complete(self) -> None:
        self._status = self._parser.get_status_code()
        self._head_complete = True

    def on_body(self, data: bytes) -> None:
        self._chunks.append(data)

    def on_message_complete(self) -> None:
        self._complete = True

    async def run(
        self,
        socket_path: str,
        *,
        method: str,
        target: bytes,
        headers: list[tuple[bytes, bytes]],
        body: bytes,
        send: Send,
    ) -> None:
        """Send the request and relay the response as it arrives."""

        try:
            reader, writer = await asyncio.open_unix_connection(socket_path)
        except OSError as exc:
            raise WorkerGone(str(exc)) from exc
        self._writer = writer
        try:
            if self.aborted:
                return
            head = [method.encode("ascii") + b" " + target + b" HTTP/1.1"]
            head += [name + b": " + value for name, value in headers if name not in _HOP_BY_HOP]
            head += [b"content-length: %d" % len(body), b"connection: close", b"", b""]
            writer.write(b"\r\n".join(head) + body)
            await writer.drain()
            while not self._complete:
                data = await reader.read(_READ_BYTES)
                if not data:
                    raise WorkerGone("connection closed")
                self._parser.feed_data(data)
                if self._head_complete and not self.started:
                    self.started = True
                    await send({
                        "type": "http.response.start",
                        "status": self._status,
                        "headers": self._headers,
                    })
                    if method == "HEAD":
                        break
                if self._chunks:
                    chunk = b"".join(self._chunks)
                    self._chunks.clear()
                    await send({"type": "http.response.body", "body": chunk, "more_body": True})
            await send({"type": "http.response.body", "body": b""})
        except (OSError, httptools.HttpParserError) as exc:
            raise WorkerGone(str(exc)) from exc
        finally:
            writer.close()


async def get_json(
    socket_path: str, target: str, *, api_key: str | None = None
) -> tuple[int, Mapping[str, Any]]:
    """Read one JSON endpoint of a worker."""

    status = 0
    body = bytearray()

    async def collect(message: dict[str, Any]) -> None:
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        else:
            body.extend(message["body"])

    headers = [(b"host", b"worker")]
    if api_key:
        headers.append((b"authorization", f"Bearer {api_key}".encode()))
    await Exchange().run(
        socket_path, method="GET", target=target.encode("ascii"), headers=headers, body=b"",
        send=collect,
    )
    return status, json.loads(bytes(body))
