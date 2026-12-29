"""The HTTP server process: how it stops, and the ready file it publishes."""

from __future__ import annotations

import signal
import socket
from pathlib import Path
from types import FrameType

import uvicorn

from hipengine.server.ready_file import clear_ready_file, publish_ready_file


class HTTPServer(uvicorn.Server):
    """Stops in order on Ctrl-C and SIGTERM, then lets the process end normally.

    The first signal finishes what is running. A second Ctrl-C sets ``hurried``:
    the subclass cancels its requests, and the rest of the shutdown still runs. A
    third one ends the process, for when the shutdown itself is stuck.
    """

    def __init__(self, config: uvicorn.Config, ready_file: Path | None) -> None:
        super().__init__(config)
        self._ready_file = ready_file
        self.hurried = False

    def handle_exit(self, sig: int, frame: FrameType | None) -> None:
        # Does not call uvicorn's own method. That one raises the signal again after
        # the shutdown: Ctrl-C then ends in a traceback, and SIGTERM kills the process
        # before its exit handlers have waited for the GPU. Its second Ctrl-C also
        # skips the application's shutdown, which closes the model.
        if self.should_exit and sig == signal.SIGINT:
            if self.hurried:
                self.die(sig)
            self.hurried = True
        self.should_exit = True

    def die(self, sig: int) -> None:
        """End the process now, as the signal would without a handler."""

        clear_ready_file(self._ready_file)
        signal.signal(sig, signal.SIG_DFL)
        signal.raise_signal(sig)

    async def startup(self, sockets: list[socket.socket] | None = None) -> None:
        await super().startup(sockets=sockets)
        # Only now does the listening socket exist.
        if self.started and not self.should_exit:
            publish_ready_file(self._ready_file)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        try:
            await super().shutdown(sockets=sockets)
        finally:
            clear_ready_file(self._ready_file)
