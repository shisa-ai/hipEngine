"""A second queue for prompt work that the main one need not wait for at once."""
from __future__ import annotations

import contextlib


class SideQueue:
    """One more stream of a runner, and the two events that tie it to the main one.

    Kernels on both streams share the device, so this pays where one of them leaves units or memory idle. The work in
    ``beside`` starts after everything the main stream has been given and runs beside what follows there, until
    ``join``. Nothing that follows before ``join`` may touch what that work writes, or write what it reads.
    """

    def __init__(self, runtime):
        self.runtime, self.pending = runtime, False
        with contextlib.ExitStack() as stack:
            self.stream = runtime.stream_create()
            stack.callback(runtime.stream_destroy, self.stream)
            self._fork, self._done = runtime.event_create(), runtime.event_create()
            stack.callback(runtime.event_destroy, self._fork)
            stack.callback(runtime.event_destroy, self._done)
            self._owned = stack.pop_all()

    @contextlib.contextmanager
    def beside(self, main: int):
        self.join(main)  # Of work whose main part failed before it came to that.
        self.runtime.event_record(self._fork, main)
        self.runtime.stream_wait_event(self.stream, self._fork)
        self.pending = True
        try:
            yield self.stream
            self.runtime.event_record(self._done, self.stream)
        except BaseException:
            # Nothing waits for an event that was not recorded, so wait for the work itself.
            self.pending = False
            self.runtime.stream_synchronize(self.stream)
            raise

    def join(self, main: int) -> None:
        """Let what the main stream gets from here on wait for the work in ``beside``."""

        if self.pending:
            self.pending = False
            self.runtime.stream_wait_event(main, self._done)

    def close(self) -> None:
        self._owned.close()
