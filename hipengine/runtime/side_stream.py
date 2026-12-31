"""A second stream for launches that may run beside those of the caller's stream."""

from __future__ import annotations

from collections.abc import Callable

from hipengine.core.hip import HipRuntime


class SideStream:
    """Forks from a stream and joins it again, on the GPU. The host waits for neither.

    The forked launches start after everything that the stream had before, and what the stream gets after the join
    waits for them. In between both run at once, so neither may write what the other reads or writes.
    """

    def __init__(self, runtime: HipRuntime) -> None:
        self.runtime = runtime
        self._stream = self._start = self._done = 0
        self._open = False

    def fork(self, stream: int, launch: Callable[[int], None]) -> None:
        """Queue what ``launch`` queues on the stream it gets, beside what ``stream`` gets until :meth:`join`."""

        if self._open:
            raise RuntimeError("the side stream was not joined")
        runtime = self.runtime
        if not self._stream:
            # Not a blocking one: those run in turn with the null stream, which the engine uses.
            self._stream = runtime.stream_create(nonblocking=True)
        self._start = self._start or runtime.event_create()
        self._done = self._done or runtime.event_create()
        runtime.event_record(self._start, stream)
        runtime.stream_wait_event(self._stream, self._start)
        self._open = True
        try:
            launch(self._stream)
            runtime.event_record(self._done, self._stream)
        except BaseException:
            self.abandon()
            raise

    def join(self, stream: int) -> None:
        if not self._open:
            raise RuntimeError("the side stream has nothing to join")
        self.runtime.stream_wait_event(stream, self._done)
        self._open = False

    def abandon(self) -> None:
        """After an error between the two: wait on the host, so that the operands may be freed or used again."""

        if self._open:
            self._open = False
            self.runtime.stream_synchronize(self._stream)

    def close(self) -> None:
        self.abandon()
        stream, events = self._stream, (self._start, self._done)
        self._stream = self._start = self._done = 0
        if stream:
            self.runtime.stream_synchronize(stream)
            self.runtime.stream_destroy(stream)
        for event in events:
            if event:
                self.runtime.event_destroy(event)


__all__ = ["SideStream"]
