"""Bounded background page-cache pre-warm for large read-only mappings.

The helper is deliberately small: a daemon worker walks a mapping in bounded
chunks through a caller-provided explicit read callback, checks cancellation
and available memory between chunks, and publishes a telemetry snapshot.  It
does not rely on ``madvise``/``posix_fadvise`` readahead because those hints
were measured ineffective on the compressed btrfs store used by hipEngine.
"""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock, Thread
import time
from typing import Any


def available_memory_bytes(path: str = "/proc/meminfo") -> int | None:
    """Return Linux ``MemAvailable`` in bytes, or ``None`` when unavailable."""

    try:
        with open(path, "r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    fields = line.split()
                    if len(fields) >= 2:
                        return int(fields[1]) * 1024
    except (OSError, ValueError):
        return None
    return None


class BackgroundPageCacheWarmer:
    """Walk a mapping in bounded chunks on one cancellable daemon thread."""

    def __init__(
        self,
        touch_chunk: Callable[[int, int], Any],
        total_rows: int,
        *,
        chunk_rows: int = 262_144,
        min_available_bytes: int = 0,
        available_memory: Callable[[], int | None] | None = None,
        on_start: Callable[[], None] | None = None,
        on_finish: Callable[[], None] | None = None,
        name: str = "hipengine-page-cache-prewarm",
    ) -> None:
        if not callable(touch_chunk):
            raise TypeError("touch_chunk must be callable")
        total = int(total_rows)
        chunk = int(chunk_rows)
        minimum = int(min_available_bytes)
        if total <= 0 or chunk <= 0:
            raise ValueError("total_rows and chunk_rows must be positive")
        if minimum < 0:
            raise ValueError("min_available_bytes must be non-negative")
        self._touch_chunk = touch_chunk
        self._total_rows = total
        self._chunk_rows = chunk
        self._min_available_bytes = minimum
        self._available_memory = available_memory
        self._on_start = on_start
        self._on_finish = on_finish
        self._name = str(name)
        self._lock = Lock()
        self._thread: Thread | None = None
        self._started = False
        self._cancel = False
        self._closed = False
        self._complete = False
        self._rows_done = 0
        self._chunks = 0
        self._started_ns = 0
        self._finished_ns = 0
        self._stopped_reason = "not_started"
        self._error: BaseException | None = None
        self._available_at_start: int | None = None

    @property
    def thread(self) -> Thread | None:
        with self._lock:
            return self._thread

    @property
    def running(self) -> bool:
        with self._lock:
            return self._started and not self._complete and self._thread is not None

    @property
    def complete(self) -> bool:
        with self._lock:
            return self._complete and self._stopped_reason == "complete"

    def start(self) -> "BackgroundPageCacheWarmer":
        with self._lock:
            if self._closed:
                raise RuntimeError("page-cache warmer is closed")
            if self._started:
                raise RuntimeError("page-cache warmer is already started")
            self._started = True
            self._started_ns = time.perf_counter_ns()
            thread = Thread(target=self._run, name=self._name, daemon=True)
            self._thread = thread
        thread.start()
        return self

    def _memory_bytes(self) -> int | None:
        reader = self._available_memory or available_memory_bytes
        return reader()

    def _run(self) -> None:
        offset = 0
        stopped = "complete"
        try:
            if self._on_start is not None:
                self._on_start()
            self._available_at_start = self._memory_bytes()
            while offset < self._total_rows:
                with self._lock:
                    if self._cancel:
                        stopped = "cancelled"
                        break
                if self._min_available_bytes:
                    available = self._memory_bytes()
                    with self._lock:
                        self._available_at_start = available
                    if available is not None and available < self._min_available_bytes:
                        stopped = "memory_gate"
                        break
                count = min(self._chunk_rows, self._total_rows - offset)
                self._touch_chunk(offset, count)
                offset += count
                with self._lock:
                    self._rows_done = offset
                    self._chunks += 1
                # Yield so a short-lived runner can cancel between chunks.
                time.sleep(0)
        except BaseException as exc:  # publish failures to the consumer
            stopped = "error"
            with self._lock:
                self._error = exc
        finally:
            if self._on_finish is not None:
                try:
                    self._on_finish()
                except BaseException as exc:
                    if self._error is None:
                        self._error = exc
                        stopped = "error"
            with self._lock:
                self._stopped_reason = stopped
                self._complete = True
                self._finished_ns = time.perf_counter_ns()
                self._thread = None

    def wait(self, timeout: float | None = None) -> bool:
        """Join the worker and return whether it has finished."""

        with self._lock:
            thread = self._thread
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            return self._complete

    def cancel(self) -> None:
        with self._lock:
            self._cancel = True

    def close(self, *, timeout: float | None = None) -> None:
        """Cancel and join the worker before its caller releases the mapping."""

        self.cancel()
        with self._lock:
            thread = self._thread
            self._closed = True
        if thread is not None:
            thread.join(timeout)
        with self._lock:
            if self._thread is thread and thread is not None and not thread.is_alive():
                self._thread = None

    def telemetry(self) -> dict[str, Any]:
        with self._lock:
            elapsed_ns = 0
            if self._started_ns:
                finished = self._finished_ns or time.perf_counter_ns()
                elapsed_ns = max(0, finished - self._started_ns)
            return {
                "total_rows": self._total_rows,
                "chunk_rows": self._chunk_rows,
                "min_available_bytes": self._min_available_bytes,
                "available_memory_at_start": self._available_at_start,
                "rows_done": self._rows_done,
                "chunks": self._chunks,
                "elapsed_s": elapsed_ns / 1e9,
                "running": self._started and not self._complete and self._thread is not None,
                "complete": self._complete and self._stopped_reason == "complete",
                "stopped_reason": self._stopped_reason,
                "error": None if self._error is None else repr(self._error),
                "cancelled": self._cancel,
            }


__all__ = ["BackgroundPageCacheWarmer", "available_memory_bytes"]
