"""One-helper-thread row prefetch for off-GPU table gathers.

Table row addresses depend only on token IDs, so a prefill chunk can gather
its host rows while the GPU runs earlier layers.  This module keeps the
concurrency contract small and explicit: one helper thread executes tasks in
order, results are keyed (for example by layer index), the consumer takes
results in order, and close() joins the thread before returning.  A worker
exception is re-raised to the consumer; cancellation is checked between
tasks because a blocking file read cannot be interrupted safely.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from threading import Condition, Thread, current_thread
from typing import Any


class ChunkRowPrefetcher:
    """Gather host table rows on one helper thread, in task order."""

    def __init__(
        self,
        tasks: Sequence[tuple[Hashable, Callable[[], Any]]],
        *,
        name: str = "hipengine-row-prefetch",
    ) -> None:
        if not tasks:
            raise ValueError("at least one prefetch task is required")
        keys: list[Hashable] = []
        normalized: list[tuple[Hashable, Callable[[], Any]]] = []
        for key, callback in tasks:
            if not callable(callback):
                raise TypeError(f"prefetch task {key!r} callback must be callable")
            if key in keys:
                raise ValueError(f"duplicate prefetch task key {key!r}")
            keys.append(key)
            normalized.append((key, callback))
        self._tasks = tuple(normalized)
        self._keys = frozenset(keys)
        self._name = str(name)
        self._condition = Condition()
        self._results: dict[Hashable, Any] = {}
        self._errors: dict[Hashable, BaseException] = {}
        self._worker_error: BaseException | None = None
        self._taken: set[Hashable] = set()
        self._started = False
        self._cancelled = False
        self._closed = False
        self._finished = False
        self._thread: Thread | None = None

    @property
    def thread(self) -> Thread | None:
        return self._thread

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def start(self) -> "ChunkRowPrefetcher":
        with self._condition:
            if self._closed:
                raise RuntimeError("row prefetcher is closed")
            if self._started:
                raise RuntimeError("row prefetcher is already started")
            self._started = True
            thread = Thread(target=self._run, name=self._name, daemon=True)
            self._thread = thread
        thread.start()
        return self

    def _run(self) -> None:
        try:
            for key, callback in self._tasks:
                with self._condition:
                    if self._cancelled or self._closed:
                        break
                try:
                    result = callback()
                except BaseException as exc:  # propagate the first worker failure
                    with self._condition:
                        self._errors[key] = exc
                        self._worker_error = exc
                        self._finished = True
                        self._condition.notify_all()
                    return
                with self._condition:
                    if self._cancelled or self._closed:
                        self._finished = True
                        self._condition.notify_all()
                        return
                    self._results[key] = result
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._finished = True
                self._condition.notify_all()

    def take(self, key: Hashable) -> Any:
        """Wait for and return one task result; each key may be taken once."""

        if key not in self._keys:
            raise KeyError(f"unknown prefetch task key {key!r}")
        with self._condition:
            if not self._started:
                raise RuntimeError("row prefetcher has not been started")
            if key in self._taken:
                raise RuntimeError(f"prefetch task {key!r} was already taken")
            while key not in self._results and key not in self._errors:
                if self._cancelled:
                    raise RuntimeError(f"prefetch task {key!r} was cancelled")
                if self._finished:
                    if self._worker_error is not None:
                        raise self._worker_error
                    raise RuntimeError(f"prefetch worker stopped before task {key!r}")
                self._condition.wait()
            if self._cancelled:
                raise RuntimeError(f"prefetch task {key!r} was cancelled")
            if key in self._errors:
                self._taken.add(key)
                raise self._errors[key]
            result = self._results.pop(key)
            self._taken.add(key)
            return result

    def cancel(self) -> None:
        with self._condition:
            self._cancelled = True
            self._condition.notify_all()

    def close(self, *, cancel: bool = True) -> None:
        """Stop accepting tasks and join the helper thread before returning."""

        with self._condition:
            if cancel:
                self._cancelled = True
            self._closed = True
            self._condition.notify_all()
            thread = self._thread
        if thread is not None and thread is not current_thread():
            thread.join()
        with self._condition:
            self._thread = None

    def __enter__(self) -> "ChunkRowPrefetcher":
        return self.start()

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = ["ChunkRowPrefetcher"]
