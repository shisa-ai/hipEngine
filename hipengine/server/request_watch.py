"""Say, without being asked, where a request is stuck.

From outside, a server that stops answering looks the same whether the GPU, the engine's
thread or the handling of a request has stopped. ``RequestWatch`` looks at all three while a
request runs. If nothing finishes for ``limit_s``, it logs which one it is, and the stacks
that show it.

Something finishes when a wait for the GPU ends, or a request begins or ends. Every step of a
model waits for the GPU at least once, so a slow answer is not a stuck one. Without a HIP GPU
the engine's own steps count instead. A client that gives up does not end what was reported:
as long as the engine is blocked in the same place, it stays stuck.
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from hipengine.core.gpu_stall import StallGuard
from hipengine.core.hip import loaded_hip_runtime

_LOG = logging.getLogger("uvicorn.error")  # The server's own log.
_PACKAGE = str(Path(__file__).resolve().parents[1])
# Code that runs a model, as opposed to code that waits for it.
_ENGINE = tuple(f"{_PACKAGE}/{part}" for part in ("generation/", "runtime/", "kvcache/", "speculative/", "loading/", "kernels/"))
_FRAMES = 8


def _guard() -> StallGuard | None:
    return getattr(loaded_hip_runtime(), "stall_guard", None)


def _stacks() -> dict[int, list[tuple[str, int, str]]]:
    """Every other thread's (file, line, function), innermost first."""

    stacks = {}
    for thread, frame in sys._current_frames().items():
        if thread != threading.get_ident():
            stack = stacks[thread] = []
            while frame is not None:
                stack.append((frame.f_code.co_filename, frame.f_lineno, frame.f_code.co_name))
                frame = frame.f_back
    return stacks


def _place(stack: list[tuple[str, int, str]]) -> str:
    """The innermost line of ours, or of anybody."""

    file, line, name = next((frame for frame in stack if frame[0].startswith(_PACKAGE)), stack[0] if stack else ("?", 0, "?"))
    return f"{name} ({file.removeprefix(_PACKAGE + '/')}:{line})"


class RequestWatch:
    """Watches the generation requests of one server. ``llm`` returns its model, or None before it is loaded."""

    def __init__(self, llm: Callable[[], Any], *, limit_s: float = 30.0,
                 guard: Callable[[], StallGuard | None] = _guard) -> None:
        self._llm, self._limit_s, self._guard = llm, float(limit_s), guard
        self._running: dict[object, float] = {}
        self._changes = 0  # Requests that began or ended.
        self._lock, self._idle = threading.Lock(), threading.Event()
        self._thread: threading.Thread | None = None

    def begin(self) -> Callable[[], None]:
        """A request runs from now until the returned function is called."""

        request = object()
        with self._lock:
            self._running[request] = time.monotonic()
            self._changes += 1
            self._idle.clear()
            if self._thread is None:
                self._thread = threading.Thread(target=self._watch, name="hipengine-request-watch", daemon=True)
                self._thread.start()

        def end() -> None:
            with self._lock:
                if self._running.pop(request, None) is not None:
                    self._changes += 1
                if not self._running:
                    self._idle.set()

        return end

    def _watch(self) -> None:
        seen, since, next_report = (None, None), time.monotonic(), self._limit_s
        while True:
            self._idle.wait(self._limit_s / 6)
            now, steps = time.monotonic(), self._steps()
            stays = next_report > self._limit_s and steps == seen[1] and self._blocked_s() >= self._limit_s / 2
            with self._lock:
                if not self._running and not stays:
                    self._thread = None
                    break
                state = self._changes, steps
            if state != seen and not stays:
                self._over(now - since, next_report)
                seen, since, next_report = state, now, self._limit_s
                continue
            seen = state
            if now - since >= next_report:
                next_report *= 2
                try:
                    _LOG.warning("%s", self.report(now - since))
                except Exception:  # A report must never cost the server anything.
                    _LOG.exception("could not report a stuck request")
            if self._idle.is_set():
                time.sleep(self._limit_s / 6)
        self._over(time.monotonic() - since, next_report)

    def _driver(self) -> Any:
        """The state of the engine's own thread, or None if the model runs in the thread that asked for it."""

        activity = getattr(getattr(self._llm(), "_text_generator", None), "driver_activity", None)
        return None if activity is None else activity()

    def _blocked_s(self) -> float:
        """How long the longest wait for the GPU, or the engine's current step, has taken."""

        guard, activity = self._guard(), self._driver()
        return max((0.0 if activity is None else activity.busy_s,
                    *(wait.seconds for wait in (() if guard is None else guard.waiting()))))

    def _steps(self) -> int | None:
        guard = self._guard()
        return guard.finished if guard is not None else getattr(self._driver(), "steps", None)

    def _over(self, seconds: float, next_report: float) -> None:
        if next_report > self._limit_s:
            _LOG.warning("REQUEST_STUCK is over: something finished after %.0f s", seconds)

    def report(self, seconds: float) -> str:
        """Which of the three has stopped, and the stacks of all threads that run our code."""

        stacks, names = _stacks(), {thread.ident: thread.name for thread in threading.enumerate()}
        with self._lock:
            ages = sorted((time.monotonic() - began for began in self._running.values()), reverse=True)
        head = (f"REQUEST_STUCK: nothing has finished for {seconds:.0f} s, with {len(ages)} request(s) running"
                f"{f', the oldest for {ages[0]:.0f} s' if ages else ''}. {self._where(stacks, names)}")
        ours = [(thread, stack) for thread, stack in stacks.items() if any(f[0].startswith(_PACKAGE) for f in stack)
                and not stack[0][0].endswith("/core/gpu_stall.py")]
        return "\n".join([head, *(
            f"  {names.get(thread, thread)}: " + " < ".join(
                f"{Path(file).name}:{line} {name}" for file, line, name in stack[:_FRAMES])
            for thread, stack in ours)])

    def _where(self, stacks: Mapping[int, list[tuple[str, int, str]]], names: Mapping[int | None, str]) -> str:
        guard = self._guard()
        waits = [] if guard is None else sorted(guard.waiting(), key=lambda wait: -wait.seconds)
        if waits and waits[0].seconds >= self._limit_s / 2:
            wait = waits[0]
            tried = (f"its compute queues were remapped {wait.remaps} time(s) without effect" if wait.remaps else
                     "no queue could be remapped" if guard.active else "there is no queue recovery on this GPU")
            return (f"The GPU: thread {names.get(wait.thread, wait.thread)} has waited {wait.seconds:.0f} s for it in "
                    f"{_place(stacks.get(wait.thread, []))}, and {tried}.")
        activity = self._driver()
        if activity is None:
            busy = next((stack for stack in stacks.values()
                         if any(frame[0].startswith(_ENGINE) for frame in stack)), None)
            if busy is not None:
                return f"The engine: it is in {_place(busy)} and does not wait for the GPU."
        else:
            if not activity.alive:
                return "The engine: its thread has ended."
            if activity.busy_s >= self._limit_s / 2:
                return (f"The engine: its thread has been in {_place(stacks.get(activity.thread, []))} for "
                        f"{activity.busy_s:.0f} s and does not wait for the GPU.")
            if activity.requests or activity.queued:
                return (f"The engine's schedule: its thread runs but gets nothing done for {activity.requests} active "
                        f"request(s) and {activity.queued} waiting command(s).")
        return ("The request itself: the engine has no work for it. It was not submitted, its result was not picked up, "
                "or its client does not read.")
