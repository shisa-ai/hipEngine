"""Progress of a model load, read from how much device memory it has taken."""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from collections.abc import Mapping
from typing import Any

from hipengine.loading import resolve_model_path
from hipengine.runtime.context_length import weight_file_bytes
from hipengine.server.config import _LOGGER
from hipengine.server.startup import _format_bytes

_BAR_CELLS = 28
_REDRAW_SECONDS = 0.5
_LOG_SECONDS = 10.0
# The rate comes from recent samples only: shards the page cache already holds
# load many times faster than shards read from disk.
_RATE_WINDOW_SECONDS = 15.0
_MIN_RATE_SECONDS = 2.0


def model_weight_bytes(model: str) -> int | None:
    """Bytes of the model's weight files, or ``None`` when they cannot be found."""

    try:
        return weight_file_bytes(resolve_model_path(model)) or None
    except OSError:
        return None


def _format_seconds(seconds: float) -> str:
    whole = max(0, round(seconds))
    if whole < 60:
        return f"{whole}s"
    if whole < 3600:
        return f"{whole // 60}m{whole % 60:02d}s"
    return f"{whole // 3600}h{whole % 3600 // 60:02d}m"


class ModelLoadProgress:
    """One load's progress: redrawn in place on a terminal, logged elsewhere."""

    def __init__(self, model: str, *, start_memory: Mapping[str, Any] | None) -> None:
        self.model = model
        self.model_bytes = model_weight_bytes(model)
        self._start_used = 0 if start_memory is None else int(start_memory["used_bytes"])
        # Without a memory reading there is nothing to redraw, only a line to log.
        self._interactive = (
            start_memory is not None and sys.stderr.isatty() and "NO_COLOR" not in os.environ
        )
        self._drawn = False
        self._started = time.perf_counter()
        self._samples: deque[tuple[float, int]] = deque([(0.0, 0)])

    @property
    def interval(self) -> float:
        """Seconds to wait between two updates."""

        return _REDRAW_SECONDS if self._interactive else _LOG_SECONDS

    def update(self, memory: Mapping[str, Any] | None) -> None:
        if memory is None:
            if not self._interactive:
                _LOGGER.info("MODEL_LOAD: preparing model=%s (GPU usage unavailable)", self.model)
            return
        fields = self.fields(memory, time.perf_counter() - self._started)
        if not self._interactive:
            _LOGGER.info("%s", " ".join(fields))
            return
        # A line wider than the terminal wraps, and "\r" then redraws only its tail.
        try:
            columns = os.get_terminal_size(sys.stderr.fileno()).columns
        except (OSError, ValueError):
            columns = 0
        while columns and len(fields) > 1 and len(" ".join(fields)) >= columns:
            fields.pop()
        print(f"\r{' '.join(fields)}\x1b[K", end="", file=sys.stderr, flush=True)
        self._drawn = True

    def finish(self) -> None:
        """Leave the redrawn line, so that the next log line starts on its own."""

        if self._drawn:
            print(file=sys.stderr, flush=True)
            self._drawn = False

    def fields(self, memory: Mapping[str, Any], elapsed: float) -> list[str]:
        """The parts of the progress line, the most useful first."""

        used = int(memory["used_bytes"])
        loaded = max(0, used - self._start_used)
        rate = self._recent_rate(loaded, elapsed)
        time_text = f"elapsed {_format_seconds(elapsed)}"
        vram = f"VRAM {_format_bytes(used)}/{_format_bytes(int(memory['total_bytes']))}"
        if self.model_bytes is None:
            return [f"MODEL_LOAD: preparing model={self.model}", time_text, vram]
        ratio = min(1.0, loaded / self.model_bytes)
        filled = int(ratio * _BAR_CELLS)
        bar = "#" * filled + "-" * (_BAR_CELLS - filled)
        if rate and ratio < 1.0:
            time_text = f"ETA {_format_seconds((self.model_bytes - loaded) / rate)}"
        return [
            f"MODEL_LOAD: [{bar}] {ratio * 100:5.1f}%",
            time_text,
            *([] if rate is None else [f"{_format_bytes(int(rate))}/s"]),
            f"approx {_format_bytes(loaded)}/{_format_bytes(self.model_bytes)}",
            vram,
        ]

    def _recent_rate(self, loaded: int, elapsed: float) -> float | None:
        """Bytes per second over the recent samples; ``None`` until they span long enough."""

        samples = self._samples
        samples.append((elapsed, loaded))
        while len(samples) > 2 and elapsed - samples[0][0] > _RATE_WINDOW_SECONDS:
            samples.popleft()
        since, before = samples[0]
        if elapsed - since < _MIN_RATE_SECONDS:
            return None
        return max(0, loaded - before) / (elapsed - since)


__all__ = ["ModelLoadProgress", "model_weight_bytes"]
