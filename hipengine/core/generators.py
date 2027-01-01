"""Small helpers for generators that return something."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any


def drained(steps: Generator[Any, None, Any]) -> Any:
    """Run a generator to its end, for what it returns."""

    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


__all__ = ["drained"]
