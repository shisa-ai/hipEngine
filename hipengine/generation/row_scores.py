"""Scores that stay on the device: each row has a list of its likely tokens, and is read whole only if that is not enough."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any
import weakref

import numpy as np


class RowScores:
    """One row. ``numpy.asarray`` gives all of it."""

    def __init__(self, shortlist: Any | None, read: Callable[[], np.ndarray]) -> None:
        self.shortlist = shortlist  # None if too many tokens are near the best one.
        self.settled = False  # Its token has been chosen, so nobody needs the row once the device overwrites it.
        self._read, self._whole = read, None

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        self.keep()
        if self._whole is None:
            raise RuntimeError("the device has overwritten these scores")
        return np.array(self._whole, dtype=dtype, copy=bool(copy)) if copy else np.asarray(self._whole, dtype=dtype)

    def keep(self) -> None:
        """Read the row, if that has not been done."""

        if self._read is not None:
            self._whole, self._read = self._read(), None

    def before_overwriting(self) -> None:
        if not self.settled:
            self.keep()
        self._read = None


class DeviceScores:
    """The rows of one buffer of FP32 scores, which every pass of a model overwrites."""

    def __init__(self, shortlist: Any, read_row: Callable[[int], np.ndarray]) -> None:
        self._shortlist, self._read_row = shortlist, read_row  # A ``ShortlistKernel``, and what copies one row to the host.
        self._given: weakref.WeakSet[RowScores] = weakref.WeakSet()

    def rows(self, scores_ptr: int, temperatures: Sequence[float]) -> tuple[np.ndarray, list[RowScores]]:
        """The likeliest token of each row of the last pass, and its scores with a list for that temperature."""

        lists = self._shortlist(scores_ptr, temperatures)
        rows = [RowScores(found, lambda row=row: self._read_row(row)) for row, found in enumerate(lists)]
        self._given = weakref.WeakSet(rows)
        tokens = [int(np.argmax(np.asarray(row))) if row.shortlist is None else int(row.shortlist.ids[0]) for row in rows]
        return np.asarray(tokens, dtype=np.int64), rows

    def before_overwriting(self) -> None:
        """Save the rows that somebody may still ask for."""

        for row in list(self._given):
            row.before_overwriting()
        self._given = weakref.WeakSet()

    def close(self) -> None:
        self._shortlist.close()


class ScreenedRows:
    """Rows of a pass that only looked for likely tokens with a ``ScreenedHead``. Their inputs stay until the next pass."""

    def __init__(self, screen: Any, read_row: Callable[[int], np.ndarray]) -> None:
        self.most = screen.rows
        self._screen, self._read_row = screen, read_row  # What computes the whole scores of one row of the last pass.
        self._pass = object()

    def rows(self, inputs_ptr: int, temperatures: Sequence[float]) -> list[RowScores]:
        """Scores after each input, with a list for a draw at that temperature, or its likeliest token if all are 0."""

        held = self._pass = object()
        if any(temperatures):
            self._screen.launch_draws(inputs_ptr, temperatures)
            lists = self._screen.shortlists()
        else:
            self._screen.launch(inputs_ptr, len(temperatures))
            lists = self._screen.winners(len(temperatures))

        def read(row: int) -> np.ndarray:
            if self._pass is not held:
                raise RuntimeError("the device has overwritten these scores")
            return self._read_row(row)

        return [RowScores(found, partial(read, row)) for row, found in enumerate(lists)]

    def before_overwriting(self) -> None:
        """Nobody can ask for a whole row any more."""

        self._pass = object()


def draw_temperatures(rows: Sequence[Any]) -> bool | list[float]:
    """What a shared pass has to know to keep these requests' scores at hand. False if the best tokens are enough."""

    if not any(row.controlled for row in rows):
        return False
    return [float(row.request.temperature) or 1.0 for row in rows]


__all__ = ["DeviceScores", "RowScores", "ScreenedRows", "draw_temperatures"]
