"""The shapes in which a device failure reaches the code that handles it."""
from __future__ import annotations

from collections.abc import Callable

from hipengine.core.hip import HipError


def fault() -> HipError:
    return HipError(719, "unspecified launch failure")


def shortage() -> HipError:
    return HipError(2, "out of memory")


def _caught(raise_it: Callable[[], None]) -> BaseException:
    try:
        raise_it()
    except BaseException as error:
        return error
    raise AssertionError("nothing was raised")


def _wrap(inner: Callable[[], BaseException], outer: Callable[[], BaseException], *, explicit: bool) -> BaseException:
    def raise_it():
        try:
            raise inner()
        except BaseException as error:
            if explicit:
                raise outer() from error
            raise outer()

    return _caught(raise_it)


# Each makes a new error, because raising one changes its context.
FAULTS: dict[str, Callable[[], BaseException]] = {
    "direct": fault,
    "cause": lambda: _wrap(fault, lambda: RuntimeError("copy failed"), explicit=True),
    "context": lambda: _wrap(fault, lambda: RuntimeError("copy failed"), explicit=False),
    "group": lambda: ExceptionGroup("copies failed", [ValueError("layout"), fault()]),
    "behind-shortage": lambda: _wrap(fault, shortage, explicit=False),
}
