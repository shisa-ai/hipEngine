"""What a failure says about the device.

A failure often arrives inside another one: raised ``from`` it, raised while it was
being handled, or as a member of an exception group. ``error_chain`` finds all of
them. The rules here are the only ones that decide whether optional work, such as
storing a prompt, may be skipped after a failure:

* A device fault anywhere in the chain is raised. What the device holds is uncertain
  then, so no work may go on as if only the optional step were missing.
* A lack of memory is recoverable, but only if the error itself says so and nothing
  else in the chain is a fault.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence

from hipengine.core.hip import HIP_ERROR_OUT_OF_MEMORY, HipError
from hipengine.core.hipblaslt import HipblasLtError
from hipengine.core.virtual_memory import HIP_ERROR_NOT_SUPPORTED



class DeviceWorkFailed(RuntimeError):
    """Work on the device went on without something it needed. What it has written since then is wrong."""


def error_chain(error: BaseException | None) -> Iterator[BaseException]:
    """Walk every cause, context and group member of a failure once."""

    pending, seen = [error], set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend((current.__cause__, current.__context__))
        if isinstance(current, BaseExceptionGroup):
            pending.extend(current.exceptions)


def raise_all(failures: Sequence[BaseException]) -> None:
    """Raise what independent steps have reported, if anything. Several become a group, so that none hides another."""

    if len(failures) == 1:
        raise failures[0]
    if failures:
        raise BaseExceptionGroup("; ".join(map(str, failures)), failures)


def is_device_fault(error: BaseException | None) -> bool:
    """Whether the device reported anything but a lack of memory.

    A call that HIP does not support is refused before anything runs, so it is no fault either.
    """

    return any(
        isinstance(item, HipblasLtError | DeviceWorkFailed)
        or isinstance(item, HipError) and item.code not in (HIP_ERROR_OUT_OF_MEMORY, HIP_ERROR_NOT_SUPPORTED)
        for item in error_chain(error)
    )


def is_out_of_memory(error: BaseException | None) -> bool:
    """Whether an allocation failed only because there is not enough memory.

    The error has to be one, or be raised ``from`` one. An error that merely occurred
    while a shortage was being handled is a different problem.
    """

    if is_device_fault(error):
        return False
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, MemoryError) or isinstance(error, HipError) and error.code == HIP_ERROR_OUT_OF_MEMORY:
            return True
        seen.add(id(error))
        error = error.__cause__
    return False
