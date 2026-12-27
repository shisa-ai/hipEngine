"""An allocation that fails asks for memory that somebody can do without."""

import ctypes
from types import SimpleNamespace

import pytest

from hipengine.core.hip import HipError, HipRuntime


def runtime(failures: int, code: int = 2) -> HipRuntime:
    left = [failures]

    def malloc(pointer, _nbytes):
        if left[0]:
            left[0] -= 1
            return code
        ctypes.cast(pointer, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1000
        return 0

    return HipRuntime(SimpleNamespace(hipMalloc=malloc, hipGetErrorString=lambda _code: b"failed"))


def test_owners_are_asked_in_turn_until_the_allocation_fits() -> None:
    hip, asked = runtime(3), []
    hip.reclaimers += [lambda: asked.append("a") or len(asked) == 1, lambda: asked.append("b") or True]
    assert hip.malloc(64) == 0x1000
    assert asked == ["a", "a", "b", "a", "b"]


def test_it_fails_when_nobody_gives_anything_back() -> None:
    hip = runtime(5)
    hip.reclaimers.append(lambda: False)
    with pytest.raises(HipError, match="failed"):
        hip.malloc(64)


def test_another_error_asks_nobody() -> None:
    hip = runtime(1, code=1)
    hip.reclaimers.append(lambda: pytest.fail("asked"))
    with pytest.raises(HipError):
        hip.malloc(64)
