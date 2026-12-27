"""Large copies never hand ordinary host memory to ``hipMemcpy``."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core import hip
from hipengine.core.hip import HipMemcpyKind, HipRuntime


class _Library:
    """HIP stand-in whose device memory is host memory; records every copy."""

    def __init__(self) -> None:
        self.copies: list[tuple[int, int, int]] = []
        self.blocks: list[ctypes.Array] = []

    def hipHostMalloc(self, out, nbytes, _flags):
        block = (ctypes.c_uint8 * nbytes.value)()
        self.blocks.append(block)
        out._obj.value = ctypes.addressof(block)
        return 0

    def hipHostFree(self, _ptr):
        return 0

    hipHostUnregister = hipHostFree

    def hipHostRegister(self, _ptr, _nbytes, _flags):
        return 0

    def hipMemcpy(self, dst, src, nbytes, _kind):
        self.copies.append((dst.value, src.value, nbytes.value))
        ctypes.memmove(dst, src, nbytes.value)
        return 0


@pytest.fixture
def small_staging(monkeypatch) -> int:
    monkeypatch.setattr(hip, "_COPY_STAGING_BYTES", 100_000)
    return 100_000


@pytest.mark.parametrize("kind", (HipMemcpyKind.HOST_TO_DEVICE, HipMemcpyKind.DEVICE_TO_HOST))
@pytest.mark.parametrize("nbytes", (65_536, 100_000, 100_001, 350_123))
def test_large_pageable_copy_is_staged_and_complete(kind, nbytes, small_staging) -> None:
    library = _Library()
    runtime = HipRuntime(library)  # type: ignore[arg-type]
    source = np.random.default_rng(7).integers(0, 256, nbytes, dtype=np.uint8)
    target = np.zeros(nbytes + 1, dtype=np.uint8)
    runtime.memcpy(target.ctypes.data, source.ctypes.data, nbytes, kind)

    np.testing.assert_array_equal(target[:nbytes], source)
    assert target[nbytes] == 0
    host = source if kind == HipMemcpyKind.HOST_TO_DEVICE else target
    side = 1 if kind == HipMemcpyKind.HOST_TO_DEVICE else 0
    first = host.ctypes.data
    assert all(not first <= copy[side] < first + nbytes for copy in library.copies)
    assert len(library.blocks) == 1


def test_small_pinned_and_device_copies_go_straight_through() -> None:
    library = _Library()
    runtime = HipRuntime(library)  # type: ignore[arg-type]
    source = np.ones(200_000, dtype=np.uint8)
    target = np.zeros(200_000, dtype=np.uint8)
    src, dst = source.ctypes.data, target.ctypes.data
    up = HipMemcpyKind.HOST_TO_DEVICE

    runtime.memcpy(dst, src, 65_535, up)
    runtime.memcpy(dst, src, 200_000, HipMemcpyKind.DEVICE_TO_DEVICE)
    runtime.host_register(src, 200_000)
    runtime.memcpy(dst, src + 100, 100_000, up)
    assert [copy[1] for copy in library.copies] == [src, src, src + 100]
    assert not library.blocks

    runtime.host_unregister(src)
    runtime.memcpy(dst, src, 100_000, up)
    assert library.copies[-1][1] != src
