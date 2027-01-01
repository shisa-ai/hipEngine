"""Random reads from a mapped file, all at once.

A page that is not in memory costs a read of 0.06 ms or more, and a loop over mapped rows waits for one after the
other. An SSD serves many such reads together, so the kernel gets to know all the pages before the first one is used:
5,600 rows in 20 ms instead of 340 on a Radeon 8060S machine.
"""
from __future__ import annotations

import ctypes
import mmap
import os
from functools import lru_cache

import numpy as np

_PIDFD_OPEN, _PROCESS_MADVISE, _IOV_MAX = 434, 440, 1024  # The same numbers on every architecture; spans in one call.


@lru_cache(maxsize=1)
def _libc() -> ctypes.CDLL:
    library = ctypes.CDLL(None, use_errno=True)
    library.syscall.restype = ctypes.c_long
    return library


def _system_call(number: int, *arguments: int) -> int:
    """Not every Python and C library here wraps these two."""
    return _libc().syscall(*map(ctypes.c_long, (number, *arguments)))


def read_ahead(addresses: np.ndarray, size: int) -> None:
    """Start reading the pages of ``size`` mapped bytes at each address. A hint: failure changes nothing."""

    page = mmap.PAGESIZE
    first, last = addresses // page, (addresses + size - 1) // page
    pages = np.unique(np.concatenate((first, last)))
    spans = np.empty((len(pages), 2), dtype=np.int64)  # struct iovec
    spans[:, 0], spans[:, 1] = pages * page, page
    process = _system_call(_PIDFD_OPEN, os.getpid(), 0)
    if process < 0:
        return
    try:
        for at in range(0, len(spans), _IOV_MAX):
            part = spans[at:at + _IOV_MAX]
            if _system_call(_PROCESS_MADVISE, process, part.ctypes.data, len(part), mmap.MADV_WILLNEED, 0) < 0:
                return
    finally:
        os.close(process)


__all__ = ["read_ahead"]
