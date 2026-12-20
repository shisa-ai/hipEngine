"""Absolute draft positions with bounded physical KV storage."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter


def _draft():
    import ctypes
    d = object.__new__(MuseGlimmerDFlashDrafter)
    d.config = SimpleNamespace(sliding_window=4, n_kv_heads=1, head_dim=1, block_size=3)
    d.max_context = 200
    d._INJECT_CHUNK = 3
    d._ctx_len = d._kv_start = 0
    d._kv_capacity = d.kv_capacity(200, 4, 3, 3)
    arrays = [np.full(d._kv_capacity, 65535, dtype=np.uint16) for _ in range(2)]
    d._kv = [tuple(DeviceBuffer(a.ctypes.data, a.nbytes) for a in arrays)]
    def copy(dst, src, count, kind):
        assert dst + count <= src or src + count <= dst
        ctypes.memmove(dst, src, count)
    d.runtime = SimpleNamespace(memcpy=copy)
    return d, arrays


def test_compact_on_append_and_reject_tail():
    d, arrays = _draft()
    assert d._kv_capacity < d.max_context
    for pos in range(0, 150, 3):
        base = d._reserve(3)
        for a in arrays:
            a[base:base + 3] = [400, 401, 402]  # rejected proposals
        for i, a in enumerate(arrays):
            np.testing.assert_array_equal(a[max(0, base - 4):base], np.arange(max(0, pos - 4), pos) + i)
            a[base:base + 3] = np.arange(pos, pos + 3) + i
        d._ctx_len += 3
    assert d._kv_start > 0
    assert d.can_resume(d.context_length - 3)
    assert not d.can_resume(d._kv_start + 1)
    with pytest.raises(ValueError, match='evicted'):
        d.truncate(d._kv_start + 1)
    d.truncate(0)
    assert d._reserve(1) == 0


def test_dense_and_small_context_do_not_compact():
    assert MuseGlimmerDFlashDrafter.kv_capacity(12345, 0, 1024, 16) == 12345
    assert MuseGlimmerDFlashDrafter.kv_capacity(512, 2048, 1024, 16) == 512


def test_load_dense_and_compact_snapshot(tmp_path):
    d, arrays = _draft()
    path = tmp_path / 'draft.kv'
    original = np.arange(200, dtype=np.uint16).reshape(2, 100)
    path.write_bytes(original.tobytes())
    d.load_kv(path, 100)
    assert d.context_length == 100 and d._kv_start > 0
    for a, source in zip(arrays, original, strict=True):
        np.testing.assert_array_equal(a, source[d._kv_start:])
    d.save_kv(path, 100)
    restore, other = _draft()
    restore.load_kv(path, 100, start=d._kv_start)
    for a, b in zip(arrays, other, strict=True):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        restore.load_kv(path, 100, start=99)
