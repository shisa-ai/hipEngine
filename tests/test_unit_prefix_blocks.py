"""Stored prompt prefixes: the block tree, and which bytes of a Hy4 session a block holds."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.kvcache.prefix_blocks import PrefixBlockCache
from hipengine.runtime.hy4_device import Hy4DeviceSession
from hipengine.runtime.hy4_multimodal import Hy4Media

ROWS, POOL, RANK, KEY = 8, 4, 3, 2


class HostMemory:
    """Device calls over host buffers. A block past ``room`` cannot be allocated."""

    def __init__(self, room=99):
        self.live, self.room = {}, room

    def malloc(self, size):
        if len(self.live) >= self.room:
            raise RuntimeError("HIP error 2: out of memory")
        owner = ctypes.create_string_buffer(size)
        self.live[ctypes.addressof(owner)] = owner
        return ctypes.addressof(owner)

    def free(self, ptr):
        del self.live[ptr]

    def memcpy_async(self, dst, src, size, kind, stream):
        ctypes.memmove(dst, src, size)

    def stream_synchronize(self, stream):
        pass


def session(runtime, capacity, ring, position=0):
    """A session whose stored rows spell their own position, as prefill would leave them."""
    s = object.__new__(Hy4DeviceSession)
    s.runtime, s.capacity, s.rows, s._rank = runtime, capacity, ROWS, RANK
    s.cfg = SimpleNamespace(pool=POOL, index_key=KEY, engram=SimpleNamespace(ngram_size=3))
    s.position, s.history, s.failed, s._closed, s._upload_used = position, (), False, False, 0
    s._key_rows, s._indexed = [capacity, ring], [0]
    s.arrays = [np.full((n, RANK), -1, np.float32) for n in s._key_rows]
    s.pools = np.full((capacity // POOL, KEY), -1, np.float32)
    s._keys, s._buf = [a.ctypes.data for a in s.arrays], {"pools": s.pools.ctypes.data}
    for layer, keys in enumerate(s.arrays):
        for row in range(position):
            keys[row % len(keys)] = 1000 * layer + row
    s.pools[:position // POOL] = np.arange(position // POOL)[:, None]
    return s


@pytest.mark.parametrize("source_ring, ring", [(13, 13), (13, 9), (9, 15), (40, 11), (8, 40)])
def test_restored_rows_equal_a_cold_prefill(source_ring, ring):
    runtime, blocks = HostMemory(), []
    for end in range(ROWS, 33, ROWS):
        s = session(runtime, 40, source_ring, end)
        blocks.append(runtime.malloc(s.prefix_block_bytes))
        s.save_prefix(blocks[-1])
    for chunks in range(1, 5):
        cold, warm = session(runtime, 47, ring, chunks * ROWS), session(runtime, 47, ring)
        warm.load_prefix(blocks[:chunks], range(chunks * ROWS))
        for a, b in zip((*cold.arrays, cold.pools), (*warm.arrays, warm.pools), strict=True):
            np.testing.assert_array_equal(a, b)
        assert warm.position == chunks * ROWS and warm.history == (chunks * ROWS - 2, chunks * ROWS - 1)


def test_partial_chunks_and_used_sessions_are_refused():
    runtime = HostMemory()
    with pytest.raises(RuntimeError, match="full prefill chunk"):
        session(runtime, 40, 13, ROWS + 1).save_prefix(0)
    for s, tokens in ((session(runtime, 40, 13, ROWS), ROWS), (session(runtime, 40, 13), ROWS - 1),
                      (session(runtime, ROWS, 8), ROWS)):
        with pytest.raises(RuntimeError, match="fresh session"):
            s.load_prefix([0], range(tokens))
    # A ring shorter than a chunk has already lost some of the chunk's rows.
    assert not session(runtime, 40, ROWS - 1).prefix_block_bytes


class Chunk:
    prefix_block_bytes = 16

    def __init__(self, error=None):
        self.error = error

    def save_prefix(self, block):
        if self.error:
            raise self.error


def fill(cache, keys, limit=9):
    tail = cache.match(keys)
    tail = tail[-1] if tail else None
    for key in keys[len(cache.match(keys)):]:
        tail = cache.store(tail, key, Chunk(), limit)
        if tail is None:
            break


def test_prompts_share_blocks_and_the_oldest_end_leaves_first():
    runtime = HostMemory()
    cache = PrefixBlockCache(runtime)
    fill(cache, "abc", 5)
    fill(cache, "abxy", 5)
    assert len(cache) == 5 and len(cache.match("abc")) == 3 and len(cache.match("bc")) == 0
    fill(cache, "q", 5)  # "y" is older than "c", which was just matched.
    assert len(cache.match("abxy")) == 3 and len(cache.match("abc")) == 3 and len(cache.match("q")) == 1
    cache.clear()
    assert not cache and not runtime.live and not cache.match("abc")


def test_a_prompt_longer_than_the_store_keeps_its_beginning():
    cache = PrefixBlockCache(HostMemory())
    fill(cache, "abcdef", 3)
    assert len(cache) == 3 and len(cache.match("abcdef")) == 3


def test_failures_store_nothing_and_leak_nothing():
    runtime = HostMemory(room=1)
    cache = PrefixBlockCache(runtime)
    fill(cache, "ab")
    assert len(cache) == 1 and len(cache.match("ab")) == 1
    runtime.room = 9
    with pytest.raises(TimeoutError):
        cache.store(cache.match("a")[0], "b", Chunk(TimeoutError()), 9)
    assert len(cache) == len(runtime.live) == 1


def test_image_chunks_differ_by_pixels_and_place():
    def media(seed, start=3, shift=0):
        rows = np.random.default_rng(seed).random((4, 6), np.float32)
        return Hy4Media(((start, rows),), np.arange(48).reshape(3, 16) + shift, (1, 1, 1))

    keys = [m.chunk_key(0, 8) for m in (media(0), media(1), media(0, start=2), media(0, shift=1))]
    assert len(set(keys)) == 4 and media(0).chunk_key(0, 8) == keys[0]
    # Text after the image differs through its parent block only.
    assert media(0).chunk_key(8, 8) == media(1).chunk_key(8, 8)
