"""Stored prompt prefixes: the block tree, and which bytes of a Hy4 session a block holds."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.hip import HipError
from hipengine.generation.hy4_gguf import Hy4GGUFGenerator
from hipengine.generation.prompt_images import PromptImage, place_images
from hipengine.kvcache.prefix_store import (
    PrefixStore, eviction_order, prefix_keys, save_copy, stored_prefix_budget,
)
from hipengine.runtime.hy4_device import Hy4DeviceSession

ROWS, POOL, RANK, KEY = 8, 4, 3, 2


class HostMemory:
    """Device calls over host buffers. A block past ``room`` cannot be allocated."""

    def __init__(self, room=99):
        self.live, self.room = {}, room

    def malloc(self, size):
        if len(self.live) >= self.room:
            raise HipError(2, "out of memory")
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


def store_chunks(store, runtime, prompt, size=16, keep=None):
    """Store ``prompt`` one token at a time, each continuing the one before."""
    parent = None
    for end, key in prefix_keys(prompt, range(1, len(prompt) + 1)).items():
        parent = store.add(key, end, size, lambda: save_copy(runtime, size, lambda block: None), parent=parent, keep=keep)
        if parent is None:
            break


def matched(store, prompt):
    entry = store.find(tuple(prompt) + (99,))
    return 0 if entry is None else entry.tokens


def make(blocks, room=99):
    runtime = HostMemory(room)
    return runtime, PrefixStore(runtime.free, 16 * blocks)


def test_prompts_share_chunks_and_the_oldest_end_leaves_first():
    runtime, store = make(5)
    store_chunks(store, runtime, (1, 2, 3))
    store_chunks(store, runtime, (1, 2, 8, 9))
    assert len(store) == 5 and matched(store, (1, 2, 3)) == 3 and matched(store, (2, 3)) == 0
    store_chunks(store, runtime, (7,))  # The 9 is older than the 3, which was just matched.
    assert [matched(store, p) for p in ((1, 2, 8, 9), (1, 2, 3), (7,))] == [3, 3, 1]
    assert [link.tokens for link in store.find((1, 2, 3, 4)).chain()] == [1, 2, 3]
    with pytest.raises(ValueError, match="continues"):
        store.remove(store.find((1, 0)))
    store.clear()
    assert not len(store) and not store.nbytes and not runtime.live


def test_a_match_leaves_a_token_to_evaluate_and_obeys_its_limits():
    runtime, store = make(9)
    store_chunks(store, runtime, (1, 2, 3))
    assert store.find((1, 2, 3)).tokens == 2 and store.find((1, 2, 3, 4), limit=1).tokens == 1
    states = [link.state for link in store.find((1, 2, 3, 4)).chain()]
    assert store.find((1, 2, 3, 4), usable=lambda state: state == states[0]).tokens == 1
    assert store.find((1, 2, 3, 4), tags=(0, 5, 0, 0)).tokens == 1
    assert store.find((1,)) is None


def test_a_prompt_longer_than_the_store_keeps_its_beginning():
    runtime, store = make(3)
    store_chunks(store, runtime, range(6))
    assert len(store) == 3 and matched(store, range(6)) == 3


def test_a_prefix_in_use_is_not_evicted():
    runtime, store = make(3)
    store_chunks(store, runtime, (1, 2))
    needed = store.find((1, 2, 3))
    store_chunks(store, runtime, (5, 6, 7), keep=needed)
    assert matched(store, (1, 2)) == 2 and matched(store, (5, 6, 7)) == 1


def test_an_entry_larger_than_the_store_evicts_nothing():
    runtime, store = make(3)
    store_chunks(store, runtime, (1, 2))
    assert store.add(b"x", 9, 49, lambda: pytest.fail("there is no room for it")) is None
    assert matched(store, (1, 2)) == 2


def test_complete_entries_leave_in_any_order():
    runtime, store = make(2)
    for end, key in prefix_keys(range(3), (1, 2, 3)).items():
        store.add(key, end, 16, lambda: save_copy(runtime, 16, lambda block: None))
    assert sorted(entry.tokens for entry in store) == [2, 3]


def test_failures_store_nothing_and_leak_nothing():
    runtime, store = make(9, room=1)
    store_chunks(store, runtime, (1, 2))
    assert len(store) == 1 and matched(store, (1, 2)) == 1
    runtime.room = 9
    with pytest.raises(TimeoutError):
        store.add(b"x", 2, 16, lambda: save_copy(runtime, 16, lambda block: (_ for _ in ()).throw(TimeoutError())))
    assert len(store) == len(runtime.live) == 1 and store.nbytes == 16


def test_a_device_fault_is_not_a_shortage_of_memory():
    runtime, store = make(9)

    def fault(size):
        raise HipError(719, "launch failure")

    runtime.malloc = fault
    with pytest.raises(HipError, match="719"):
        store_chunks(store, runtime, (1, 2))
    assert not len(store) and not store.nbytes


def failing_release(blocks=9):
    """A store of three one-token prompts whose first block cannot be released until ``broken`` is empty."""
    runtime, store = make(blocks)
    for token in (1, 2, 3):
        store_chunks(store, runtime, (token,))
    tried, broken, free = [], {store.find((1, 0)).state}, store._release

    def release(block):
        tried.append(block)
        if block in broken:
            raise HipError(719, "launch failure")
        free(block)

    store._release = release
    return runtime, store, tried, broken


def test_a_failed_release_keeps_neither_the_others_nor_the_record_of_it():
    runtime, store, tried, broken = failing_release()
    with pytest.raises(HipError):
        store.clear()
    assert len(tried) == 3 and not len(store) and matched(store, (1,)) == 0
    assert set(runtime.live) == broken and store.nbytes == 16  # Still held, and still counted.
    with pytest.raises(HipError):
        store.clear()
    broken.clear()
    store.clear()
    assert not runtime.live and not store.nbytes and len(tried) == 5
    store.clear()
    assert len(tried) == 5


def test_an_evicted_prefix_that_is_not_released_uses_the_budget():
    runtime, store, tried, broken = failing_release(3)
    for token in (2, 3):  # The first is the oldest.
        store.find((token, 0))
    with pytest.raises(HipError):
        store_chunks(store, runtime, (4,))
    assert len(store) == 2 and store.nbytes == 48 and matched(store, (1,)) == 0
    store_chunks(store, runtime, (4,))
    assert len(store) == 2 and store.nbytes == 48 and matched(store, (4,)) == 1
    broken.clear()
    store.clear()
    assert not runtime.live and not store.nbytes


@pytest.mark.parametrize("code, dropped", [(2, True), (719, False)])
def test_only_a_shortage_of_memory_drops_the_prompts_for_a_new_request(code, dropped):
    runtime, store = make(9)
    store_chunks(store, runtime, (1, 2))
    generator, tries = object.__new__(Hy4GGUFGenerator), []
    generator._prefixes = store

    def make_session(needed, prompt_length):
        tries.append(len(store))
        if len(tries) == 1:
            raise HipError(code, "no session")
        return "session"

    generator._make_session = make_session
    if dropped:
        assert generator._open_session(4, 3) == "session" and tries == [2, 0]
    else:
        with pytest.raises(HipError, match="719"):
            generator._open_session(4, 3)
        assert tries == [2] and len(store) == 2


def test_an_earlier_turn_goes_before_any_latest_one():
    system = (1, 2)
    a, b = system + (10,), system + (20,)
    a2, a3 = a + (11,), a + (11, 12)
    turns = [system, a, b, a2, a3]
    # Only one conversation continues ``a`` and ``a2``. Two share ``system``.
    assert [turns[i] for i in eviction_order(turns, turns)] == [a, a2, system, b, a3]
    # A state inside a reply does not make the end of its prompt an earlier turn.
    assert [turns[i] for i in eviction_order(turns, turns[:4])] == [a, system, b, a2, a3]
    assert eviction_order([], []) == []


def test_the_budget_is_a_quarter_of_the_free_memory():
    runtime = SimpleNamespace(mem_get_info=lambda: (400, 1000))
    assert stored_prefix_budget(runtime, 1000) == 100
    assert stored_prefix_budget(runtime, 60) == 60


def test_image_prompts_differ_by_pixels_and_place():
    def key(seed, before=3, end=8):
        image = PromptImage(np.random.default_rng(seed).integers(0, 256, (4, 6, 3), np.uint8))
        ids = [1] * before + [9] + [1] * (12 - before)
        ids, placed = place_images(ids, (image,), placeholder=9, row_token=9, tokens=lambda image: [9] * 4)
        return prefix_keys(ids, (end,), placed.tags)[end]

    text = [1] * 3 + [9] * 4 + [1] * 9
    assert len({key(0), key(1), key(0, before=2), prefix_keys(text, (8,))[8]}) == 4
    assert key(0) == key(0)
    # Text after an image still belongs to that image. Text before it matches a prompt without images.
    assert key(0, end=12) != key(1, end=12) and key(0, end=3) == key(1, end=3) == prefix_keys(text, (3,))[3]


@pytest.mark.parametrize("free, session_size, kept", [
    (30, 10, 4),  # 20 stay free: nothing goes
    (17, 10, 3),  # one short of the 8 that stay free
    (12, 10, 0),  # all of them give 16, less the session's 10
])
def test_hy4_gives_up_stored_prefixes_before_a_session_takes_the_last_memory(monkeypatch, free, session_size, kept):
    from hipengine.generation import hy4_gguf

    gib, memory = 1 << 30, {"free": free << 30}
    store = PrefixStore(lambda state: memory.update(free=memory["free"] + gib), 100 * gib)
    parent = None
    for n in range(4):
        parent = store.add(bytes([n]), n + 1, gib, lambda: "state", parent=parent)
    generator = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    generator._prefixes = store
    # System memory is what runs out here: the GPU's own limit still looks fine.
    generator.weights = SimpleNamespace(runtime=SimpleNamespace(mem_get_info=lambda: (90 * gib, 120 * gib)))
    monkeypatch.setattr(hy4_gguf, "host_available_bytes", lambda: memory["free"])
    generator._make_room(session_size * gib)
    assert len(store) == kept and store.nbytes == kept * gib
    assert [e.tokens for e in store] == list(range(1, kept + 1))  # the end of a chain goes first


def test_hy4_refuses_a_session_that_does_not_fit(monkeypatch):
    from hipengine.generation import hy4_gguf

    gib = 1 << 30
    generator = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    generator.weights = SimpleNamespace(runtime=SimpleNamespace(mem_get_info=lambda: (11 * gib, 120 * gib)))
    monkeypatch.setattr(hy4_gguf, "host_available_bytes", lambda: None)
    generator._make_room(9 * gib)
    with pytest.raises(MemoryError, match="needs 10.0 GiB and 11.0 GiB is free"):
        generator._make_room(10 * gib)
