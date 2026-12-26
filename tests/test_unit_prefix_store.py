"""Stored prompt prefixes: the block tree, and which bytes of a Hy4 session a block holds."""
from __future__ import annotations

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.failure import is_device_fault
from hipengine.core.hip import HipError
from hipengine.generation.hy4_gguf import Hy4GGUFGenerator
from hipengine.generation.prompt_images import PromptImage, place_images
from hipengine.kvcache.prefix_store import (
    PrefixStore, eviction_order, prefix_keys, stored_prefix_budget,
)
from hipengine.kvcache.prompt_parts import SessionState, StatePart, block_bytes
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.runtime.hy4_device import Hy4DeviceSession
from tests.support.failures import FAULTS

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

    def memcpy(self, dst, src, size, kind):
        ctypes.memmove(dst, src, size)

    def memset(self, ptr, value, size):
        ctypes.memset(ptr, value, size)

    def mem_get_info(self):
        return 1 << 20, 1 << 20


def session(runtime, capacity, ring, position=0):
    """A session whose stored rows spell their own position, as prefill would leave them."""
    s = object.__new__(Hy4DeviceSession)
    s.runtime, s.capacity, s._piece, s._rank = runtime, capacity, ROWS, RANK
    s.cfg = SimpleNamespace(pool=POOL, index_key=KEY, sliding=(False, True), window=ROWS + 1,
                            engram=SimpleNamespace(ngram_size=3))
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
    runtime, reuse = HostMemory(), PromptReuse(47)
    with reuse.prompt(session(runtime, 40, source_ring), range(33)) as run:
        for end in range(ROWS, 33, ROWS):
            run._state = SessionState(session(runtime, 40, source_ring, end))
            run.done(end)
    assert len(reuse) == 4
    for chunks in range(1, 5):
        cold, warm = session(runtime, 47, ring, chunks * ROWS), session(runtime, 47, ring)
        with reuse.prompt(warm, range(chunks * ROWS + 1)) as run:
            assert run.start == chunks * ROWS
        for a, b in zip((*cold.arrays, cold.pools), (*warm.arrays, warm.pools), strict=True):
            np.testing.assert_array_equal(a, b)
        assert warm.position == chunks * ROWS and warm.history == (chunks * ROWS - 2, chunks * ROWS - 1)
    # A ring shorter than a chunk has already lost some of the chunk's rows.
    assert not block_bytes(session(runtime, 40, ROWS - 1).kv_rows(), ROWS)
    with pytest.raises(RuntimeError, match="cannot continue"):
        session(runtime, ROWS, 8).resume(range(ROWS))


class Trouble(HostMemory):
    """Device calls that fail from the ``at``-th call of ``name`` on, ``times`` times. A fault frees the memory first."""

    def __init__(self, name=None, at=0, times=1, error=OSError("busy")):
        super().__init__()
        self.name, self.at, self.times, self.error, self.freed = name, at, times, error, []

    def _due(self, name):
        if name != self.name:
            return False
        self.at -= 1
        if self.at >= 0 or not self.times:
            return False
        self.times -= 1
        return True

    def malloc(self, size):
        if self._due("malloc"):
            raise self.error
        return super().malloc(size)

    def memcpy(self, dst, src, size, kind):
        if self._due("memcpy"):
            raise self.error
        super().memcpy(dst, src, size, kind)

    def free(self, ptr):
        due = self._due("free")
        self.freed.append(ptr)
        if not due or isinstance(self.error, HipError):
            super().free(ptr)
        if due:
            raise self.error


@pytest.mark.parametrize("trouble, raises, counted, stored", [
    ({}, None, 0, 6),
    ({"name": "cancel", "error": KeyboardInterrupt()}, KeyboardInterrupt, 0, 0),
    ({"name": "malloc", "at": 2, "error": HipError(2, "out of memory")}, None, 0, 6),
    ({"name": "malloc", "at": 2}, OSError, 0, 0),
    ({"name": "memcpy", "at": 1}, OSError, 0, 0),
    ({"name": "cancel", "then": "free", "error": OSError("busy")}, OSError, 1, 0),
    ({"name": "cancel", "then": "free", "error": HipError(719, "free")}, HipError, 1, 0),
])
def test_windows_inside_a_chunk_always_have_an_owner(trouble, raises, counted, stored):
    """One call reads six steps. The windows at the first four and at the last two ends are wanted."""
    then = trouble.pop("then", None)
    runtime, reuse, ids = Trouble(**trouble), PromptReuse(64), range(6 * ROWS + 1)
    window = ROWS * RANK * 4
    model = session(runtime, 64, 2 * ROWS - 1)
    model.cfg.window = ROWS
    caught = None
    try:
        with reuse.prompt(model, ids) as run, run.reading(0, len(ids)):
            for row in range(len(ids)):
                for layer, keys in enumerate(model.arrays):
                    keys[row % len(keys)] = 1000 * layer + row
                if row % ROWS == ROWS - 1:
                    model.captures(model._keys[1], row + 1)
                    if trouble.get("name") == "cancel" and row > 3 * ROWS:
                        runtime.name, runtime.at = then, 1
                        raise KeyboardInterrupt
            model.pools[:len(ids) // POOL] = np.arange(len(ids) // POOL)[:, None]
    except BaseException as error:
        caught = error
    assert caught is None if raises is None else isinstance(caught, raises)
    assert model.captures is None and len(reuse) == stored
    faulted = isinstance(caught, HipError)
    held = sum(map(len, runtime.live.values()))
    assert reuse.nbytes == held + (window if faulted else 0)
    if not stored:
        assert reuse.nbytes == counted * window
    for steps in range(1, stored + 1):
        warm = session(runtime, 64, 2 * ROWS - 1)
        warm.cfg.window = ROWS
        with reuse.prompt(warm, range(steps * ROWS + 1)) as run:
            if run.start:
                at = np.arange(run.start - ROWS, run.start)
                np.testing.assert_array_equal(warm.arrays[1][at % (2 * ROWS - 1)], (1000 + at)[:, None].repeat(RANK, 1))
    reuse.clear()  # Tries again what failed, but never what may be free already.
    assert not runtime.live and reuse.nbytes == (window if faulted else 0)
    if faulted:
        assert len(runtime.freed) == len(set(runtime.freed))


def test_window_snapshots_fit_and_restore_only_at_saved_points():
    runtime = HostMemory()
    history = (ROWS * RANK + ROWS // POOL * KEY) * 4
    window = ROWS * RANK * 4
    blocks = 24
    size = blocks * history + 6 * window
    reuse = PromptReuse(256, limit=size, available=lambda: size)

    def fresh(end=0):
        model = session(runtime, 256, 15, end)
        model.cfg.window = ROWS
        return model

    ids = list(range(blocks * ROWS + 1))
    with reuse.prompt(fresh(), ids) as run:
        for end in range(ROWS, len(ids), ROWS):
            run._state = SessionState(fresh(end))
            run.done(end)
    assert len(reuse) == blocks
    assert reuse.nbytes == sum(map(len, runtime.live.values())) == size
    for length, expected in [(blocks, blocks), (blocks - 1, blocks - 1), (blocks - 2, 4)]:
        warm = fresh()
        with reuse.prompt(warm, ids[:length * ROWS + 1]) as run:
            assert run.start == expected * ROWS
            cold = fresh(run.start)
            np.testing.assert_array_equal(warm.arrays[0], cold.arrays[0])
            np.testing.assert_array_equal(warm.pools, cold.pools)
            at = np.arange(run.start - ROWS, run.start) % 15
            np.testing.assert_array_equal(warm.arrays[1][at], cold.arrays[1][at])
    reuse.trim(size - 1)
    assert reuse.nbytes == sum(map(len, runtime.live.values())) == size - window  # An older window goes first.
    reuse.trim(size - 5 * window)
    assert len(reuse) == blocks and reuse.nbytes == sum(map(len, runtime.live.values())) == size - 5 * window
    with reuse.prompt(fresh(), ids) as run:
        assert run.start == blocks * ROWS
    short = ids[:4 * ROWS + 1]
    with reuse.prompt(fresh(), short) as run:  # Its rows are there, but no session can go on from them.
        assert run.start == 0
        for end in range(ROWS, len(short), ROWS):
            run._state = SessionState(fresh(end))
            run.done(end)
    assert len(reuse) == blocks and reuse.nbytes == size - window  # Reading it again put the four windows back.
    for prompt, expected in ((short, 4), (ids, blocks)):
        warm = fresh()
        with reuse.prompt(warm, prompt) as run:
            assert run.start == expected * ROWS
        at = np.arange(run.start - ROWS, run.start) % 15
        np.testing.assert_array_equal(warm.arrays[1][at], fresh(run.start).arrays[1][at])
    reuse.close()
    assert not runtime.live and not reuse.nbytes


def test_hy41_long_turn_under_the_previous_cache_budget():
    """Count device allocations without holding gigabytes or launching HIP."""
    class AccountingMemory:
        def __init__(self):
            self.live = {}

        def malloc(self, size):
            ptr = len(self.live) + 1
            self.live[ptr] = size
            return ptr

        def free(self, ptr):
            del self.live[ptr]

        def memcpy(self, dst, src, size, kind):
            pass

        def memset(self, ptr, value, size):
            pass

    runtime = AccountingMemory()
    budget = 329 * (48 << 20)
    reuse = PromptReuse(262144, limit=budget, available=lambda: budget)

    def fresh():
        s = object.__new__(Hy4DeviceSession)
        s.runtime, s.capacity, s._piece, s._rank = runtime, 262144, 512, 576
        s.cfg = SimpleNamespace(pool=4, index_key=128, window=512, engram=SimpleNamespace(ngram_size=3),
                                sliding=[False] * 12 + [True] * 30)
        s._closed = s.failed = False
        s._key_rows, s._indexed = [s.capacity] * 12 + [1023] * 30, list(range(12))
        s._keys, s._buf = list(range(42)), {'pools': 42}
        return s

    with reuse.prompt(fresh(), range(193297)) as run:
        for end in range(512, 193298, 512):
            run.done(end)
    assert reuse.nbytes == sum(runtime.live.values()) == (377 * 57 + 6 * 135) * (1 << 18)
    with reuse.prompt(fresh(), range(193333)) as run:
        assert run.start == 193024 and run.diagnostics()['reused_tokens'] == run.start
    reuse.close()
    assert not runtime.live


class Chunk(StatePart):
    """One block for each token, which needs those before it."""

    kind, follows = "chunk", True

    def __init__(self, runtime, size, copy):
        self.runtime, self.nbytes, self.copy = runtime, size, copy

    def save(self, state, start, end, cursor):
        block = state.block(self.runtime, self.nbytes)
        if block is not None:
            self.copy(block.ptr)
        return block


def add(store, runtime, key, end, *, parent=None, size=16, copy=lambda ptr: None):
    session = SessionState(SimpleNamespace(stays=False, kv_state=lambda: Chunk(runtime, size, copy)))
    return store.add(key, end, size, lambda: session.save(end - 1, end, end, store.discard), parent=parent)


def store_chunks(store, runtime, prompt):
    """Store ``prompt`` one token at a time, each continuing the one before."""
    parent = None
    for end, key in prefix_keys(prompt, range(1, len(prompt) + 1)).items():
        parent = add(store, runtime, key, end, parent=parent)
        if parent is None:
            break


def block(entry):
    """The address of its only block."""
    return entry.state.kept["chunk"].ptr


def matched(store, prompt):
    entry = store.find(tuple(prompt) + (99,))
    return 0 if entry is None else entry.tokens


def make(blocks, room=99):
    runtime = HostMemory(room)
    return runtime, PrefixStore(16 * blocks)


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
    assert store.find((1, 2, 3, 4), usable=lambda entry: entry.state == states[0]).tokens == 1
    assert store.find((1, 2, 3, 4), tags=(0, 5, 0, 0)).tokens == 1
    assert store.find((1,)) is None


def test_a_prompt_longer_than_the_store_keeps_its_beginning():
    runtime, store = make(3)
    store_chunks(store, runtime, range(6))
    assert len(store) == 3 and matched(store, range(6)) == 3


def test_a_borrowed_prefix_is_not_evicted():
    runtime, store = make(3)
    store_chunks(store, runtime, (1, 2))
    with store.borrow(store.find((1, 2, 3))):
        store_chunks(store, runtime, (5, 6, 7))
        assert matched(store, (1, 2)) == 2 and matched(store, (5, 6, 7)) == 1
    store_chunks(store, runtime, (5, 6, 7))
    assert matched(store, (5, 6, 7)) == 3 and not matched(store, (1, 2))
    with store.borrow(None):
        pass


def test_a_borrowed_prefix_outlives_a_clear():
    runtime, store = make(9)
    store_chunks(store, runtime, (1, 2, 3))
    store_chunks(store, runtime, (7,))
    entry = store.find((1, 2, 0))
    states = {block(link) for link in entry.chain()}
    with store.borrow(entry), store.borrow(entry.parent):
        store.clear()
        assert set(runtime.live) == states and store.nbytes == 32 and not len(store)
        assert not matched(store, (1, 2))
        # Nothing may continue it: a later prompt could not be restored without it.
        assert store.add(b"x", 3, 16, lambda: pytest.fail("its beginning is gone"), parent=entry) is None
        store_chunks(store, runtime, (1, 2))  # The same tokens again are new entries.
        assert len(runtime.live) == 4
        store.clear()
        assert set(runtime.live) == states
    assert not runtime.live and not store.nbytes


def test_a_borrowed_prefix_that_cannot_be_released_stays_counted():
    runtime, store, tried, broken = failing_release()
    with pytest.raises(OSError, match="busy"):
        with store.borrow(store.find((1, 0))):
            store.clear()
            assert len(tried) == 2  # Not the borrowed one.
    assert store.nbytes == 16 and set(runtime.live) == broken
    broken.clear()
    store.clear()
    assert not runtime.live and not store.nbytes


def test_an_entry_larger_than_the_store_evicts_nothing():
    runtime, store = make(3)
    store_chunks(store, runtime, (1, 2))
    assert store.add(b"x", 9, 49, lambda: pytest.fail("there is no room for it")) is None
    assert matched(store, (1, 2)) == 2


def test_complete_entries_leave_in_any_order():
    runtime, store = make(2)
    for end, key in prefix_keys(range(3), (1, 2, 3)).items():
        add(store, runtime, key, end)
    assert sorted(entry.tokens for entry in store) == [2, 3]


def test_failures_store_nothing_and_leak_nothing():
    runtime, store = make(9, room=1)
    store_chunks(store, runtime, (1, 2))
    assert len(store) == 1 and matched(store, (1, 2)) == 1
    runtime.room = 9
    with pytest.raises(TimeoutError):
        add(store, runtime, b"x", 2, copy=lambda ptr: (_ for _ in ()).throw(TimeoutError()))
    assert len(store) == len(runtime.live) == 1 and store.nbytes == 16


def test_a_device_fault_is_not_a_shortage_of_memory():
    runtime, store = make(9)

    def fault(size):
        raise HipError(719, "launch failure")

    runtime.malloc = fault
    with pytest.raises(HipError, match="719"):
        store_chunks(store, runtime, (1, 2))
    assert not len(store) and not store.nbytes


@pytest.mark.parametrize("copy_error", [ValueError("layout"), HipError(719, "launch failure"), KeyboardInterrupt()])
@pytest.mark.parametrize("known", [True, False])
def test_a_failed_copy_that_is_not_released_still_has_an_owner(copy_error, known):
    """L-R8. Nobody but the store knows of the block: it never became an entry."""
    runtime, store = make(9)
    store_chunks(store, runtime, (1,))
    tried, free = [], runtime.free

    def release(ptr):
        tried.append(ptr)
        if len(tried) == 1:
            raise OSError("busy") if known else HipError(709, "context is destroyed")
        free(ptr)

    def fail(ptr):
        raise copy_error

    runtime.free = release
    with pytest.raises((OSError, HipError)) as caught:
        add(store, runtime, b"x", 2, copy=fail)
    assert caught.value.__context__ is copy_error
    assert len(store) == 1 and len(runtime.live) == 2 and store.nbytes == 32
    store.clear()
    known = known and not isinstance(copy_error, HipError)
    # A release that may have happened is not repeated: the address may belong to somebody else by now.
    assert len(runtime.live) == (0 if known else 1) and store.nbytes == (0 if known else 16)
    assert tried.count(tried[0]) == (2 if known else 1)
    store.clear()
    assert len(tried) == (3 if known else 2)


def failing_release(blocks=9, error=OSError("busy")):
    """A store of three one-token prompts whose first block cannot be released until ``broken`` is empty."""
    runtime, store = make(blocks)
    for token in (1, 2, 3):
        store_chunks(store, runtime, (token,))
    tried, broken, free = [], {block(store.find((1, 0)))}, runtime.free

    def release(ptr):
        tried.append(ptr)
        if ptr in broken:
            raise error
        free(ptr)

    runtime.free = release
    return runtime, store, tried, broken


def test_a_failed_release_keeps_neither_the_others_nor_the_record_of_it():
    runtime, store, tried, broken = failing_release()
    with pytest.raises(OSError):
        store.clear()
    assert len(tried) == 3 and not len(store) and matched(store, (1,)) == 0
    assert set(runtime.live) == broken and store.nbytes == 16  # Still held, and still counted.
    with pytest.raises(OSError):
        store.clear()
    broken.clear()
    store.clear()
    assert not runtime.live and not store.nbytes and len(tried) == 5
    store.clear()
    assert len(tried) == 5


def test_a_release_that_faults_is_counted_and_not_repeated():
    runtime, store, tried, broken = failing_release(error=HipError(719, "launch failure"))
    with pytest.raises(HipError):
        store.clear()
    broken.clear()
    store.clear()
    assert len(tried) == 3 and len(runtime.live) == 1 and store.nbytes == 16
    store_chunks(store, runtime, (4,))  # The store goes on with the rest of its budget.
    assert matched(store, (4,)) == 1 and store.nbytes == 32


@pytest.mark.parametrize("fault_first", [False, True])
@pytest.mark.parametrize("name", FAULTS)
def test_no_failed_release_hides_a_device_fault(fault_first, name):
    """L-R11. Whatever failed before or after it."""
    runtime, store = make(9)
    for token in (1, 2, 3):
        store_chunks(store, runtime, (token,))
    first, second, third = (block(store.find((token, 0))) for token in (1, 2, 3))
    errors = dict(zip((first, second), (FAULTS[name](), OSError("busy"))[:: 1 if fault_first else -1], strict=True))
    tried, free = [], runtime.free

    def release(ptr):
        tried.append(ptr)
        if ptr in errors:
            raise errors[ptr]
        free(ptr)

    runtime.free = release
    with pytest.raises(ExceptionGroup) as caught:
        store.clear()
    assert is_device_fault(caught.value) and set(caught.value.exceptions) == set(errors.values())
    assert third not in runtime.live and store.nbytes == 32
    busy = second if fault_first else first
    del errors[busy]
    store.clear()  # Only what is known to have failed is tried again.
    assert tried == [first, second, third, busy] and store.nbytes == 16


def test_an_evicted_prefix_that_is_not_released_uses_the_budget():
    runtime, store, tried, broken = failing_release(3)
    for token in (2, 3):  # The first is the oldest.
        store.find((token, 0))
    with pytest.raises(OSError):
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
    generator.reuse = PromptReuse(64)
    generator.reuse._store = store

    def make_session(needed, prompt_length):
        tries.append(len(store))
        if len(tries) == 1:
            raise HipError(code, "no session")
        return "session"

    generator._make_session = make_session
    if dropped:
        assert generator._open_session(4, 3) == "session" and tries == [2, 1]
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
    store = PrefixStore(100 * gib)
    device = SimpleNamespace(malloc=lambda size: 1, free=lambda ptr: memory.update(free=memory["free"] + gib))
    parent = None
    for n in range(4):
        parent = add(store, device, bytes([n]), n + 1, parent=parent, size=gib)
    generator = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    generator.reuse = store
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
    generator.reuse = PromptReuse(4096)
    generator.weights = SimpleNamespace(runtime=SimpleNamespace(mem_get_info=lambda: (11 * gib, 120 * gib)))
    monkeypatch.setattr(hy4_gguf, "host_available_bytes", lambda: None)
    generator._make_room(9 * gib)
    with pytest.raises(MemoryError, match="needs 10.0 GiB and 11.0 GiB is free"):
        generator._make_room(10 * gib)
