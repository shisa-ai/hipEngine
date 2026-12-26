"""The coordinator of stored prompts, on a model that has no cache code of its own."""
from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.hip import HipError
from hipengine.kvcache.prompt_parts import KVRows, block_bytes
from hipengine.kvcache.prompt_reuse import PromptReuse
from tests.support.failures import FAULTS, shortage

STEP, WIDTH = 4, 3


class Memory:
    """Device calls over host memory, with ``room`` bytes for stored prompts."""

    def __init__(self, room=1 << 20, free=1 << 20):
        self.live, self.room, self.available, self.copies = {}, room, free, 0
        self.fail = None  # Raised by the copy with this number, counted down.
        self.busy = False  # Whether releasing memory fails.

    def mem_get_info(self):
        return self.available, self.available

    def malloc(self, size):
        if sum(map(len, self.live.values())) + size > self.room:
            raise HipError(2, "out of memory")
        owner = ctypes.create_string_buffer(b"\xff" * size, size)
        self.live[ctypes.addressof(owner)] = owner
        return ctypes.addressof(owner)

    def free(self, ptr):
        if self.busy:
            raise OSError("busy")
        del self.live[ptr]

    def memset(self, ptr, value, size):
        ctypes.memset(ptr, value, size)

    def memcpy(self, dst, src, size, kind):
        self.copies += 1
        if self.fail is not None:
            left, error = self.fail
            self.fail = (left - 1, error) if left else None
            if not left:
                raise error
        ctypes.memmove(dst, src, size)


class Model:
    """Two attention layers, the second with a sliding window. What it states about itself is what it runs on."""

    prefill_rows = STEP

    def __init__(self, runtime, *, context=48, ring=7, stays=False):
        self.runtime, self.stays, self.window = runtime, stays, min(ring, 5)
        self.keys = [np.full((n, WIDTH), np.nan, np.float32) for n in (context, ring)]
        self.tokens, self.tags, self.computed = np.empty(0, np.int64), np.empty(0, np.uint64), 0

    @property
    def held_tokens(self):
        return self.tokens, self.tags

    def kv_rows(self):
        return [KVRows(k.ctypes.data, WIDTH * 4, len(k)) for k in self.keys]

    def resume(self, tokens, tags):
        self.tokens = np.array(tokens, np.int64)
        self.tags = np.zeros(len(tokens), np.uint64) if tags is None else np.array(tags, np.uint64)

    def step(self, tokens, tags):
        """Logits of the last token: they depend on every row a real model would read."""
        for token, tag in zip(tokens, tags, strict=True):
            at = len(self.tokens)
            row = np.float32([token, int(tag), at])
            for keys in self.keys:
                keys[at % len(keys)] = row
            self.tokens, self.tags = np.append(self.tokens, token), np.append(self.tags, np.uint64(tag))
            window = [self.keys[1][n % len(self.keys[1])] for n in range(max(0, at + 1 - self.window), at + 1)]
            logits = np.sin(self.keys[0][:at + 1] @ np.float32([1, 3, 7])).sum() + np.cos(window).sum()
            self.computed += 1
        return logits


def generate(reuse, model, ids, tags=None):
    """A prefill loop as every generator has one."""
    row_tags = np.zeros(len(ids), np.uint64) if tags is None else tags
    with reuse.prompt(model, ids, tags) as run:
        if run.start < len(model.tokens):
            model.resume(ids[:run.start], None if tags is None else tags[:run.start])
        for at in range(run.start, len(ids), STEP):
            logits = model.step(ids[at:at + STEP], row_tags[at:at + STEP])
            run.done(min(at + STEP, len(ids)))
    return logits, run


def check(reuse, model, ids, reused, tags=None):
    cold = Model(model.runtime).step(ids, np.zeros(len(ids), np.uint64) if tags is None else tags)
    before = model.computed
    logits, run = generate(reuse, model, ids, tags)
    assert run.start == reused and logits == cold
    assert model.computed - before == len(ids) - reused
    assert run.diagnostics()["reused_tokens"] == reused
    return run


A, B = list(range(100, 122)), list(range(100, 109)) + list(range(300, 313))


@pytest.fixture
def setup():
    memory = Memory()
    return memory, PromptReuse(48)


@pytest.mark.parametrize("ring", [5, 7, 16, 48])
def test_a_model_reuses_prompts_without_cache_code(setup, ring):
    memory, reuse = setup
    model = lambda: Model(memory, ring=ring)  # A new session for each request.
    check(reuse, model(), A, 0)
    check(reuse, model(), A, 20)
    check(reuse, model(), A + [1, 2, 3, 4], 20)
    check(reuse, model(), B, 8)
    check(reuse, model(), A[:9], 8)
    check(reuse, model(), [5] + A, 0)
    reuse.close()
    assert not memory.live


def test_prompt_budget_tracks_request_headroom(setup):
    memory, _ = setup
    free = [0]
    reuse = PromptReuse(48, available=lambda: free[0])
    check(reuse, Model(memory), A, 0)
    assert not reuse.nbytes
    free[0] = 1 << 20
    check(reuse, Model(memory), A, 0)
    assert reuse.nbytes
    reuse.trim(0)
    assert not reuse.nbytes


def test_a_session_that_stays_copies_only_what_another_prompt_overwrites(setup):
    memory, reuse = setup
    model = Model(memory, ring=48, stays=True)
    check(reuse, model, A, 0)
    check(reuse, model, A + [1, 2], 20)
    assert not memory.copies and not len(reuse)
    check(reuse, model, B, 8)
    check(reuse, model, A + [1, 2, 3], 24)
    check(reuse, model, B + [4], 20)
    assert len(reuse) == 6 + 3  # The shared steps once.


def test_a_ring_that_has_dropped_rows_neither_goes_back_nor_is_stored(setup):
    memory, reuse = setup
    model = Model(memory, ring=7, stays=True)
    check(reuse, model, A[:20], 0)
    check(reuse, model, A, 20)  # On from where it stands.
    check(reuse, model, B, 0)
    assert not len(reuse)


class OneStepWindow(Model):
    def __init__(self, memory):
        super().__init__(memory)
        self.window = STEP

    def kv_rows(self):
        full, ring = super().kv_rows()
        return [full, ring._replace(window=STEP)]


def test_promote_shared_window_on_image_fork_and_release_both_parts(setup):
    memory, reuse = setup
    ids = list(range(45))

    def turn(image, start):
        tags = np.zeros(len(ids), np.uint64)
        tags[29] = image
        cold = OneStepWindow(memory).step(ids, tags)
        got, run = generate(reuse, OneStepWindow(memory), ids, tags)
        assert run.start == start and got == cold
        assert reuse.nbytes == sum(map(len, memory.live.values()))

    turn(1, 0)
    turn(2, 16)  # No snapshot at 28 yet. Read through it and save the fork.
    turn(3, 28)
    turn(2, 44)
    turn(1, 44)
    turn(0, 28)  # Same tokens, no image.
    reuse.clear()
    assert not memory.live and not reuse.nbytes


def test_failed_window_promotion_does_not_publish_or_lose_history(setup):
    memory, reuse = setup
    ids = list(range(45))
    generate(reuse, OneStepWindow(memory), ids)
    before = reuse.nbytes
    with reuse.prompt(OneStepWindow(memory), ids[:29]) as run:
        assert run.start == 16
        run.done(20)
        memory.fail = (0, ValueError('window copy'))
        with pytest.raises(ValueError, match='window copy'):
            run.done(24)
    assert reuse.nbytes == before == sum(map(len, memory.live.values()))
    with reuse.prompt(OneStepWindow(memory), ids[:29]) as run:
        assert run.start == 16
    with reuse.prompt(OneStepWindow(memory), ids) as run:
        assert run.start == 44
    reuse.clear()
    assert not memory.live


def test_images_name_a_prompt(setup):
    memory, reuse = setup
    tags = lambda value: np.array([0] * 5 + [value] * 6 + [0] * 11, np.uint64)
    check(reuse, Model(memory), A, 0, tags(7))
    check(reuse, Model(memory), A, 20, tags(7))
    check(reuse, Model(memory), A, 4, tags(8))
    check(reuse, Model(memory), A, 4)


def test_off_stores_nothing_and_says_so(setup):
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    reuse.configure(NS(prefix_cache="off"))
    assert not memory.live
    run = check(reuse, Model(memory), A, 0)
    assert run.diagnostics()["mode"] == "off" and not run.diagnostics()["lookup"] and not memory.live
    reuse.configure(NS(prefix_cache="radix"))
    check(reuse, Model(memory), A, 0)
    check(reuse, Model(memory), A, 20)


def test_a_layout_that_cannot_be_stored_runs_cold(setup):
    _memory, reuse = setup
    assert not block_bytes([KVRows(0, 8, 3)], STEP)  # A ring shorter than a step.
    assert not block_bytes([KVRows(0, 8, 48, tokens=3)], STEP)  # A pooled row across two steps.
    assert block_bytes([KVRows(0, 8, 48), KVRows(0, 2, 12, tokens=4)], STEP) == 34
    with reuse.prompt(object(), A) as run:
        assert run.start == 0 and not run.diagnostics()["lookup"]


def test_without_memory_a_prompt_runs_and_stores_what_fits():
    memory = Memory(room=2 * 2 * STEP * WIDTH * 4)
    reuse = PromptReuse(48)
    check(reuse, Model(memory), A, 0)
    check(reuse, Model(memory), A, 8)


@pytest.mark.parametrize("name", [*FAULTS, "host", "reset"])
def test_a_failed_restore_is_a_cold_prompt_only_if_the_state_is_known(setup, name):
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    model, error = Model(memory), FAULTS[name]() if name in FAULTS else ValueError("layout")
    memory.fail = (3, error)
    if name == "host":
        check(reuse, model, A, 0)
    else:
        resume = model.resume

        def reset(tokens, tags):
            if name == "reset" and memory.fail is None:
                raise OSError("state is unknown")
            resume(tokens, tags)

        model.resume = reset
        with pytest.raises(OSError if name == "reset" else type(error)):
            generate(reuse, model, A)
    assert not any(e.leases for e in reuse._store)  # Whatever happened, nothing stays borrowed.
    check(reuse, Model(memory), A, 20)


@pytest.mark.parametrize("name", [*FAULTS, "memory"])
def test_a_failed_save_costs_a_checkpoint_unless_the_device_failed(setup, name):
    memory, reuse = setup
    memory.malloc, malloc = (lambda size: (_ for _ in ()).throw({**FAULTS, "memory": shortage}[name]())), memory.malloc
    if name == "memory":
        check(reuse, Model(memory), A, 0)
    else:
        with pytest.raises(Exception) as caught:
            generate(reuse, Model(memory), A)
        assert not isinstance(caught.value, AssertionError)
    memory.malloc = malloc
    assert not len(reuse) and not memory.live


def test_a_step_that_can_neither_be_copied_nor_released_is_released_later(setup):
    """L-R8."""
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    memory.fail, memory.busy, stored = (1, ValueError("layout")), True, len(memory.live)
    with pytest.raises(OSError, match="busy"):
        generate(reuse, Model(memory), [5] + A)
    memory.busy = False
    assert len(memory.live) == stored + 1 and reuse.nbytes == sum(map(len, memory.live.values()))
    check(reuse, Model(memory), [5] + A, 0)
    check(reuse, Model(memory), A, 20)
    reuse.close()
    assert not memory.live and not reuse.nbytes


@pytest.mark.parametrize("ending", ["off", "close"])
def test_the_cache_can_end_while_a_prompt_is_restored(setup, ending):
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    copy = memory.memcpy

    def memcpy(*args):
        memory.memcpy = copy
        end = threading.Thread(target=reuse.close if ending == "close" else lambda: reuse.configure(NS(prefix_cache="off")))
        end.start()
        end.join(5)
        assert not end.is_alive() and memory.live  # It does not wait, and what is being read stays.
        copy(*args)

    memory.memcpy = memcpy
    check(reuse, Model(memory), A, 20)
    assert not memory.live and not reuse.nbytes


def test_stored_prompts_give_way_a_few_at_a_time(setup):
    memory, reuse = setup
    for first in range(8):
        check(reuse, Model(memory), [first] + A[:3] + [1], 0)
    tries = []

    def make(enough, error=shortage):
        tries.append(len(reuse))
        if len(reuse) > enough:
            raise error()
        return "session"

    assert reuse.with_room(lambda: make(4)) == "session" and tries == [8, 7, 5, 1]
    with pytest.raises(HipError, match="719"):
        reuse.with_room(lambda: make(0, FAULTS["direct"]))
    assert len(reuse) == 1
    with pytest.raises(HipError, match="memory"):
        reuse.with_room(lambda: make(-1))
    assert not len(reuse)


def test_what_a_request_reads_does_not_give_way(setup):
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    with reuse.prompt(Model(memory), A) as run:
        with pytest.raises(HipError, match="memory"):
            reuse.with_room(lambda: (_ for _ in ()).throw(shortage()))
        assert run.start == 20 and len(reuse) == 5


class Pool:
    """K/V pages with reference counts, as a paged attention backend has them."""

    page = 2

    def __init__(self, pages, slots=2):
        self.rows, self.refs = np.full((pages, self.page, WIDTH), np.nan, np.float32), [0] * pages
        self.tables, self.reclaim = [[] for _ in range(slots)], lambda: False

    def refcount(self, page):
        return self.refs[page]

    def _new(self):
        while 0 not in self.refs and self.reclaim():
            pass
        if 0 not in self.refs:
            raise MemoryError("no page")
        page = self.refs.index(0)
        self.refs[page] = 1
        return page

    def row(self, slot, at):
        """The row to write at ``at``, on a page of the slot's own."""
        table = self.tables[slot]
        if at // self.page == len(table):
            table.append(self._new())
        elif self.refs[table[-1]] > 1:
            page = self._new()
            self.rows[page] = self.rows[table[-1]]
            self.release_pages(table[-1:])
            table[-1] = page
        return self.rows[table[-1]][at % self.page]

    def retain_prefix(self, slot, end):
        pages = tuple(self.tables[slot][:-(-end // self.page)])
        for page in pages:
            self.refs[page] += 1
        return pages

    def release_pages(self, pages):
        for page in pages:
            self.refs[page] -= 1

    def restore_prefix(self, slot, pages):
        self.release_pages(self.tables[slot])
        self.tables[slot] = list(pages)
        for page in pages:
            self.refs[page] += 1
        return True


class Paged:
    """An ordinary model with paged attention. All it says is where its pages are."""

    prefill_rows, stays, held_tokens = STEP, False, (np.empty(0, np.int64), None)

    def __init__(self, runtime, pool, slot=0):
        self.runtime, self.pool, self.slot, self.kv_pages, self.end = runtime, pool, slot, (pool, slot), 0
        pool.restore_prefix(slot, ())

    def resume(self, tokens, tags):
        self.end = len(tokens)
        if not self.end:
            self.pool.restore_prefix(self.slot, ())

    def read(self, tokens):
        for at, token in enumerate(tokens, self.end):
            self.pool.row(self.slot, at)[:] = token, at, 1
        self.end += len(tokens)
        rows = np.concatenate([self.pool.rows[page] for page in self.pool.tables[self.slot]])[:self.end]
        return np.sin(rows @ np.float32([1, 3, 7])).sum()


def read_all(reuse, model, ids, most=64):
    calls, run = [], reuse.begin(model, ids)
    at = run.start
    while at < len(ids):
        calls.append(run.take(at, most))
        logits = model.read(ids[at:at + calls[-1]])
        at += calls[-1]
        run.done(at)
    run.close()
    return logits, run.start, calls


def test_a_paged_model_reuses_prompts_without_cache_code_and_without_extra_calls(setup):
    memory, reuse = setup
    pool = Pool(40)
    cold = lambda ids: Paged(memory, Pool(40)).read(ids)
    # Every beginning is stored, although each prompt is read in one call. Pages can be shared at any step.
    for ids, start in ((A, 0), (A, 20), (A + [1, 2, 3, 4], 20), (B, 8), (A[:9], 8), ([5] + A, 0)):
        assert read_all(reuse, Paged(memory, pool), ids) == (cold(ids), start, [len(ids) - start])
    assert not reuse.nbytes and not memory.live  # The pages belong to the pool.
    # Two running prompts and a pool that is short of pages.
    first, second = Paged(memory, pool), Paged(memory, pool, 1)
    one, two = (reuse.begin(model, ids) for model, ids in ((first, A + [6]), (second, B + [7])))
    assert (one.start, two.start) == (20, 20)
    ids, more = A + [6] + list(range(20)), len(reuse)
    assert first.read(ids[20:]) == cold(ids) and second.read((B + [7])[20:]) == cold(B + [7]) and len(reuse) < more
    one.close()
    two.close()
    for slot in range(2):
        pool.restore_prefix(slot, ())
    reuse.close()
    assert not any(pool.refs)


def test_a_step_that_ends_early_does_not_stop_the_storing(setup):
    memory, reuse = setup
    model = Model(memory)
    with reuse.prompt(model, A) as run:
        for at in (3, 4, 8):
            model.step(A[len(model.tokens):at], [0] * (at - len(model.tokens)))
            run.done(at)
    assert [entry.tokens for entry in reuse._store] == [4, 8]
    check(reuse, Model(memory), A, 8)


def test_windows_inside_one_large_read_are_copied_on_the_way(setup):
    """A read of several steps leaves only its last windows in the ring; the session hands over the others."""
    memory, reuse = setup

    class Large(OneStepWindow):
        captures = None

    ids, chunk = list(range(45)), 5 * STEP
    model = Large(memory)
    ring = model.kv_rows()[1].ptr
    with reuse.prompt(model, ids) as run:
        for start in range(0, 44 // STEP * STEP, chunk):
            end = min(start + chunk, 44 // STEP * STEP)
            with run.reading(start, end):
                for at in range(start + STEP, end + 1, STEP):
                    model.step(ids[at - STEP:at], np.zeros(STEP, np.uint64))
                    model.captures(ring, at)
            assert model.captures is None
    assert reuse.nbytes == sum(map(len, memory.live.values()))
    for length in (5, 13, 41, 45):
        warm, cold = OneStepWindow(memory), OneStepWindow(memory).step(ids[:length], np.zeros(length, np.uint64))
        got, again = generate(reuse, warm, ids[:length])
        assert again.start == (length - 1) // STEP * STEP and got == cold
    reuse.clear()
    assert not memory.live
