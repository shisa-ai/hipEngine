"""The coordinator of stored prompts, on a model that has no cache code of its own."""
from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

from hipengine.core.hip import HipError
from hipengine.kvcache import prompt_reuse
from hipengine.kvcache.prompt_parts import (
    CopiedArrays, CopiedRows, HostValue, KVRows, SessionState, StatePart, Stops, StoredState, block_bytes,
)
from hipengine.kvcache.prompt_reuse import PromptReuse
from tests.support.failures import FAULTS, fault, shortage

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
def setup(monkeypatch):
    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 0)  # Two steps of these models.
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


class Wide(Model):
    """The same tokens and steps in rows of another type."""

    def __init__(self, runtime):
        super().__init__(runtime)
        self.keys = [keys.astype(np.float64) for keys in self.keys]

    def kv_rows(self):
        return [KVRows(k.ctypes.data, WIDTH * 8, len(k)) for k in self.keys]


class Short(Model):
    prefill_rows = STEP // 2


class Extra(Model):
    """With a state of its own beside the rows: ``name`` and size are the model's."""

    def __init__(self, runtime, name, size):
        super().__init__(runtime)
        self.sum = np.zeros(size, np.float32)
        self.part = CopiedArrays(runtime, name, lambda end: [(self.sum.ctypes.data, self.sum.nbytes)])

    def other_state(self):
        return [self.part]

    def step(self, tokens, tags):
        for token in tokens:
            self.sum[:] = self.sum * .5 + token
        return super().step(tokens, tags) + self.sum.sum()


def test_no_state_goes_to_another_layout_step_or_model(setup):
    memory, reuse = setup
    kinds = [Model, Wide, Short, lambda m: Extra(m, "sums", 2), lambda m: Extra(m, "sums", 3), lambda m: Extra(m, "other", 2)]
    # All of them store the same prompt in one place, and each finds only its own.
    for start in (0, 20):
        for kind in kinds:
            tags = np.zeros(len(A), np.uint64)
            logits, run = generate(reuse, kind(memory), A)
            cold = kind(memory)
            for at in range(0, len(A), STEP):
                expected = cold.step(A[at:at + STEP], tags[at:at + STEP])
            assert run.start == start and logits == expected
    # Another loaded model has a store of its own.
    check(PromptReuse(48), Model(memory), A, 0)


def test_off_stores_nothing_and_says_so(setup):
    memory, reuse = setup
    check(reuse, Model(memory), A, 0)
    reuse.configure(NS(prefix_cache="off"))
    assert not memory.live
    run = check(reuse, Model(memory), A, 0)
    assert run.last == 0 and run.ends() == []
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
        assert run.start == run.last == 0 and not run.diagnostics()["lookup"]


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


@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("ending", ["close", "clear", "off"])
def test_the_cache_can_end_while_a_prompt_is_stored(setup, ending, paged):
    """A server that shuts down while a snapshot is built. It waits for that one, and nothing is stored after it."""

    memory, reuse = setup
    pool = Pool(32)
    device, name = (pool, "retain_prefix") if paged else (memory, "memcpy")
    end = {"close": reuse.close, "clear": reuse.clear, "off": lambda: reuse.configure(NS(prefix_cache="off"))}[ending]
    keep, enders, early = getattr(device, name), [], []

    def slow(*args):
        if not enders:
            enders.append(threading.Thread(target=end))
            enders[0].start()
            enders[0].join(0.05)
            early.append(not enders[0].is_alive())
        return keep(*args)

    setattr(device, name, slow)
    if paged:
        read_all(reuse, Paged(memory, pool), A)
        pool.restore_prefix(0, ())  # The request ends.
    else:
        generate(reuse, Model(memory), A)
    enders[0].join(5)
    assert early == [False] and not enders[0].is_alive()
    setattr(device, name, keep)
    if ending == "clear":
        reuse.clear()  # What was read after it could be stored again.
    assert not len(reuse) and not memory.live and not any(pool.refs)
    if ending != "clear":  # Nothing is stored any more.
        generate(reuse, Model(memory), A)
        assert not len(reuse) and not memory.live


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

    def in_use(self, page):
        return any(page in table for table in self.tables)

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
            self._drop(table[-1:])
            table[-1] = page
        return self.rows[table[-1]][at % self.page]

    def retain_prefix(self, slot, end):
        pages = tuple(self.tables[slot][:-(-end // self.page)])
        for page in pages:
            self.refs[page] += 1
        return pages

    def _drop(self, pages):
        for page in pages:
            self.refs[page] -= 1

    def release_pages(self, pages):
        self._drop(pages)

    def blank(self, slot, start, end):
        for at in range(start, end):
            self.row(slot, at)[:] = 0

    def restore_prefix(self, slot, pages):
        self._drop(self.tables[slot])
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


def test_no_state_goes_to_a_pool_that_was_built_again(setup):
    memory, reuse = setup
    seen = set()
    for _ in range(20):  # Nothing but a stored prompt holds the pool before, so only that keeps its id from the next one.
        pool = Pool(40)
        assert read_all(reuse, Paged(memory, pool), A)[:2] == (Paged(memory, Pool(40)).read(A), 0)
        assert read_all(reuse, Paged(memory, pool), A)[1] == 20
        seen.add(id(pool))
        del pool
    assert len(seen) == 20
    reuse.close()


def test_a_short_pool_keeps_prompts_whose_pages_a_running_request_holds(setup):
    memory, reuse = setup
    pool = Pool(40)
    running, other = Paged(memory, pool), Paged(memory, pool, 1)
    with reuse.prompt(running, A) as run:
        running.read(A)
        run.done(len(A))
    read_all(reuse, other, B)
    pool.restore_prefix(1, ())
    held = {end for end in (4, 8, 12, 16, 20) if run.stored(A[:end])}
    assert held == {4, 8, 12, 16, 20}
    while pool.reclaim():
        pass
    # Dropping the stored beginnings of A would free nothing while its slot has the pages.
    assert held == {end for end in held if run.stored(A[:end])}
    assert not any(run.stored(B[:end]) for end in (12, 16, 20))
    pool.restore_prefix(0, ())
    while pool.reclaim():
        pass
    assert not len(reuse) and not any(pool.refs)


class Summary(StatePart):
    """A recurrence whose copy waits for the device. ``inside`` can be taken within a call."""

    kind, nbytes, costly = "summary", 8, True

    def __init__(self, model):
        self.model = model

    def reaches(self, start, end, cursor):
        return end == cursor or end == self.model.inside

    def save(self, state, start, end, cursor):
        self.model.copies.append(end)
        return state.own(self.model.sums[end], self.model.gone.append)

    def restore(self, kept, done, end):
        self.model.sums = {end: kept[-1]}


class Hybrid(Paged):
    """Paged attention and a recurrence, as Qwen has them."""

    def __init__(self, runtime, pool, slot=0):
        super().__init__(runtime, pool, slot)
        self.sums, self.inside, self.copies, self.gone = {0: 0.0}, None, [], []

    def other_state(self):
        return (Summary(self),)

    def resume(self, tokens, tags):
        super().resume(tokens, tags)
        if not self.end:
            self.sums = {0: 0.0}

    def read(self, tokens):
        for token in tokens:
            at = max(self.sums)
            self.sums[at + 1] = self.sums[at] * .5 + token
        return super().read(tokens) + self.sums[max(self.sums)]


def test_a_costly_state_is_taken_once_at_the_last_full_step(setup):
    memory, reuse = setup
    pool = Pool(60)
    cold = lambda ids: Hybrid(memory, Pool(60)).read(ids)
    model = Hybrid(memory, pool)
    assert read_all(reuse, model, A) == (cold(A), 0, [20, 2])
    assert model.copies == [20] and len(reuse) == 1
    # One that the kernels copied within the call needs no second call.
    model = Hybrid(memory, pool)
    model.inside = 24
    ids = A + [1, 2, 3, 4]
    assert read_all(reuse, model, ids) == (cold(ids), 20, [6]) and model.copies == [24]
    # Nothing is stored in the middle of a prompt.
    model = Hybrid(memory, pool)
    assert read_all(reuse, model, [7] * 21, most=4)[2] == [4] * 5 + [1] and model.copies == [20]


@pytest.mark.parametrize("header", [1, 3])
def test_a_costly_state_is_not_taken_in_the_header_that_ends_a_prompt(setup, monkeypatch, header):
    """The next turn has another header there, and went back a whole turn if the last step ended in it."""
    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 3)
    memory, reuse = setup
    pool, cold = Pool(60), lambda ids: Hybrid(memory, Pool(60)).read(ids)
    said = list(range(40, 60))
    for turn, tokens in enumerate((20, 28, 36)):  # Each ends with a full step.
        ids, model = [*said[:tokens - header], *[90] * header], Hybrid(memory, pool)
        said = said[:tokens - header] + list(range(60 + 10 * turn, 70 + 10 * turn))
        logits, start, _ = read_all(reuse, model, ids)
        assert logits == cold(ids) and (start, model.copies) == ((0, 16, 24)[turn], [(16, 24, 32)[turn]])


@pytest.fixture
def close_stops(monkeypatch):
    monkeypatch.setattr(Stops, "apart", STEP)


SYSTEM = list(range(100, 113))  # Three full steps and one token.


@pytest.mark.parametrize("costly", [True, False])
@pytest.mark.parametrize("most", [STEP, 64])
def test_a_shared_beginning_is_stored_when_the_second_prompt_with_it_comes(setup, monkeypatch, close_stops, costly, most):
    monkeypatch.setattr(Summary, "costly", costly)
    memory, reuse = setup
    pool, starts = Pool(200), []
    for i in range(4):
        ids, model = SYSTEM + [i] * 40, Hybrid(memory, pool)
        logits, start, calls = read_all(reuse, model, ids, most)
        assert logits == Hybrid(memory, Pool(60)).read(ids)
        starts.append(start)
        if most == 64:  # Only the second one needs a call more, once.
            assert calls == ([52, 1] if costly else [48, 4, 1]) if i == 0 else calls[0] == (12 if i == 1 else 40 - (not costly) * 4)
        elif costly:
            assert model.copies == [[52], [12, 52], [52], [52]][i]
    assert starts == ([0, 0, 12, 12] if costly or most == 64 else [0, 12, 12, 12])  # Or each call is stored anyway.


def test_waiting_prompts_share_what_the_first_one_reads(setup, close_stops):
    memory, reuse = setup
    pool, prompts = Pool(200), [SYSTEM + [i] * 40 for i in range(3)] + [SYSTEM[:9] + [9] * 40]
    waiting = list(prompts)
    reuse.waiting = lambda: [(ids, None) for ids in waiting]
    starts = []
    for ids in prompts:
        waiting.remove(ids)
        logits, start, _ = read_all(reuse, Hybrid(memory, pool), ids)
        assert logits == Hybrid(memory, Pool(60)).read(ids)
        starts.append(start)
    assert starts == [0, 12, 12, 8]


def test_a_prompt_waits_only_while_another_one_is_about_to_store_more_of_it(setup, close_stops):
    memory, reuse = setup
    pool, ids = Pool(200), [tuple(SYSTEM + [i] * 40) for i in range(3)] + [tuple(range(50)), tuple(range(100, 104)) * 9]
    waiting = list(ids)
    reuse.waiting = lambda: [(prompt, None) for prompt in waiting]
    ready = lambda: [prompt[-1] for prompt in waiting if not reuse.later(prompt)]
    assert ready() == [0, 49]  # The last one shares only one full step with the others.
    del waiting[0]
    model = Hybrid(memory, pool)
    with reuse.prompt(model, ids[0]) as run:
        assert ready() == [49]
        model.read(ids[0][:8])
        run.done(8)
        assert ready() == [49]
        model.read(ids[0][8:12])
        run.done(12)
        assert ready() == [1, 2, 49, 103]
        reuse.clear()
        assert ready() == [1, 49]  # Too late for the first one. But now the second one will store it.
    reuse.mode = "off"
    assert len(ready()) == 4


def test_a_prompt_does_not_wait_for_one_that_ended_or_for_what_it_has(setup, close_stops):
    memory, reuse = setup
    pool, own = Pool(200), tuple(SYSTEM + [1] * 40)
    waiting = [(own + (3,), None)]
    reuse.waiting = lambda: waiting
    read_all(reuse, Hybrid(memory, pool), own)
    run = reuse.begin(Hybrid(memory, pool), SYSTEM + [2] * 40)
    assert not reuse.later(*waiting[0])  # All of its own beginning is stored.
    run.close()
    reuse.clear()
    run = reuse.begin(Hybrid(memory, pool), SYSTEM + [2] * 40)
    assert reuse.later(*waiting[0])
    run.close()
    assert not reuse.later(*waiting[0]) and not reuse._reading


def test_a_prompt_that_starts_to_wait_later_is_seen_too(setup, close_stops):
    memory, reuse = setup
    waiting = []
    reuse.waiting = lambda: waiting
    model, ids = Hybrid(memory, Pool(200)), SYSTEM + [1] * 40
    with reuse.prompt(model, ids) as run:
        model.read(ids[:run.take(0, 4)])
        run.done(4)
        waiting += [(SYSTEM + [2] * 40, None), (ids, None), (ids[:4] + [3] * 40, None)]
        assert run.take(4, 64) == 8  # Not where the last one parts: that is behind.
        model.read(ids[4:12])
        run.done(12)
        waiting.clear()
        assert run.take(12, 64) == 40


def test_a_waiting_prompt_with_another_image_parts_there(setup, close_stops):
    memory, reuse = setup
    ids = SYSTEM + [1] * 40
    tags = [0] * 6 + [5] * 6 + [0] * 41
    other = np.asarray([0] * 6 + [6] * 6 + [0] * 41, np.uint64)
    for waits, end in ((tags, 52), (other, 4), (None, 4)):
        reuse.waiting = lambda: [(ids + [3] * 20, None if waits is None else list(waits) + [0] * 20)]
        with reuse.prompt(Hybrid(memory, Pool(200)), ids, tags) as run:
            assert run.take(0, 64) == end


def test_a_beginning_that_saves_little_is_not_worth_a_stop(setup):
    memory, reuse = setup
    pool = Pool(200)
    for i in range(3):
        assert read_all(reuse, Hybrid(memory, pool), SYSTEM + [i] * 40)[1:] == (0, [52, 1])


def test_what_a_session_generates_is_stored_once_and_goes_first(setup):
    memory, reuse = setup
    pool = Pool(60)
    model, ids = Hybrid(memory, pool), A[:21]
    run = reuse.begin(model, ids)
    model.read(ids[:20])
    run.done(20)
    model.read(ids[20:])
    run.done(21)
    for token in range(50, 65):
        model.read([token])
        ids = [*ids, token]
        run.here(ids)
    assert model.copies == [20, 24, 28, 32, 36]
    assert [entry.tokens for entry in reuse._store] == [20, 36]
    # A prompt that goes on from there makes it a stored prompt like others.
    assert read_all(reuse, Hybrid(memory, pool, 1), ids[:36] + [9, 9])[1] == 36
    model.read([1, 2, 3, 4])
    run.here([*ids, 1, 2, 3, 4])
    run.close()
    assert [entry.tokens for entry in reuse._store] == [20, 36, 40]
    assert reuse.give_way() and [entry.tokens for entry in reuse._store] == [36, 40]


def test_what_a_session_generates_never_costs_its_own_prompt(setup):
    memory, reuse = setup
    pool, reuse.most = Pool(60), 1
    read_all(reuse, Hybrid(memory, pool, 1), B)
    model = Hybrid(memory, pool)
    run = reuse.begin(model, A)
    model.read(A[:20])
    run.done(20)
    model.read([*A[20:], 1, 2])
    run.here([*A, 1, 2])  # There is only room for one. Clients send the prompt again more often than the answer.
    assert model.copies == [20, 24] and [entry.tokens for entry in reuse._store] == [20]
    reuse.most = 2
    read_all(reuse, Hybrid(memory, pool, 1), B)
    model.read([1, 2, 3, 4])
    run.here([*A, 1, 2, 1, 2, 3, 4])  # Now that of another prompt goes, which was used longer ago.
    run.close()
    assert [entry.tokens for entry in reuse._store] == [20, 28]


def test_an_account_outside_the_store_limits_it(setup):
    memory, reuse = setup
    pool, seen = Pool(60), []
    allowed = [2]

    def settle(states):
        seen.append(len(states))
        return len(states) <= allowed[0]

    reuse.settle = settle
    for first in range(4):
        read_all(reuse, Hybrid(memory, pool), [first] + A)
        assert len(reuse) == min(first + 1, 2) == seen[-1]
    allowed[0] = 1  # Something else took memory.
    assert reuse.fit() and len(reuse) == 1
    allowed[0] = 0  # One that is too much on its own does not stay either.
    assert reuse.fit() and not len(reuse)
    read_all(reuse, Hybrid(memory, pool), A)
    assert not len(reuse) and seen[-1] == 0
    allowed[0], reuse.most = 9, 1
    for first in range(2):
        read_all(reuse, Hybrid(memory, pool), [first] + A)
    assert len(reuse) == 1
    reuse.clear()
    for slot in range(2):
        pool.restore_prefix(slot, ())
    assert not any(pool.refs) and seen[-1] == 0


def test_what_others_continue_does_not_go_for_the_limit(setup):
    """That raised in the middle of a prefill, and the engine stopped."""
    memory, reuse = setup

    class Free(Extra):
        """Its prefill can end anywhere. Each prompt is stored at its end: a sum, and the rows since the one before."""

        stops = Stops()
        stops.call = 64

        def __init__(self):
            super().__init__(memory, "sum", 2)
            self.keys[1] = np.full_like(self.keys[0], np.nan)  # No ring.

        def read(self, tokens):
            return self.step(tokens, [0] * len(tokens))

    reuse.most = 1
    for ids, start in ((A[:8], 0), (A[:16], 8)):  # The second one continues the first one, of which only the rows stay.
        assert read_all(reuse, Free(), ids)[:2] == (Free().read(ids), start)
    assert [(entry.tokens, entry.bare) for entry in reuse._store] == [(8, True), (16, False)]
    model = Free()
    with reuse.prompt(model, A) as run:  # Both are read from, so neither can go when the first one is complete again.
        assert run.start == 16
        assert read_all(reuse, Free(), A[:8])[:2] == (Free().read(A[:8]), 0) and len(reuse.states()) == 2
        assert model.read(A[16:]) == Free().read(A)
    assert reuse.fit() and len(reuse.states()) == 1
    reuse.clear()
    assert not reuse.nbytes and not reuse._store.held()


def test_a_session_that_got_its_state_from_another_one_stores_what_follows(setup):
    memory, reuse = setup
    pool = Pool(60)
    model = Hybrid(memory, pool)
    model.read(A[:6])
    run = reuse.begin(model, A, held=6)
    assert run.start == 6 and run.last == 20
    model.read(A[6:20])
    run.done(20)
    run.close()
    assert [entry.tokens for entry in reuse._store] == [20]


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


class Behind(StatePart):
    """A drafter that may have read less than the model. ``read`` is where it has a copy of its state."""

    kind, late, nbytes = "behind", True, 24

    def __init__(self, runtime, read, room=True):
        self.runtime, self.read, self.room, self.resumed = runtime, set(read), room, None

    def reaches(self, start, end, cursor):
        return end in self.read

    def save(self, state, start, end, cursor):
        return state.block(self.runtime, self.nbytes) if self.room else None

    def resume(self, kept, known, end):
        assert len(kept) == bool(known) and all(block.ptr in self.runtime.live for block in kept)
        self.resumed = known, end


def drafting(model, *read, **how):
    """``model`` with a drafter that can be copied after ``read`` tokens."""

    model.behind = Behind(model.runtime, read, **how)
    others = model.other_state() if hasattr(model, "other_state") else ()
    model.other_state = lambda: (*others, model.behind)
    return model


@pytest.fixture(params=["rows", "pages", "costly"])
def late_model(request, setup):
    memory, reuse = setup
    pool = Pool(200, slots=1)
    make = {"rows": lambda: Model(memory), "pages": lambda: Paged(memory, pool), "costly": lambda: Hybrid(memory, pool)}

    def ask(ids, model):
        """Read ``ids`` as a generator does. Returns where the model and its drafter went on."""

        run = reuse.begin(model, ids)
        at = run.start
        while at < len(ids):
            n = run.take(at, STEP)
            model.step(ids[at:at + n], [0] * n) if request.param == "rows" else model.read(ids[at:at + n])
            at += n
            run.done(at)
        run.close()
        return run.start, model.behind.resumed if hasattr(model, "behind") else None

    return make[request.param], ask


def test_a_part_that_is_behind_never_costs_the_session_its_beginning(late_model):
    make, ask = late_model
    last = (len(A) - 1) // STEP * STEP
    assert ask(A, drafting(make())) == (0, (0, 0))  # Its drafter could not be copied anywhere.
    assert ask(A, drafting(make())) == (last, (0, last))
    longer = A + [91] * (2 * STEP)
    end = (len(longer) - 1) // STEP * STEP
    assert ask(longer, drafting(make(), end)) == (last, (0, last))  # Now it could, at the end.
    assert ask(longer, make()) == (end, None)
    assert ask(longer, drafting(make())) == (end, (end, end))
    more = longer + [92] * (3 * STEP)
    ask(more, make())  # Somebody without a drafter goes on from there.
    assert ask(more, drafting(make()))[1] == (end, (len(more) - 1) // STEP * STEP)


def test_a_part_that_has_caught_up_joins_what_is_stored(late_model, setup):
    make, ask = late_model
    memory, reuse = setup
    last = (len(A) - 1) // STEP * STEP
    model = drafting(make(), last)
    run = reuse.begin(model, A)  # Both read the same prompt, and the one without a drafter is faster.
    ask(A, make())
    saves, used, entries = reuse.counts["saves"], reuse.nbytes, len(reuse)
    for at in range(0, last, STEP):
        model.step(A[at:at + STEP], [0] * STEP) if hasattr(model, "step") else model.read(A[at:at + STEP])
        run.done(at + STEP)
    run.close()
    assert (reuse.counts["saves"], len(reuse), reuse.nbytes) == (saves, entries, used + Behind.nbytes)
    assert ask(A, drafting(make())) == (last, (last, last))


def test_without_memory_for_a_late_part_the_rest_is_stored(late_model, setup):
    make, ask = late_model
    last = (len(A) - 1) // STEP * STEP
    ask(A, drafting(make(), last, room=False))
    assert ask(A, drafting(make())) == (last, (0, last))
    setup[1].clear()
    assert not setup[0].live or all(not getattr(entry, "nbytes", 0) for entry in setup[1]._store)


@pytest.mark.parametrize("error", [ValueError("no"), fault()])
@pytest.mark.parametrize("held", [0, 2 * STEP])
def test_a_prompt_that_could_not_begin_is_not_waited_for(setup, close_stops, held, error):
    """P5-R1. Nobody gets the run of a ``begin`` that fails, so nobody could close it."""

    memory, reuse = setup
    pool, ids = Pool(200), SYSTEM + [1] * 40
    read_all(reuse, Hybrid(memory, pool), SYSTEM[:9])  # So the failure comes after a restore, with a loan.
    waiting = tuple(SYSTEM + [2] * 40)
    reuse.waiting = lambda: [(waiting, None)]
    model = drafting(Hybrid(memory, pool))

    def refuse(kept, known, end):
        raise error

    model.behind.resume = refuse
    with pytest.raises(type(error)):
        reuse.begin(model, ids, held=held)
    assert not reuse._reading and not reuse.later(waiting) and not any(entry.leases for entry in reuse._store)
    with reuse.prompt(Hybrid(memory, pool, 1), ids):
        assert reuse.later(waiting)  # As it is while somebody does read it.
    pool.restore_prefix(0, ())
    pool.restore_prefix(1, ())
    reuse.close()
    assert not memory.live and not any(pool.refs)


def test_a_late_part_can_have_the_session_read_again_only_if_that_can_go_back(late_model, setup):
    make, ask = late_model
    last = (len(A) - 1) // STEP * STEP
    ask(A, make())
    model = drafting(make())
    model.behind.replays = lambda kept, known, end: end - 2 * STEP
    start, resumed = ask(A, model)
    goes_back = SessionState(model).rewinds(last)  # A recurrence cannot, and neither can a ring that has dropped rows.
    assert start == (last - 2 * STEP if goes_back else last) and resumed == (0, start)
    # What it read again was stored already, and what comes after that still is.
    entries = len(setup[1])
    longer = A + [91] * (2 * STEP)
    model = drafting(make())
    model.behind.replays = lambda kept, known, end: end - STEP
    ask(longer, model)
    assert ask(longer, make())[0] == (len(longer) - 1) // STEP * STEP and len(setup[1]) > entries


def test_strategies_leave_nothing_of_another_prompt_in_a_gap(setup):
    """What a late part does not have is zero, wherever its copy ends."""

    memory, _reuse = setup
    rows = np.full((12, 3), 9, np.uint8)
    state, value = np.full(5, 9, np.uint8), []
    parts = (CopiedRows(memory, [KVRows(rows.ctypes.data, 3, 12)], 4, "drafter", late=True),
             CopiedArrays(memory, "last", lambda end: [(state.ctypes.data, 5)], late=True),
             HostValue("seen", lambda: 7, value.append, late=True))
    kept = []
    for end in (4, 8):
        stored = StoredState()
        assert stored.add(parts, end - 4, end, end)
        kept.append(stored)
    for links, known, end, zero in ((kept, 8, 8, ()), (kept, 8, 11, (8, 9, 10)), (kept[1:], 8, 8, (0, 1, 2, 3)),
                                    ([], 0, 11, range(11)), ([], 0, 0, ())):
        rows[:], state[:] = 5, 5
        value.clear()
        for part in parts:
            part.resume([link.kept[part.kind] for link in links], known, end)
        assert [n for n in range(end) if not rows[n].any()] == list(zero)
        assert all((rows[n] == 9).all() for n in range(end) if n not in zero) and (rows[end:] == 5).all()
        assert (state == (5 if not end else 9 if known == end else 0)).all()
        assert value == ([] if not end else [7 if known == end else None])
    for stored in kept:
        stored.release()
    assert not memory.live
