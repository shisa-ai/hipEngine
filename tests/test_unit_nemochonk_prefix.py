"""NemoChonk's stored prompts on host memory: who owns each part, and what running requests share."""
from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.core.dtype import DType
from hipengine.core.hip import HipError, HipMemcpyKind
from hipengine.generation import nemochonk
from hipengine.generation.nemochonk import NemochonkGenerator, NemochonkResidentModelRunner
from hipengine.kvcache.prefix_store import prefix_keys
from hipengine.kvcache.prompt_parts import SessionState
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.runtime.nemochonk_device import (
    DeviceAllocator, NemochonkSlot, PromptHiddenRows, _NemochonkPagedKVStore,
)

STEP, PAGE, SLOTS = 8, 4, 3
ROW = 8  # Bytes of one hidden row.


class HostMemory:
    """Device calls over host buffers. ``fail`` names a call, how often it still works, and its error."""

    def __init__(self):
        self.live, self.fail, self.available = {}, {}, 1 << 24

    def _call(self, name):
        if name in self.fail:
            left, error = self.fail[name]
            if not left:
                raise error
            self.fail[name] = (left - 1, error)

    def mem_get_info(self):
        return self.available, self.available

    def malloc(self, size):
        self._call("malloc")
        owner = ctypes.create_string_buffer(size)
        self.live[ctypes.addressof(owner)] = owner
        return ctypes.addressof(owner)

    def free(self, ptr):
        self._call("free")
        del self.live[ptr]

    def memset(self, ptr, value, size):
        ctypes.memset(ptr, value, size)

    def memcpy(self, dst, src, size, kind):
        if kind == HipMemcpyKind.HOST_TO_DEVICE:
            self._call("upload")
        ctypes.memmove(dst, src, size)

    def memcpy_async(self, dst, src, size, kind, stream):
        self._call("copy")
        ctypes.memmove(dst, src, size)


class Head:
    """K/V pages for each slot, whose rows name the tokens they were computed from."""

    def __init__(self, runtime, context, pool_pages):
        self.allocator = DeviceAllocator(runtime)
        glue = SimpleNamespace(set_live_count=lambda spans, value: None)
        self.kv_store = _NemochonkPagedKVStore(
            self.allocator, runtime, context_length=context, page_size=PAGE, max_pages_per_slot=context // PAGE,
            num_slots=SLOTS, pool_pages=pool_pages, storage_dtype=DType.BF16, glue=glue)
        self.kv_store.add_layer(0, kv_width=2, fp8_kv=False, has_indexer=False, indexer_width=0, fp8_indexer=False)
        self.positions = [0] * SLOTS

    def rows(self, slot, start, count):
        table, base = self.kv_store.block_table(slot), self.kv_store.layers[0].k_cache
        for at in range(start, start + count):
            address = base + (table[at // PAGE] * PAGE + at % PAGE) * 4
            yield np.ctypeslib.as_array(ctypes.cast(address, ctypes.POINTER(ctypes.c_uint16)), (2,))

    def read(self, slot, values, start):
        """Write a row for each value, and return a digest of every row up to there."""
        assert start == self.positions[slot]
        self.kv_store.prepare_write(slot, start, len(values))
        for row, value, at in zip(self.rows(slot, start, len(values)), values, range(start, start + len(values)), strict=True):
            row[:] = int(value) % 65521, at
        self.positions[slot] = start + len(values)
        self.kv_store.set_live_count(slot, self.positions[slot])
        return hash(tuple(int(v) for row in self.rows(slot, 0, self.positions[slot]) for v in row))

    def set_position(self, position, *, slot=0):
        self.positions[slot] = max(0, position)

    def reset_slot(self, slot):
        self.kv_store.reset_slot(slot)
        self.positions[slot] = 0


class Target(Head):
    """A model with K/V pages and a recurrent state, one number per slot."""

    def __init__(self, runtime, context=64, pool_pages=64):
        super().__init__(runtime, context, pool_pages)
        self.runtime, self.spec, self.calls = runtime, SimpleNamespace(hidden_size=ROW // 2), 0
        self.states = np.zeros((SLOTS, 2), np.uint64)

    def recurrent_arrays(self, slot):
        return [(self.states[slot, n:].ctypes.data, 8) for n in range(2)]

    def reset_slot(self, slot):
        super().reset_slot(slot)
        self.states[slot] = 0

    def forward(self, slot, tokens, start, hidden=None):
        self.calls += len(tokens)
        for at, token in enumerate(tokens, start):
            self.states[slot] = (self.states[slot] * np.uint64(31) + np.uint64([token + 1, at])) % np.uint64(1 << 31)
            if hidden is not None:
                hidden[at - start] = self.states[slot, 0]
        return self.read(slot, tokens, start), tuple(int(v) for v in self.states[slot])


class Request:
    """A running prompt in one slot, read one call at a time as the scheduler does it."""

    def __init__(self, reuse, target, slot, ids, *, draft=None, tags=None, most=64):
        """``most`` is the largest call."""
        self.target, self.draft, self.slot, self.ids = target, draft, slot, tuple(ids)
        target.reset_slot(slot)
        self.memory = np.full(min(len(ids), most + 1), 2**63, np.uint64)  # Rows that nobody computed or restored.
        self.hidden = PromptHiddenRows(target.runtime, self.memory.ctypes.data, ROW, len(self.memory))
        session = NemochonkSlot(target, slot, step=STEP, draft=draft, hidden=self.hidden)
        self.run = reuse.begin(session, ids, tags)
        self.at, self.logits = self.run.start, None
        if draft is not None and not self.at:
            draft.reset_slot(slot)

    def rows_from(self, address):
        return self.memory[(address - self.memory.ctypes.data) // ROW:]

    def step(self, most=64):
        end = self.at + self.run.take(self.at, most)
        rows = self.rows_from(self.hidden.write(self.at, end - self.at))
        self.logits = self.target.forward(self.slot, self.ids[self.at:end], self.at, rows)
        if self.draft is not None:  # Token n is read with hidden row n - 1.
            first = max(0, self.at - 1)
            values = [int(self.rows_from(self.hidden.row(n))[0]) + self.ids[n + 1] for n in range(first, end - 1)]
            self.logits += (self.draft.read(self.slot, values, first) if values else None,)
        self.at = end
        self.run.done(end)
        return end == len(self.ids)

    def finish(self, most=64):
        while not self.step(most):
            pass
        self.run.close()
        return self

    def end(self):
        self.run.close()
        for head in filter(None, (self.target, self.draft)):
            head.reset_slot(self.slot)


def serve(reuse, target, ids, *, draft=None, tags=None):
    request = Request(reuse, target, 0, ids, draft=draft, tags=tags).finish()
    request.end()
    return request.logits, request.run.start


def cold(ids, *, drafts=False):
    runtime = HostMemory()
    reuse = PromptReuse(64)
    reuse.configure(SimpleNamespace(prefix_cache="off"))
    return serve(reuse, Target(runtime), ids, draft=Head(runtime, 64, 64) if drafts else None)[0]


@pytest.fixture
def model():
    runtime = HostMemory()
    target, draft = Target(runtime), Head(runtime, 64, 64)
    reuse = PromptReuse(64)

    def held():
        return (len(runtime.live), reuse.nbytes, tuple(target.kv_store._refcounts), tuple(draft.kv_store._refcounts))

    return SimpleNamespace(runtime=runtime, target=target, draft=draft, reuse=reuse, held=held)


A = tuple(range(100, 126))  # Stored at 16 and 24.
B = A[:20] + tuple(range(300, 306))  # Leaves A after 20 tokens. Stored at 16 and 24.


@pytest.mark.parametrize("drafts", [False, True])
def test_a_restored_prompt_ends_like_a_cold_one(model, drafts):
    draft = model.draft if drafts else None
    for ids, reused in ((A, 0), (A, 24), (A + (1, 2, 3), 24), (B, 16), (B[:17], 16), ((5,) + A, 0)):
        before = model.target.calls
        assert serve(model.reuse, model.target, ids, draft=draft) == (cold(ids, drafts=drafts), reused)
        assert model.target.calls - before == len(ids) - reused
    model.reuse.close()
    assert not model.reuse.nbytes and not model.target.kv_store.used_pages and not model.draft.kv_store.used_pages


def test_a_drafting_prompt_goes_on_from_an_ordinary_one_and_leaves_more(model):
    plain = lambda ids: serve(model.reuse, model.target, ids)[1]
    drafting = lambda ids: serve(model.reuse, model.target, ids, draft=model.draft)[1]
    assert plain(A) == 0
    one = model.reuse.nbytes // 2
    assert drafting(A) == 24  # An ordinary prompt left nothing for the draft head, which has zeros there.
    assert model.reuse.nbytes == 2 * one and not draft_pages(model)
    longer = A + tuple(range(500, 500 + STEP))
    assert drafting(longer) == 24 and plain(longer) == 32
    assert model.reuse.nbytes == 3 * one + ROW  # One hidden row, however long the prompt is.
    assert draft_pages(model) == {32} and drafting(longer + (1,)) == 32


@pytest.mark.parametrize("most", [1, 3, 8, 20])
@pytest.mark.parametrize("stored", [(), A, A[:17]])
def test_a_draft_head_reads_behind_calls_of_any_size(model, most, stored):
    """With room for the hidden rows of one call and the row before it."""

    if stored:
        serve(model.reuse, model.target, stored, draft=model.draft)
    request = Request(model.reuse, model.target, 1, A, draft=model.draft, most=most)
    assert request.finish(most).logits == cold(A, drafts=True)
    assert len(request.memory) == most + 1
    with pytest.raises(IndexError):
        request.hidden.row(0)


def draft_pages(model):
    """Where stored prompts have pages of the draft head."""

    return {entry.tokens for entry in model.reuse._store if ("pages", id(model.draft.kv_store)) in entry.state.kept}


@pytest.mark.parametrize("known", [0, 16, 24])
def test_what_a_draft_head_has_not_read_is_zero(model, known):
    """And not what a page held before, or what another request reads."""

    serve(model.reuse, model.target, range(600, 660), draft=model.draft)
    if known:
        serve(model.reuse, model.target, A[:known + 1], draft=model.draft)
    serve(model.reuse, model.target, A)
    request = Request(model.reuse, model.target, 1, A, draft=model.draft)
    assert request.run.start == 24
    rows = [tuple(int(v) for v in row) for row in model.draft.rows(1, 0, 23)]
    held = max(0, known - 1)
    assert [at for _value, at in rows[:held]] == list(range(held)) and rows[held:] == [(0, 0)] * (23 - held)
    assert bool(request.rows_from(request.hidden.row(23))[0]) == (known == 24)
    while request.at < len(A):
        request.step()
    request.end()
    serve(model.reuse, model.target, A[:17], draft=model.draft)
    model.reuse.clear()
    assert not model.draft.kv_store.used_pages


@pytest.mark.parametrize(("prompt", "widest", "calls"), [
    (18, 8, [8, 8, 2]),
    (18, 16, [8, 8, 2]),  # The next prompt may differ before position 16.
    (34, 32, [24, 8, 2]),
    (54, 16, [16, 16, 8, 8, 6]),
    (6, 16, [6]),
])
def test_where_the_calls_of_a_prompt_end(model, prompt, widest, calls):
    request, ends = Request(model.reuse, model.target, 0, range(prompt)), [0]
    while ends[-1] < prompt:
        request.step(widest)
        ends.append(request.at)
    assert [end - start for start, end in zip(ends, ends[1:])] == calls
    request.end()
    assert [entry.tokens for entry in model.reuse._store] == [end for end in ends[1:] if end % STEP == 0]


def test_a_pool_that_was_built_again_shares_nothing(model):
    assert [serve(model.reuse, model.target, A, draft=model.draft)[1] for _ in range(2)] == [0, 24]
    again = Head(model.runtime, 64, 64)
    request = Request(model.reuse, model.target, 0, A, draft=again)
    assert request.run.start == 24 and not any(row.any() for row in again.rows(0, 0, 23))
    request.end()
    other = Target(model.runtime)
    assert serve(model.reuse, other, A) == (cold(A), 0)
    assert serve(model.reuse, other, A) == (cold(A), 24)


def test_a_drafter_that_has_fallen_behind_is_not_stored(model):
    """Its last page is there, but not all rows of it."""
    request, before = Request(model.reuse, model.target, 0, A, draft=model.draft), model.held()
    request.target.forward(0, A[:STEP], 0, request.rows_from(request.hidden.write(0, STEP)))
    request.draft.read(0, range(STEP - 2), 0)
    with pytest.raises(RuntimeError, match="holds 6 tokens of a prefix of 7"):
        request.run.done(STEP)
    request.end()
    assert not len(model.reuse) and model.held() == before


def test_images_name_a_prompt(model):
    tags = lambda value: [0] * 5 + [value] * 6 + [0] * (len(A) - 11)
    seen = [serve(model.reuse, model.target, A, tags=t)[1] for t in (tags(7), tags(7), tags(8), None)]
    assert seen == [0, 24, 0, 0]


def together(*requests, most=4):
    """Steps of all requests in turn, as the scheduler runs them."""
    while waiting := [request for request in requests if request.at < len(request.ids)]:
        for request in waiting:
            request.step(most)


@pytest.mark.parametrize("victim", [0, 1])
@pytest.mark.parametrize("drafts", [False, True])
@pytest.mark.parametrize("steps", [0, 1, 2])
def test_overlapping_prompts_run_together_while_one_ends_and_pages_run_short(model, drafts, victim, steps):
    """Both go on from stored prompts with a common beginning. One is cancelled, and its slot and pages are used again."""
    target = Target(model.runtime, pool_pages=27)
    draft = Head(model.runtime, 64, 27) if drafts else None
    for ids in (A, B):
        serve(model.reuse, target, ids, draft=draft)
    stored = {entry.key for entry in model.reuse._store}
    running = [Request(model.reuse, target, slot, ids[:24] + tuple(range(400 + 100 * slot, 418 + 100 * slot)), draft=draft)
               for slot, ids in enumerate((A, B))]
    assert [request.at for request in running] == [24, 24] and len(stored) == 3
    page = target.kv_store.block_table(0)[0]
    assert page == target.kv_store.block_table(1)[0] and target.kv_store.refcount(page) == 2 + 3
    for _ in range(steps):
        for request in running:
            request.step(4)
    running[victim].end()
    # The survivor and the third prompt need 26 of the 27 pages, so stored prompts have to go.
    survivor, third = running[1 - victim], Request(model.reuse, target, victim, range(600, 660), draft=draft)
    together(survivor, third)
    assert stored - {entry.key for entry in model.reuse._store}
    assert survivor.logits == cold(survivor.ids, drafts=drafts) and third.logits == cold(third.ids, drafts=drafts)
    for request in (survivor, third):
        request.end()
    assert not any(entry.leases for entry in model.reuse._store)
    model.reuse.close()
    assert not target.kv_store.used_pages and (draft is None or not draft.kv_store.used_pages)


@pytest.mark.parametrize("first", [0, 1])
def test_a_writer_may_keep_a_page_that_no_stored_prompt_shares_any_more(model, first):
    """L-R9. The drafter is one token behind, so a stored prompt shares its half full last page with the request."""
    draft = Head(model.runtime, 16, 4)
    prompts = [tuple(range(100 * n, 100 * n + 9)) for n in (1, 2)]
    running = [Request(model.reuse, model.target, slot, ids, draft=draft) for slot, ids in enumerate(prompts)]
    for request in running:
        request.step()  # Up to 8, where it is stored. The four pages are in use, and each has two owners.
    assert not draft.kv_store.free_page_count and [draft.kv_store.refcount(page) for page in range(4)] == [2] * 4
    assert running[first].step() and running[first].logits == cold(prompts[first], drafts=True)
    # Dropping its own stored prompt makes the page writable, although it frees none. The other prompt stays.
    assert [lengths(model.reuse, model.target, ids) for ids in prompts] == [[8 * (n != first)][: n != first] for n in (0, 1)]
    assert running[1 - first].step() and running[1 - first].logits == cold(prompts[1 - first], drafts=True)
    for request in running:
        request.end()
    model.reuse.clear()
    assert not draft.kv_store.used_pages


def lengths(reuse, target, ids):
    """Where the stored beginnings of a prompt end."""
    names = prefix_keys(ids, range(STEP, len(ids) + 1, STEP), None, SessionState(NemochonkSlot(target, step=STEP)).scope)
    return sorted(entry.tokens for entry in reuse._store if entry.key == names.get(entry.tokens))


def test_a_long_conversation_does_not_drop_what_all_prompts_start_with(model):
    stored = lambda ids: lengths(model.reuse, model.target, ids)
    system = tuple(range(16))
    short, long = system + tuple(range(100, 109)), system + tuple(range(200, 244))
    for ids in (short, long):
        Request(model.reuse, model.target, 0, ids).finish(most=8).end()  # Every step ends where a state can be stored.
    assert stored(short) == [8, 16, 24] and stored(long) == [8, 16, 24, 32, 40, 48, 56]
    model.reuse._store.budget = 5 * (model.reuse.nbytes // len(model.reuse))
    serve(model.reuse, model.target, long + tuple(range(300, 304)))  # 64 tokens: stored at 64, after 56 is restored.
    # Of the long one, its latest turns stay. The least recently used would have been the common beginning.
    assert stored(short) == [8, 16, 24] and stored(long + tuple(range(300, 304))) == [8, 16, 56, 64]


def test_a_pool_without_pages_takes_a_state_that_frees_some(model):
    """An earlier turn shares all its pages with the later one. Dropping it would cost a restore and free nothing."""
    target = Target(model.runtime, pool_pages=16)
    stored = lambda ids: lengths(model.reuse, target, ids)
    old, new = tuple(range(100, 126)), tuple(range(200, 226))
    for ids in (old, new):
        serve(model.reuse, target, ids)
    assert target.kv_store.used_pages == 12
    third = Request(model.reuse, target, 0, range(300, 330))  # Needs 8 pages, and 4 are free.
    third.finish()
    assert stored(new) == [16, 24] and not stored(old)
    third.end()


P = tuple(range(100, 109))  # Stored once, at 8.


def attempt(model):
    request = Request(model.reuse, model.target, 0, P, draft=model.draft)
    try:
        return request.finish()
    finally:
        request.end()


def refuse(*args):
    raise RuntimeError("no page")


STEPS = {
    "recurrent state": lambda m, e: m.runtime.fail.update(malloc=(0, e)),
    "hidden row": lambda m, e: m.runtime.fail.update(malloc=(1, e)),
    "first copy": lambda m, e: m.runtime.fail.update(copy=(0, e)),
    "last copy": lambda m, e: m.runtime.fail.update(copy=(2, e)),
    "target pages": lambda m, e: setattr(m.target.kv_store, "retain_prefix", refuse),
    "draft pages": lambda m, e: setattr(m.draft.kv_store, "retain_prefix", refuse),
}


@pytest.mark.parametrize("step", STEPS)
def test_a_failed_save_gives_everything_back(model, step):
    before = model.held()
    STEPS[step](model, HipError(719, "launch failure"))
    with pytest.raises((HipError, RuntimeError)):
        attempt(model)
    assert model.held() == before and not len(model.reuse)
    model.runtime.fail.clear()
    for head in (model.target, model.draft):
        head.kv_store.__dict__.pop("retain_prefix", None)
    assert attempt(model).run.start == 0 and attempt(model).run.start == 8
    model.reuse.clear()
    assert model.held() == before


@pytest.mark.parametrize("step", ["recurrent state", "hidden row"])
def test_without_memory_the_prompt_is_not_stored(model, step):
    before = model.held()
    STEPS[step](model, HipError(2, "out of memory"))
    assert attempt(model).logits == cold(P, drafts=True)
    # Without the hidden row, only the draft head lacks something.
    assert [entry.tokens for entry in model.reuse._store] == ([] if step == "recurrent state" else [8])
    model.reuse.clear()
    assert model.held() == before


def test_a_release_continues_with_the_parts_that_are_left(model):
    before = model.held()
    attempt(model)
    model.runtime.fail["free"] = (1, OSError("busy"))
    with pytest.raises(OSError):
        model.reuse.clear()
    # The pages and one block are gone. The other block is still held and counted, and no prompt can use it.
    assert model.held()[2:] == before[2:] and model.held()[0] == before[0] + 1 and model.reuse.nbytes
    model.runtime.fail.clear()
    assert attempt(model).run.start == 0
    model.reuse.clear()
    assert model.held() == before


@pytest.mark.parametrize("fault_at", [0, 1])
def test_a_part_whose_release_faults_is_not_released_again(model, fault_at):
    before, calls, free = model.held(), [], HostMemory.free
    attempt(model)

    def release(ptr):
        calls.append(ptr)
        if len(calls) == fault_at + 1:
            raise HipError(719, "launch failure")
        free(model.runtime, ptr)

    model.runtime.free = release
    with pytest.raises(HipError):
        model.reuse.clear()
    model.reuse.clear()
    # The other parts are released, the pages too. The entry still counts, because its memory may still be in use.
    assert len(calls) == len(set(calls)) == 2 and len(model.runtime.live) == before[0] + 1
    assert model.held()[2:] == before[2:] and model.reuse.nbytes


def device_table(pool, slot):
    address = ctypes.cast(pool._block_table_ptrs[slot], ctypes.POINTER(ctypes.c_int32))
    return tuple(np.ctypeslib.as_array(address, (pool.max_pages_per_slot,)))


@pytest.mark.parametrize("call", [("copy", 0), ("copy", 1), ("upload", 0)])
@pytest.mark.parametrize("fault", [False, True])
def test_a_failed_copy_of_a_page_leaves_the_writer_with_the_old_one(call, fault):
    """L-R10."""
    runtime = HostMemory()
    head = Head(runtime, 16, 4)
    pool = head.kv_store
    head.read(0, range(6), 0)
    stored, before = pool.retain_prefix(0, 6), pool.block_table(0)
    rows = [tuple(row) for row in head.rows(0, 0, 6)]
    runtime.fail[call[0]] = (call[1], HipError(719, "launch failure") if fault else RuntimeError("copy failed"))
    with pytest.raises((HipError, RuntimeError)):
        pool.prepare_write(0, 6, 2)
    runtime.fail.clear()
    # After a fault nobody knows whether the device still writes to the new page. It stays in use.
    assert pool.block_table(0) == before and pool.used_pages == (3 if fault else 2)
    assert [pool.refcount(page) for page in stored] == [2, 2]
    if not fault:
        head.read(0, (6, 7), 6)
        assert device_table(pool, 0) == pool.block_table(0) != before
        assert [tuple(row) for row in head.rows(0, 0, 6)] == rows and pool.used_pages == 3
    pool.reset_slot(0)
    pool.release_pages(stored)
    assert pool.used_pages == fault and pool._refcounts.count(1) == fault


def test_the_device_gets_a_page_table_that_an_error_kept_from_it():
    runtime = HostMemory()
    pool = Head(runtime, 16, 4).kv_store
    pool.prepare_write(1, 0, 8)
    with pytest.raises(MemoryError):
        pool.prepare_write(0, 0, 12)  # Two pages are left, and it needs three.
    pool.prepare_write(0, 0, 8)
    assert device_table(pool, 0) == pool.block_table(0) and -1 not in pool.block_table(0)[:2]
    runtime.fail["upload"] = (0, RuntimeError("busy"))
    with pytest.raises(RuntimeError):
        pool.reset_slot(0)
    runtime.fail.clear()
    assert pool.used_pages == 2 and not pool._live_counts[0]
    pool.prepare_write(2, 0, 4)
    pool.prepare_write(0, 0, 4)
    assert device_table(pool, 0) == pool.block_table(0) and pool.block_table(0)[0] != pool.block_table(2)[0]


def test_pages_are_given_up_together_or_not_at_all(model):
    pool = model.target.kv_store
    pool.ensure_pages(0, 8)
    pool.set_live_count(0, 8)
    pages = pool.retain_prefix(0, 8)
    pool.reset_slot(0)
    with pytest.raises(RuntimeError, match="unreferenced"):
        pool.release_pages((*pages, 9))
    assert [pool.refcount(page) for page in pages] == [1, 1]
    pool.release_pages(pages)
    assert not pool.used_pages


@pytest.mark.parametrize("resident", [False, True])
def test_turning_the_cache_off_waits_for_the_running_step(model, resident):
    owner = generator = object.__new__(NemochonkGenerator)
    generator._lock = threading.RLock()
    generator._reuse = model.reuse = PromptReuse(64, lock=generator._lock)
    attempt(model)
    if resident:
        owner = object.__new__(NemochonkResidentModelRunner)
        owner.generator = generator
    config = SimpleNamespace(prefix_cache="off", max_prefill_chunk_tokens=512)
    other = threading.Thread(target=owner.configure_engine_loop, args=(config,))
    with generator._lock:
        other.start()
        other.join(0.05)
        assert other.is_alive() and len(model.reuse) == 1 and generator.prefix_cache_mode == "radix"
    other.join(5)
    assert not len(model.reuse) and generator.prefix_cache_mode == "off" and not model.target.kv_store.used_pages


def test_resident_steps_hold_the_model():
    held = []

    class Lock:
        def __enter__(self):
            held.append(True)

        def __exit__(self, *error):
            held.append(False)

    runner = object.__new__(NemochonkResidentModelRunner)
    runner.generator = SimpleNamespace(_lock=Lock())
    for step in (runner.prefill_batch, runner.decode_batch):
        with pytest.raises(ValueError, match="commit=True"):
            step(None, commit=False)
        assert held[-2:] == [True, False]


@pytest.mark.parametrize("cache, slots, contexts", [("radix", 1, 4), ("radix", 8, 8), ("off", 1, 1), ("off", 8, 8)])
def test_the_page_pool_has_room_for_stored_prefixes(monkeypatch, cache, slots, contexts):
    """A pool of one context drops a conversation's prefix as soon as another of similar length runs."""
    built = {}

    def device(spec, weights, **options):
        built.update(options)

    monkeypatch.setattr(nemochonk, "NemochonkDeviceRunner", device)
    runner = object.__new__(NemochonkResidentModelRunner)
    runner.generator = SimpleNamespace(_lock=threading.RLock(), _closed=False, _ensure_weights=lambda: None, spec=None,
                                       context_length=32, prefix_cache_mode=cache, execution_profile=None)
    runner.capacity, runner._prepared, runner._closed = slots, False, False
    runner.prepare()
    assert max(built["state_slots"], built["kv_pool_contexts"] or 0) == contexts
    assert built["kv_pool_bytes"] == nemochonk._KV_POOL_BYTES
