"""Everything that is taken for a stored prompt has one owner until it is given back, whatever fails."""
from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.failure import is_device_fault
from hipengine.core.hip import HipError
from hipengine.kvcache.host_parking import HostParkingArena
from hipengine.kvcache.prefix_store import PrefixStore
from hipengine.kvcache.prompt_parts import CopiedArrays, SharedPages, StoredState
from hipengine.kvcache.prompt_reuse import PromptReuse
from tests.support.failures import fault, shortage
from tests.test_unit_prompt_reuse import STEP, OneStepWindow, Paged, Pool


class Device:
    """Device and pinned host memory. The call with number ``at`` fails: it is refused, or done and then reported
    as a fault. Nobody may touch memory again whose release has faulted."""

    def __init__(self):
        self.live, self.hosted, self.unsure = {}, {}, {}
        self.calls, self.at, self.kind = [], None, None

    def mem_get_info(self):
        return 1 << 20, 1 << 20

    def _call(self, name, do, ptr=None):
        assert ptr not in self.unsure, f"{name} of memory that may belong to somebody else"
        self.calls.append(name)
        if len(self.calls) - 1 != self.at:
            return do()
        if self.kind == "refused":
            raise shortage() if "malloc" in name else OSError(f"{name} refused")
        if "free" in name:
            self.unsure[ptr] = len(self.live[ptr]) if name == "free" else 0
            do()
        raise fault()

    def _new(self, where, size):
        owner = ctypes.create_string_buffer(b"\xff" * size, size)
        where[ctypes.addressof(owner)] = owner
        return ctypes.addressof(owner)

    def malloc(self, size):
        return self._call("malloc", lambda: self._new(self.live, size))

    def host_malloc(self, size):
        return self._call("host_malloc", lambda: self._new(self.hosted, size))

    def free(self, ptr):
        self._call("free", lambda: self.live.pop(ptr), ptr)

    def host_free(self, ptr):
        self._call("host_free", lambda: self.hosted.pop(ptr), ptr)

    def memcpy(self, dst, src, size, kind):
        self._call("memcpy", lambda: ctypes.memmove(dst, src, size), src)

    def memset(self, ptr, value, size):
        ctypes.memset(ptr, value, size)

    def used(self):
        return sum(map(len, self.live.values()))


class Chunked(OneStepWindow):
    """Global rows, a sliding window and a running sum. It reads several steps in one call."""

    captures = None

    def __init__(self, memory):
        super().__init__(memory)
        self.sum = np.zeros(2, np.float32)

    def other_state(self):
        return [CopiedArrays(self.runtime, "sum", lambda end: [(self.sum.ctypes.data, self.sum.nbytes)])]

    def step(self, tokens, tags):
        for token in tokens:
            self.sum[:] = self.sum * .5 + token
        return super().step(tokens, tags) + self.sum.sum()

    def resume(self, tokens, tags):
        super().resume(tokens, tags)
        if not len(tokens):
            self.sum[:] = 0


class Windows(OneStepWindow):
    captures = None


def read(reuse, model, ids, chunk, stop=None):
    """Prefill as Hy4 does. ``stop`` ends it inside a chunk, as a cancelled request does."""
    tags = np.zeros(len(ids), np.uint64)
    with reuse.prompt(model, ids) as run:
        at, logits = run.start, None
        while at < len(ids):
            end = min(at + chunk * STEP, len(ids))
            with run.reading(at, end):
                for step in range(at, end, STEP):
                    if stop is not None and step >= stop:
                        raise TimeoutError("cancelled")
                    upto = min(step + STEP, end)
                    logits = model.step(ids[step:upto], tags[step:upto])
                    if model.captures is not None and upto % STEP == 0:
                        model.captures(model.kv_rows()[1].ptr, upto)
            at = end
    return logits


A, B = list(range(41)), [*range(22), *range(60, 79)]
WORK = [(Windows, A, 5, None), (Windows, B, 5, None), (Windows, A, 3, 30), (Chunked, B, 1, None),
        (Windows, A[:30], 5, None), (Chunked, A, 1, None), (Windows, B, 5, 12), (Windows, [9] + A, 5, None), (Windows, A, 5, None)]


def work(device, limit=900):
    """The mixed work above in little room, with the host as the way out. Yields the store after each prompt."""
    reuse = PromptReuse(48, limit=limit, available=lambda: limit, host_limit=2 * 4096)
    device.reuse = reuse
    for kind, ids, chunk, stop in WORK:
        cold = None if stop else read(PromptReuse(48, limit=0), kind(Quiet()), ids, 1)
        try:
            got = read(reuse, kind(device), ids, chunk, stop)
            assert got == cold
        except AssertionError:
            raise
        except Exception as error:
            if is_device_fault(error):
                return
        yield reuse


class Quiet(Device):
    """For a cold run, whose calls nobody counts."""

    def malloc(self, size):
        raise shortage()


def _settle(device, reuse):
    """Give everything back, as a server does that tries again after a failure."""
    for _ in range(2):
        try:
            reuse.close()
        except Exception:
            pass


def _calls():
    device = Device()
    for reuse in work(device):
        assert reuse.nbytes == device.used() <= reuse.budget
    counts = reuse.counts
    assert counts["host_moves"] and counts["evictions"] and counts["hits"]  # It does go through all of them.
    _settle(device, reuse)
    assert not device.live and not device.hosted
    return device.calls


@pytest.mark.parametrize("kind", ["refused", "faulted"])
def test_nothing_is_lost_or_released_twice_whichever_call_fails(kind):
    calls = _calls()
    assert {"malloc", "free", "memcpy", "host_malloc", "host_free"} == set(calls) and len(calls) < 2000
    for at, name in enumerate(calls):
        device = Device()
        device.at, device.kind = at, kind
        for reuse in work(device):
            assert reuse.nbytes == device.used(), (at, name)
        reuse = device.reuse
        assert reuse.nbytes == device.used() + sum(device.unsure.values()), (at, name)
        _settle(device, reuse)
        assert not device.live and not device.hosted, (at, name)
        assert reuse.nbytes == sum(device.unsure.values()), (at, name)  # What may not be free still counts.
        assert not reuse._store.held() and not any(entry.leases for entry in reuse._store), (at, name)


class Pages(Pool):
    """A pool whose calls count like those of the device. A release that faults has been done."""

    def __init__(self, device, pages):
        super().__init__(pages, slots=1)
        self.device = device

    def retain_prefix(self, slot, end):
        return self.device._call("retain", lambda: Pool.retain_prefix(self, slot, end))

    def release_pages(self, pages):
        self.device._call("free_pages", lambda: Pool.release_pages(self, pages), object())

    def restore_prefix(self, slot, pages):
        return self.device._call("restore", lambda: Pool.restore_prefix(self, slot, pages))

    def blank(self, slot, start, end):
        self.device._call("blank", lambda: Pool.blank(self, slot, start, end))

    def check(self, reuse):
        """Each reference belongs to a stored state or to the slot."""
        refs = [0] * len(self.refs)
        for pages in [self.tables[0], *(thing for entry in reuse._store.held() for _, release, thing in entry.state._owned
                                        if release == self.release_pages)]:
            for page in pages:
                refs[page] += 1
        assert self.refs == refs


class Drafted(Paged):
    """Shared pages and a running sum, and for some requests a drafter with pages of its own."""

    def __init__(self, device, pool, drafter):
        super().__init__(device, pool)
        self.sum, self.drafter = np.zeros(2, np.float32), drafter

    def other_state(self):
        found = [CopiedArrays(self.runtime, "sum", lambda end: [(self.sum.ctypes.data, self.sum.nbytes)])]
        return found if self.drafter is None else [*found, SharedPages(self.drafter, 0, late=True)]

    def resume(self, tokens, tags):
        super().resume(tokens, tags)
        if not self.end:
            self.sum[:] = 0

    def read(self, tokens):
        for at, token in enumerate(tokens, self.end):
            self.sum[:] = self.sum * .5 + token
            if self.drafter is not None:
                self.drafter.row(0, at)[:] = token, at, 1
        return super().read(tokens) + self.sum.sum()


# Whether it drafts, the prompt, and where it is cancelled.
PAGED_WORK = [(False, A, None), (True, A, None), (True, B, 30), (True, A + A[:8], None), (False, B, None), (True, B, None),
              (False, [9] + A, 20), (True, [9] + A, None), (True, A, None)]


def paged_work(device, limit=64):
    """The same for shared pages. Yields the store after each prompt, when nobody but it holds any page."""
    target, drafts = device.pools = Pages(device, 44), Pages(device, 36)
    device.reuse = reuse = PromptReuse(48, limit=limit, available=lambda: limit)
    for drafting, ids, stop in PAGED_WORK:
        cold = Drafted(Quiet(), Pool(30), None).read(ids)
        try:
            for pool in device.pools:
                Pool.restore_prefix(pool, 0, ())  # The engine empties a slot before the next request, whatever happened.
            model = Drafted(device, target, drafts if drafting else None)
            with reuse.prompt(model, ids) as run:
                at = run.start
                while at < len(ids) and at != stop:
                    end = at + run.take(at, min(len(ids), stop or len(ids)) - at)
                    logits, at = model.read(ids[at:end]), end
                    run.done(at)
            assert stop or logits == cold
            if drafting:
                rows = np.concatenate([drafts.rows[page] for page in drafts.tables[0]])[:at]
                assert all(not row.any() or tuple(row) == (ids[n], n, 1) for n, row in enumerate(rows))
        except AssertionError:
            raise
        except Exception as error:
            if is_device_fault(error):
                return
        for pool in device.pools:
            Pool.restore_prefix(pool, 0, ())
        yield reuse


@pytest.mark.parametrize("kind", ["refused", "faulted"])
def test_the_same_for_shared_pages_with_a_drafter_that_may_be_behind(kind):
    device = Device()
    for reuse in paged_work(device):
        assert reuse.nbytes == device.used() <= reuse.budget
        for pool in device.pools:
            pool.check(reuse)
    counts, calls = reuse.counts, device.calls
    assert counts["evictions"] and counts["hits"] and len(calls) < 2000
    assert {"malloc", "free", "memcpy", "retain", "free_pages", "restore", "blank"} == set(calls)
    for at, name in enumerate(calls):
        device = Device()
        device.at, device.kind = at, kind
        for reuse in paged_work(device):
            assert reuse.nbytes == device.used(), (at, name)
            for pool in device.pools:
                pool.check(reuse)
        reuse = device.reuse
        for pool in device.pools:
            pool.check(reuse)
            Pool.restore_prefix(pool, 0, ())
        _settle(device, reuse)
        assert not device.live and not any(ref for pool in device.pools for ref in pool.refs), (at, name)
        assert reuse.nbytes == sum(device.unsure.values()) and not reuse._store.held(), (at, name)


def _store(device, budget):
    return PrefixStore(budget)


def _state(device, **sizes):
    """A stored state with a block for each part. ``rows`` are continued by later ones, everything else is private."""
    state = StoredState()
    for name, size in sizes.items():
        state._saving = name
        state.kept[name] = state.block(device, size)
        if name == "rows":
            state.links.add(name)
    return state


def _more(device, entry, name="sum", size=16):
    def save():
        entry.state._saving = name
        entry.state.kept[name] = entry.state.block(device, size)
        return True
    return save


def _bare_with_one_child(budget=64):
    """``first`` has given up its private part, and only ``second`` still needs its rows."""
    device = Device()
    store = _store(device, budget)
    first = store.add(b"1", 1, 32, lambda: _state(device, rows=16, sum=16))
    second = store.add(b"2", 2, 32, lambda: _state(device, rows=16, sum=16), parent=first)
    store._drop(first)
    assert first.bare and store.nbytes == device.used() == 48
    return device, store, first, second


def test_completing_a_state_does_not_drop_it_with_its_last_child():
    """P3-R1. The room for the missing part comes from the only entry that kept this one."""
    device, store, first, second = _bare_with_one_child()
    assert store.extend(first, 32, _more(device, first, size=32))
    assert store.peek(b"1") is first and not first.bare and store.peek(b"2") is None
    assert store.nbytes == device.used() == 48
    store.clear()
    assert not device.live and not store.nbytes


def test_a_state_that_could_not_be_completed_leaves_when_nothing_continues_it():
    device, store, first, second = _bare_with_one_child()
    assert not store.extend(first, 32, lambda: False)  # Its child is gone by now.
    assert not len(store) and not device.live and not store.nbytes


def test_a_new_branch_does_not_drop_the_state_that_it_continues():
    """The same for a prompt that parts from a stored one where that has only its rows left."""
    device, store, first, second = _bare_with_one_child()
    third = store.add(b"3", 2, 48, lambda: _state(device, rows=16, sum=32), parent=first)
    assert third.chain() == [first, third] and list(store) == [first, third] and first.children == 1
    assert store.nbytes == device.used() == 64
    store.remove(third)
    assert not device.live and not store.nbytes


def test_rows_for_a_drafter_do_not_make_a_state_complete():
    device, store, first, second = _bare_with_one_child(budget=128)

    def save():
        first.state.links.add("drafter")
        return _more(device, first, "drafter")()

    assert store.extend(first, 16, save) and first.bare  # Nothing can go on from it yet.
    store.remove(second)
    assert not device.live


def _reading(device, end=20):
    """A prompt whose windows at 4, 8, 12 and 16 are copied during one call."""
    reuse, model = PromptReuse(48), Windows(device)
    run = reuse.begin(model, A)
    return reuse, model, run, run.reading(0, end)


@pytest.mark.parametrize("kind", ["refused", "faulted"])
def test_windows_of_a_cancelled_read_have_an_owner_until_they_are_free(kind):
    """MERGE-R3. One of four cannot be released."""
    device = Device()
    reuse, model, run, reading = _reading(device)
    with pytest.raises((OSError, HipError)) as caught:
        with reading:
            assert len(device.live) == 4
            model.step(A[:12], np.zeros(12, np.uint64))
            device.at, device.kind = len(device.calls) + 1, kind
            raise TimeoutError("cancelled")
    size = 4 * 12  # One step of the ring.
    assert isinstance(caught.value.__context__, TimeoutError) and is_device_fault(caught.value) == (kind == "faulted")
    assert len(device.live) == (1 if kind == "refused" else 0) and reuse.nbytes == size and not len(reuse)
    run.close()
    reuse.close()
    assert not device.live and reuse.nbytes == (0 if kind == "refused" else size)
    assert device.calls.count("free") == (5 if kind == "refused" else 4)


@pytest.mark.parametrize("copies", [0, 2, 9])
def test_a_window_that_cannot_be_copied_ends_the_read_and_leaves_nothing(copies):
    device = Device()
    reuse = PromptReuse(48)
    device.at, device.kind = 4 + copies, "refused"  # After the four allocations.
    with pytest.raises(OSError, match="memcpy refused"):
        read(reuse, Windows(device), A, 5)
    assert reuse.nbytes == device.used()
    reuse.close()
    assert not device.live


def test_a_read_goes_on_with_the_windows_that_found_memory():
    device = Device()
    reuse, cold = PromptReuse(48), read(PromptReuse(48, limit=0), Windows(Quiet()), A, 1)
    device.at, device.kind = 2, "refused"
    assert read(reuse, Windows(device), A, 5) == cold
    assert reuse.nbytes == device.used()
    for length, start in ((9, 8), (17, 8), (41, 40)):  # Not from 12 or 16, whose windows found none.
        with reuse.prompt(Windows(device), A[:length]) as run:
            assert run.start == start
    reuse.close()
    assert not device.live


def test_only_a_window_that_the_session_has_handed_over_is_stored():
    """A session that reads several steps at once and never calls ``captures`` cannot store what its ring dropped."""
    device = Device()
    reuse, model = PromptReuse(48), Windows(device)
    with reuse.prompt(model, A) as run:
        with run.reading(0, 40):
            model.step(A[:40], np.zeros(40, np.uint64))
    assert reuse.nbytes == device.used()
    with reuse.prompt(Windows(device), A[:17]) as run:
        assert run.start == 0
    with reuse.prompt(Windows(device), A) as run:
        assert run.start == 40


@pytest.mark.parametrize("kind", ["refused", "faulted"])
def test_what_moves_to_the_host_is_read_there_and_released_once_on_the_device(kind):
    """P3-R2. The copy is complete when the release of the device memory fails."""
    device = Device()
    arena, store = HostParkingArena(device, capacity_bytes=1 << 16), _store(device, 64)
    store.to_host, store.host_budget = lambda state: state.move(arena), 1 << 16
    entry = store.add(b"1", 1, 48, lambda: _state(device, sum=48))
    device.at, device.kind = len(device.calls) + 2, kind  # After the host memory and the copy.
    with pytest.raises((OSError, HipError)):
        store.evict()
    assert store.nbytes == store.hosted == 48 and entry.state.kept["sum"].extent is not None
    assert store.evict() and store.nbytes == (0 if kind == "refused" else 48)
    store.clear()
    arena.close()
    assert not device.live and not device.hosted and store.nbytes == (0 if kind == "refused" else 48)
    assert device.calls.count("free") == (2 if kind == "refused" else 1)


@pytest.mark.parametrize("kind", ["refused", "faulted"])
def test_a_host_slab_is_the_arenas_until_the_runtime_has_it_back(kind):
    device = Device()
    arena = HostParkingArena(device, capacity_bytes=1 << 16, slab_bytes=4096)
    arena.allocate(100)
    arena.allocate(100)
    device.at, device.kind = len(device.calls), kind
    with pytest.raises((OSError, HipError)):
        arena.close()
    assert len(device.hosted) == (1 if kind == "refused" else 0) and arena.committed_bytes == 4096
    arena.close()
    assert not device.hosted and arena.committed_bytes == (0 if kind == "refused" else 4096)
    assert device.calls.count("host_free") == (3 if kind == "refused" else 2)
