"""Who owns the parts of a NemoChonk prefix when a step fails, on host memory."""
from __future__ import annotations

import ctypes
import threading
from types import SimpleNamespace

import pytest

from hipengine.core.dtype import DType
from hipengine.core.hip import HipError
from hipengine.generation import nemochonk
from hipengine.generation.nemochonk import NemochonkGenerator, NemochonkResidentModelRunner
from hipengine.kvcache.prefix_store import PrefixStore
from hipengine.runtime.nemochonk_device import (
    DeviceAllocator,
    NemochonkDeviceError,
    NemochonkDeviceRunner,
    _NemochonkPagedKVStore,
)

PROMPT = tuple(range(100, 108))


class HostMemory:
    """Device calls over host buffers. ``fail`` names a call, how often it still works, and its error."""

    def __init__(self):
        self.live, self.fail = {}, {}

    def _call(self, name):
        if name in self.fail:
            left, error = self.fail[name]
            if not left:
                raise error
            self.fail[name] = (left - 1, error)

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
        ctypes.memmove(dst, src, size)

    def memcpy_async(self, dst, src, size, kind, stream):
        self._call("copy")
        ctypes.memmove(dst, src, size)


@pytest.fixture
def model():
    """A target and a draft head, each with KV pages for one slot, and a prompt of two pages read into both."""
    runtime = HostMemory()
    runner = object.__new__(NemochonkDeviceRunner)
    runner.runtime, runner.allocator = runtime, DeviceAllocator(runtime)
    runner.spec, runner.context_length, runner.position = SimpleNamespace(hidden_size=4), 32, 0
    runner._prefixes = PrefixStore(runner._release_prefix_entry, 1 << 20)

    def pages():
        glue = SimpleNamespace(set_live_count=lambda spans, value: None)
        return _NemochonkPagedKVStore(runner.allocator, runtime, context_length=32, page_size=4, max_pages_per_slot=8,
                                      num_slots=1, pool_pages=8, storage_dtype=DType.BF16, glue=glue)

    runner.kv_store = pages()
    draft = SimpleNamespace(kv_store=pages())
    draft.retain_prefix_pages = draft.kv_store.retain_prefix
    draft.release_prefix_pages = draft.kv_store.release_pages
    runner.kv_store.ensure_pages(0, 8)
    draft.kv_store.ensure_pages(0, 8)
    state = [(runner.allocator.alloc(size), size) for size in (16, 24)]
    runner._state_entries_for_slot = lambda slot: state
    hidden = runner.allocator.alloc(8 * 4 * 2)

    def save():
        return runner.save_prefix_tokens(PROMPT, 8, hidden_prefix_ptr=hidden, mtp_runner=draft, mtp_position=7)

    def held():
        return (len(runtime.live), runner.allocator.total_bytes, runner._prefixes.nbytes,
                tuple(runner.kv_store._refcounts), tuple(draft.kv_store._refcounts))

    return SimpleNamespace(runtime=runtime, runner=runner, draft=draft, save=save, held=held)


def refuse(*args):
    raise RuntimeError("no page")


STEPS = {
    "first state": lambda m, e: m.runtime.fail.update(malloc=(0, e)),
    "second state": lambda m, e: m.runtime.fail.update(malloc=(1, e)),
    "hidden rows": lambda m, e: m.runtime.fail.update(malloc=(2, e)),
    "first copy": lambda m, e: m.runtime.fail.update(copy=(0, e)),
    "last copy": lambda m, e: m.runtime.fail.update(copy=(2, e)),
    "target pages": lambda m, e: setattr(m.runner.kv_store, "retain_prefix", refuse),
    "draft pages": lambda m, e: setattr(m.draft, "retain_prefix_pages", refuse),
}


@pytest.mark.parametrize("step", STEPS)
def test_a_failed_save_gives_everything_back(model, step):
    before = model.held()
    STEPS[step](model, HipError(719, "launch failure"))
    with pytest.raises((HipError, NemochonkDeviceError, RuntimeError)):
        model.save()
    assert model.held() == before and not len(model.runner._prefixes)
    model.runtime.fail.clear()
    model.runner.kv_store.__dict__.pop("retain_prefix", None)
    model.draft.retain_prefix_pages = model.draft.kv_store.retain_prefix
    entry = model.save()
    assert model.runner.match_prefix_entry(PROMPT + (1,), require_mtp=True) is entry
    model.runner.clear_prefixes()
    assert model.held() == before


@pytest.mark.parametrize("step", ["first state", "second state", "hidden rows"])
def test_without_memory_the_prompt_is_not_stored(model, step):
    before = model.held()
    STEPS[step](model, HipError(2, "out of memory"))
    assert model.save() is None
    assert model.held() == before


def test_a_release_continues_with_the_parts_that_are_left(model):
    before = model.held()
    entry = model.save()
    model.runtime.fail["free"] = (1, OSError("busy"))
    with pytest.raises(OSError):
        model.runner.clear_prefixes()
    # The pages and one copy are gone. The other copies are still held and counted, and no prompt can use them.
    assert model.held()[3:] == before[3:] and model.held()[0] == before[0] + 2 and model.held()[2] > 0
    assert model.runner.match_prefix_entry(PROMPT + (1,)) is None and not model.runner.restore_prefix_entry(entry)
    model.runtime.fail.clear()
    model.runner.clear_prefixes()
    assert model.held() == before


@pytest.mark.parametrize("fault_at", [0, 1, 2])
def test_a_part_whose_release_faults_is_not_released_again(model, fault_at):
    before, calls, free = model.held(), [], model.runtime.free
    model.save()
    copies = before[0]

    def release(ptr):
        calls.append(ptr)
        if len(calls) != fault_at + 1:
            free(ptr)
        else:
            raise HipError(719, "launch failure")

    model.runtime.free = release
    with pytest.raises(HipError):
        model.runner.clear_prefixes()
    model.runner.clear_prefixes()
    # Every other part is released, the pages too. The entry still counts, because its memory may still be in use.
    assert len(calls) == len(set(calls)) == 3 and len(model.runtime.live) == copies + 1
    assert model.held()[3:] == before[3:] and model.held()[2] > 0


@pytest.mark.parametrize("resident", [False, True])
def test_turning_the_cache_off_waits_for_the_running_step(resident):
    generator = object.__new__(NemochonkGenerator)
    generator._lock, generator._prefix_cache_mode = threading.RLock(), "radix"
    cleared, device = [], SimpleNamespace(clear_prefixes=lambda: cleared.append(1))
    generator._runner = None if resident else device
    owner = generator
    if resident:
        owner = object.__new__(NemochonkResidentModelRunner)
        owner.generator, owner._device_runner = generator, device
    config = SimpleNamespace(prefix_cache="off", max_prefill_chunk_tokens=512)
    other = threading.Thread(target=owner.configure_engine_loop, args=(config,))
    with generator._lock:
        other.start()
        other.join(0.05)
        assert other.is_alive() and not cleared and generator._prefix_cache_mode == "radix"
    other.join(5)
    assert cleared and generator._prefix_cache_mode == "off"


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
                                       context_length=32, _prefix_cache_mode=cache)
    runner.capacity, runner._prepared, runner._closed = slots, False, False
    runner.prepare()
    assert max(built["state_slots"], built["kv_pool_contexts"] or 0) == contexts
    assert built["kv_pool_bytes"] == nemochonk._KV_POOL_BYTES
