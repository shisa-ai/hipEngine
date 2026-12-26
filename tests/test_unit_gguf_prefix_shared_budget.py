"""Retained prefix budget prices target/provider owner unions, not view sums."""
from types import SimpleNamespace

import pytest

from hipengine.core.failure import is_device_fault
from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.speculative.prefix_checkpoint import PrefixCheckpointStore
from tests.support.failures import FAULTS


def test_dms_target_host_cache_reduces_provider_host_allowance():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_state_snapshots = {}
    runner._dms_prefix_cache = SimpleNamespace(nbytes=30)
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((1,), (11,), SimpleNamespace(nbytes=0, host_nbytes=30))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    runner._trim_prefix_snapshots()
    assert store.host_nbytes == 0
    assert runner._dms_prefix_cache.nbytes == 30


def test_retained_union_prices_legacy_provider_payload():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_state_snapshots = {(1,): SimpleNamespace(
        snapshot=SimpleNamespace(nbytes=10), retained=True, prompt_boundary=True)}
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((1,), (11,), SimpleNamespace(nbytes=30))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    assert runner._retained_prefix_device_bytes(((1,),)) == 40
    assert runner._retained_prefix_device_bytes(((1,),), all_provider=True) == 40


def test_unpaired_provider_owners_consume_shared_idle_allowance():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    calls = []
    pool = SimpleNamespace(trim_idle=lambda limit: calls.append(limit))
    runner._prefix_state_snapshots = {(1,): SimpleNamespace(
        snapshot=SimpleNamespace(nbytes=10, arena_pool=pool), retained=True, prompt_boundary=True)}
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((2,), (11,), SimpleNamespace(device_allocations=((4096, 30),)))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    runner._prefix_state_reserved_bytes = (60, 30)
    runner._trim_prefix_snapshots()
    assert calls == [10]


def test_unpaired_provider_overflow_is_evicted_without_target_loss():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_state_snapshots = {(1,): SimpleNamespace(
        snapshot=SimpleNamespace(nbytes=10), retained=True, prompt_boundary=True)}
    released = []
    store = PrefixCheckpointStore(capacity=4, release=released.append)
    payload = SimpleNamespace(nbytes=60)
    store.put((2,), (11,), payload)
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    runner._trim_prefix_snapshots()
    assert released == [payload]
    assert (1,) in runner._prefix_state_snapshots


def test_owner_trim_bounds_provider_host_storage_without_dropping_target():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_state_snapshots = {(1,): SimpleNamespace(
        snapshot=SimpleNamespace(nbytes=10), retained=True, prompt_boundary=True)}
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((1,), (10,), SimpleNamespace(nbytes=0, host_nbytes=100))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    runner._trim_prefix_snapshots()
    assert store.host_nbytes == 0
    assert (1,) in runner._prefix_state_snapshots


def test_prefix_observability_separates_host_and_device_checkpoint_bytes():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_cache = None
    runner._kv_pool = None
    runner._prefix_state_snapshots = {}
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((1,), (10,), SimpleNamespace(nbytes=64, host_nbytes=1000))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    result = runner._prefix_cache_observability()
    assert result["provider_checkpoint_device_bytes"] == 64
    assert result["provider_checkpoint_host_bytes"] == 1000
    assert result["retained_checkpoint_owner_device_bytes"] == 0


def test_trim_prices_idle_pool_against_remaining_byte_budget():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    calls = []
    pool = SimpleNamespace(trim_idle=lambda limit: calls.append(limit))
    snapshot = SimpleNamespace(nbytes=30, arena_pool=pool)
    runner._prefix_state_snapshots = {(1,): SimpleNamespace(snapshot=snapshot, retained=True, prompt_boundary=True)}
    runner._mtp2_adapter = None
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    runner._prefix_state_reserved_bytes = (60, 30)
    runner._available = []
    runner._rows = {}
    runner._trim_prefix_snapshots()
    assert calls == [20]


def test_trim_evicts_provider_bytes_with_target_boundary():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    runner._prefix_state_snapshots = {
        (1,): SimpleNamespace(snapshot=SimpleNamespace(nbytes=10), retained=True, prompt_boundary=True),
        (2,): SimpleNamespace(snapshot=SimpleNamespace(nbytes=10), retained=True, prompt_boundary=True),
    }
    released = []
    store = PrefixCheckpointStore(capacity=4, release=lambda p: released.append(p))
    payload = SimpleNamespace(device_allocations=((4096, 100),))
    store.put((1,), (10,), payload)
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    runner._kv_pool = None
    runner._prefix_snapshot_limit = 4
    runner._prefix_retained_limit = 4
    runner._prefix_retained_state_bytes_limit = 50
    evicted = []
    def evict(key, *, reason):
        evicted.append(key)
        runner._prefix_state_snapshots.pop(key)
        store.drop(key)
    runner._evict_prefix_snapshot = evict
    runner._trim_prefix_snapshots()
    assert evicted == [(1,)]
    assert released == [payload]
    assert tuple(runner._prefix_state_snapshots) == ((2,),)


def test_retained_budget_counts_shared_owners_once_and_arena_padding():
    runner = object.__new__(Qwen35GGUFResidentModelRunner)
    runner.capacity = 1
    shared = SimpleNamespace(device_allocations=((4096, 8192),), nbytes=192)
    legacy = SimpleNamespace(nbytes=100)
    runner._prefix_state_snapshots = {
        (1,): SimpleNamespace(snapshot=shared, retained=True, prompt_boundary=True),
        (2,): SimpleNamespace(snapshot=shared, retained=True, prompt_boundary=True),
        (3,): SimpleNamespace(snapshot=legacy, retained=True, prompt_boundary=True),
        (4,): SimpleNamespace(snapshot=legacy, retained=True, prompt_boundary=True),
    }
    store = PrefixCheckpointStore(capacity=4, release=lambda _: None)
    store.put((1,), (10,), SimpleNamespace(device_allocations=((4096, 8192), (16384, 64))))
    runner._mtp2_adapter = SimpleNamespace(_prefix_checkpoint_store_instance=store)
    assert runner._retained_prefix_device_bytes(((1,), (2,), (3,), (4,))) == 8192 + 64 + 100
    assert runner._retained_prefix_device_bytes(((2,),)) == 8192


@pytest.mark.parametrize("at", ["drafter", "pages", "state", "other prompt"])
@pytest.mark.parametrize("name", FAULTS)
def test_no_failed_release_hides_a_device_fault(at, name):
    """L-R11. Each stored prompt has three owners, and all of them are asked to let go."""
    runner, asked = object.__new__(Qwen35GGUFResidentModelRunner), []

    def let_go(who, prompt):
        asked.append((who, prompt))
        if (who, prompt) == (("state", 2) if at == "other prompt" else (at, 1)):
            raise FAULTS[name]()
        if prompt == 1:
            raise OSError(f"{who} busy")

    runner._prefix_state_snapshots = {(prompt,): SimpleNamespace(
        snapshot=SimpleNamespace(close=lambda prompt=prompt: let_go("state", prompt)), block_ids=(prompt,),
        retained=True, prompt_boundary=True) for prompt in (1, 2)}
    runner._mtp2_adapter = SimpleNamespace(discard_prefix_checkpoint=lambda key: let_go("drafter", key[0]))
    runner._prefix_cache = SimpleNamespace(evict_entry=lambda key: None)
    runner._kv_pool = SimpleNamespace(release_blocks=lambda ids: let_go("pages", ids[0]))
    runner._prefix_snapshot_evictions, runner._prefix_retained_evictions_by_reason = 0, {}
    runner._settle_stored_state = lambda retained: True
    with pytest.raises(ExceptionGroup) as caught:
        runner._clear_prefix_snapshots()
    assert is_device_fault(caught.value) and not runner._prefix_state_snapshots
    assert asked == [(who, prompt) for prompt in (1, 2) for who in ("drafter", "pages", "state")]
