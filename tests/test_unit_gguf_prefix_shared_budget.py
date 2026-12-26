"""Retained prefix budget prices target/provider owner unions, not view sums."""
from types import SimpleNamespace

import pytest

from hipengine.core.failure import is_device_fault
from hipengine.generation.qwen35_gguf_prompts import DrafterState
from hipengine.kvcache.prompt_parts import HostCopy, StoredState
from hipengine.speculative.prefix_checkpoint import PrefixCheckpointStore
from tests.support.failures import FAULTS
from tests.support.gguf_prompts import prompt, prompt_runner, store_prompt, stored


def _with_drafter(limit=1 << 20):
    """A runner, what its drafter stores, and the payloads that this has released."""

    released = []
    store = PrefixCheckpointStore(capacity=4, release=released.append)
    drafter = SimpleNamespace(
        _prefix_checkpoint_store_instance=store, discard_prefix_checkpoint=lambda tokens, pages: store.drop(tokens, pages))
    return prompt_runner(limit=limit, drafter=drafter), store, released


def test_dms_prompts_leave_with_their_checkpoints_when_the_host_budget_is_full():
    """Else a full cache would leave the drafter nothing, and every follow-up would have to prime it again."""

    runner, store, _released = _with_drafter(limit=100)
    reuse = runner._prompts
    reuse._store.budget = 100

    def add(token):
        """As a request does: the drafter's checkpoint is there first."""

        tokens, state = prompt(token), StoredState()
        store.put(tokens, (256,), SimpleNamespace(nbytes=0, host_nbytes=10))
        state.own(HostCopy(30), HostCopy.free)
        state.kept[DrafterState.kind] = name = (tokens, (256,))
        state.own(name, lambda name: store.drop(*name))
        assert reuse.fit(reuse._store.add(bytes([token]), 256, 30, lambda: state))

    for token in range(1, 6):
        add(token)
        assert reuse.nbytes + store.host_nbytes <= 100
    assert stored(runner) == [*reversed(store.token_keys())] == [prompt(4), prompt(5)]
    # The drafter's checkpoints alone have a limit too, for prompts whose state is on the device.
    reuse.clear()
    store.put((1,), (11,), SimpleNamespace(nbytes=0, host_nbytes=101))
    runner._trim_prefix_snapshots()
    assert store.host_nbytes == 0


def test_retained_union_prices_legacy_provider_payload():
    runner, store, _released = _with_drafter()
    store_prompt(runner, prompt(1), (11,), nbytes=10)
    store.put(prompt(1), (11,), SimpleNamespace(nbytes=30))
    states = runner._prompts.states()
    assert runner._retained_prefix_device_bytes(states) == 40
    assert runner._retained_prefix_device_bytes(states, all_provider=True) == 40


def test_unpaired_provider_owners_consume_shared_idle_allowance():
    runner, store, _released = _with_drafter(limit=50)
    calls = []
    arenas = SimpleNamespace(trim_idle=calls.append)
    runner._prefix_state_reserved_bytes = (60, 30)
    store_prompt(runner, prompt(1), (1,), nbytes=10, arena_pool=arenas)
    store.put((2,), (11,), SimpleNamespace(device_allocations=((4096, 30),)))
    runner._trim_prefix_snapshots()
    assert calls == [40, 10]


def test_unpaired_provider_overflow_is_evicted_without_target_loss():
    runner, store, released = _with_drafter(limit=50)
    store_prompt(runner, prompt(1), (1,), nbytes=10)
    payload = SimpleNamespace(nbytes=60)
    store.put((2,), (11,), payload)
    runner._trim_prefix_snapshots()
    assert released == [payload]
    assert stored(runner) == [prompt(1)]


def test_owner_trim_bounds_provider_host_storage_without_dropping_target():
    runner, store, _released = _with_drafter(limit=50)
    store_prompt(runner, prompt(1), (10,), nbytes=10)
    store.put(prompt(1), (10,), SimpleNamespace(nbytes=0, host_nbytes=100))
    runner._trim_prefix_snapshots()
    assert store.host_nbytes == 0
    assert stored(runner) == [prompt(1)]


def test_prefix_observability_separates_host_and_device_checkpoint_bytes():
    runner, store, _released = _with_drafter()
    runner._kv_pool = None
    store.put((1,), (10,), SimpleNamespace(nbytes=64, host_nbytes=1000))
    result = runner._prefix_cache_observability()
    assert result["provider_checkpoint_device_bytes"] == 64
    assert result["provider_checkpoint_host_bytes"] == 1000
    assert result["retained_checkpoint_owner_device_bytes"] == 0


def test_trim_prices_idle_pool_against_remaining_byte_budget():
    runner, calls = prompt_runner(limit=50), []
    runner._prefix_state_reserved_bytes = (60, 30)
    store_prompt(runner, prompt(1), (1,), nbytes=30, arena_pool=SimpleNamespace(trim_idle=calls.append))
    assert calls == [20]


def test_trim_evicts_provider_bytes_with_target_boundary():
    runner, store, released = _with_drafter(limit=50)
    for token in (1, 2):
        store_prompt(runner, prompt(token), (token,), nbytes=10)
    payload = SimpleNamespace(device_allocations=((4096, 100),))
    store.put(prompt(1), (1,), payload)
    runner._trim_prefix_snapshots()
    assert released == [payload]
    assert stored(runner) == [prompt(2)]


def test_retained_budget_counts_shared_owners_once_and_arena_padding():
    runner, store, _released = _with_drafter()
    padded, legacy = {"device_allocations": ((4096, 8192),), "nbytes": 192}, {"nbytes": 100}
    for token, state in enumerate((padded, padded, legacy), 1):
        store_prompt(runner, prompt(token), (token,), **state)
    store.put(prompt(1), (1,), SimpleNamespace(device_allocations=((4096, 8192), (16384, 64))))
    states = runner._prompts.states()
    assert runner._retained_prefix_device_bytes(states) == 8192 + 64 + 100
    assert runner._retained_prefix_device_bytes(states[1:2]) == 8192


@pytest.mark.parametrize("at", ["drafter", "pages", "state", "other prompt"])
@pytest.mark.parametrize("name", FAULTS)
def test_no_failed_release_hides_a_device_fault(at, name):
    """L-R11. Each stored prompt has three owners, and all of them are asked to let go."""

    asked = []

    def let_go(who, token):
        asked.append((who, token))
        if (who, token) == (("state", 2) if at == "other prompt" else (at, 1)):
            raise FAULTS[name]()
        if token == 1:
            raise OSError(f"{who} busy")

    runner = prompt_runner(
        drafter=SimpleNamespace(discard_prefix_checkpoint=lambda tokens, pages: let_go("drafter", tokens[0])))
    runner._prompt_pages.release_pages = lambda pages: let_go("pages", pages[0])
    for token in (1, 2):
        store_prompt(runner, prompt(token), (token,), close=lambda token=token: let_go("state", token))
    with pytest.raises(ExceptionGroup) as caught:
        runner._prompts.clear()
    assert is_device_fault(caught.value) and not stored(runner)
    assert asked == [(who, token) for token in (1, 2) for who in ("pages", "state", "drafter")]
