"""What stored prompts are charged for: each device allocation once, and what is on the host apart from that."""
from types import SimpleNamespace

import pytest

from hipengine.core.failure import is_device_fault
from hipengine.kvcache.prompt_parts import HostCopy, StoredState
from tests.support.failures import FAULTS
from tests.support.gguf_prompts import drafter_copy, prompt, prompt_runner, store_prompt, stored
from tests.support.gguf_prompts import without_header  # noqa: F401  (for all tests here)


def test_a_full_host_drops_whole_prompts():
    """What a drafter copied goes and stays with its prompt, whether that has its state on the host or not."""

    runner = prompt_runner(limit=100)
    reuse = runner._prompts
    reuse._store.budget = 100

    def add(token):
        state = StoredState()
        for size in (30, 10):  # The target's state and the drafter's.
            state.own(HostCopy(size), HostCopy.free)
        state.kept["recurrent",] = SimpleNamespace(nbytes=0)
        assert reuse.fit(reuse._store.add(bytes([token]), 256, 40, lambda: state))

    for token in range(1, 6):
        add(token)
        assert reuse.nbytes <= 100
    assert [entry.key for entry in reuse._store] == [bytes([4]), bytes([5])]


def test_a_copy_that_is_larger_than_the_host_limit_does_not_stay():
    runner = prompt_runner(limit=50)
    store_prompt(runner, prompt(1), (10,), nbytes=10, drafter=drafter_copy(256))
    assert stored(runner) == [] and runner._prompts.nbytes == 0


def test_observability_separates_host_and_device_bytes():
    runner = prompt_runner()
    store_prompt(runner, prompt(1), (10,), nbytes=64, drafter=drafter_copy(256))
    result = runner._prefix_cache_observability()
    assert result["retained_host_bytes"] == drafter_copy(256).nbytes
    assert result["retained_checkpoint_owner_device_bytes"] == result["retained_snapshot_state_bytes"] == 64


def test_trim_prices_idle_pool_against_remaining_byte_budget():
    runner, calls = prompt_runner(limit=50), []
    runner._prefix_state_reserved_bytes = (60, 30)
    store_prompt(runner, prompt(1), (1,), nbytes=30, arena_pool=SimpleNamespace(trim_idle=calls.append))
    assert calls == [20]


def test_retained_budget_counts_shared_owners_once_and_arena_padding():
    runner = prompt_runner()
    padded, plain = {"device_allocations": ((4096, 8192),), "nbytes": 192}, {"nbytes": 100}
    for token, state in enumerate((padded, padded, plain), 1):
        store_prompt(runner, prompt(token), (token,), drafter=drafter_copy(256), **state)
    states = runner._prompts.states()
    assert runner._retained_prefix_device_bytes(states) == 8192 + 100
    assert runner._retained_prefix_device_bytes(states[1:2]) == 8192


@pytest.mark.parametrize("at", ["pages", "state", "other prompt"])
@pytest.mark.parametrize("name", FAULTS)
def test_no_failed_release_hides_a_device_fault(at, name):
    """L-R11. Each stored prompt has two owners, and both are asked to let go."""

    asked = []

    def let_go(who, token):
        asked.append((who, token))
        if (who, token) == (("state", 2) if at == "other prompt" else (at, 1)):
            raise FAULTS[name]()
        if token == 1:
            raise OSError(f"{who} busy")

    runner = prompt_runner()
    runner._prompt_pages.release_pages = lambda pages: let_go("pages", pages[0])
    for token in (1, 2):
        store_prompt(runner, prompt(token), (token,), close=lambda token=token: let_go("state", token))
    with pytest.raises(ExceptionGroup) as caught:
        runner._prompts.clear()
    assert is_device_fault(caught.value) and not stored(runner)
    assert asked == [(who, token) for token in (1, 2) for who in ("pages", "state")]
