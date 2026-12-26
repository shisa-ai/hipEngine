"""Prefix eviction drains independent owners after a provider release error."""
from types import SimpleNamespace

import pytest

from tests.support.gguf_prompts import prompt, prompt_runner, store_prompt, stored


def _runner(discard):
    return prompt_runner(drafter=SimpleNamespace(discard_prefix_checkpoint=discard))


def test_clear_attempts_every_prefix_and_tries_what_failed_again():
    events = []

    def discard(tokens, pages):
        events.append(("provider", tokens[0]))
        if len(events) < 4 and tokens == prompt(1):
            raise RuntimeError("first prefix release failed")

    runner = _runner(discard)
    for token in (1, 2):
        store_prompt(runner, prompt(token), (token,), close=lambda token=token: events.append(("state", token)))
    with pytest.raises(RuntimeError, match="first prefix release failed"):
        runner._prompts.clear()
    assert stored(runner) == [] and not +runner._kv_pool.refs
    assert events == [("state", 1), ("provider", 1), ("state", 2), ("provider", 2)]
    runner._prompts.clear()
    assert events[4:] == [("provider", 1)]
    runner._prompts.clear()
    assert len(events) == 5


def test_a_failed_release_is_reported_although_the_account_fails_too():
    def discard(tokens, pages):
        raise RuntimeError("prefix release failed")

    def settle(states):
        raise MemoryError("arena release failed")

    runner = _runner(discard)
    store_prompt(runner, prompt(1), (1,))
    runner._prompts.settle = settle
    with pytest.raises(ExceptionGroup, match="prefix release failed; arena release failed") as caught:
        runner._prompts.clear()
    assert [type(error) for error in caught.value.exceptions] == [RuntimeError, MemoryError]


def test_provider_discard_failure_does_not_leak_target_prefix():
    events = []

    def discard(tokens, pages):
        events.append("provider")
        raise RuntimeError("provider release failed")

    runner = _runner(discard)
    store_prompt(runner, prompt(1), (9,), close=lambda: events.append("state"))
    assert runner._kv_pool.refcount(9) == 1
    with pytest.raises(RuntimeError, match="provider release failed"):
        runner.evict_prefix_cache_for_pressure(1)
    assert events == ["state", "provider"]
    assert stored(runner) == [] and runner._kv_pool.refcount(9) == 0
