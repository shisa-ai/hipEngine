"""Every owner of a stored prompt is released, also after another one has failed."""
import pytest

from tests.support.gguf_prompts import drafter_copy, prompt, prompt_runner, store_prompt, stored
from tests.support.gguf_prompts import without_header  # noqa: F401  (for all tests here)


def _runner(release):
    """``release(page)`` is asked before the pages of a stored prompt go."""

    runner = prompt_runner()
    let_go = runner._prompt_pages.release_pages

    def pages(held):
        release(held[0])
        let_go(held)

    runner._prompt_pages.release_pages = pages
    return runner


def test_clear_attempts_every_prefix_and_tries_what_failed_again():
    events = []

    def release(page):
        events.append(("pages", page))
        if len(events) < 4 and page == 1:
            raise RuntimeError("first prefix release failed")

    runner = _runner(release)
    for token in (1, 2):
        store_prompt(runner, prompt(token), (token,), drafter=drafter_copy(256),
                     close=lambda token=token: events.append(("state", token)))
    with pytest.raises(RuntimeError, match="first prefix release failed"):
        runner._prompts.clear()
    assert stored(runner) == [] and runner._kv_pool.refcount(2) == 0
    assert events == [("pages", 1), ("state", 1), ("pages", 2), ("state", 2)]
    runner._prompts.clear()
    assert events[4:] == [("pages", 1)] and not +runner._kv_pool.refs
    runner._prompts.clear()
    assert len(events) == 5


def test_a_failed_release_is_reported_although_the_account_fails_too():
    def release(page):
        raise RuntimeError("prefix release failed")

    def settle(states):
        raise MemoryError("arena release failed")

    runner = _runner(release)
    store_prompt(runner, prompt(1), (1,))
    runner._prompts.settle = settle
    with pytest.raises(ExceptionGroup, match="prefix release failed; arena release failed") as caught:
        runner._prompts.clear()
    assert [type(error) for error in caught.value.exceptions] == [RuntimeError, MemoryError]


def test_a_state_that_is_not_released_does_not_keep_the_pages():
    def close():
        raise RuntimeError("state release failed")

    runner = prompt_runner()
    store_prompt(runner, prompt(1), (9,), close=close)
    assert runner._kv_pool.refcount(9) == 1
    with pytest.raises(RuntimeError, match="state release failed"):
        runner.evict_prefix_cache_for_pressure(1)
    assert stored(runner) == [] and runner._kv_pool.refcount(9) == 0
