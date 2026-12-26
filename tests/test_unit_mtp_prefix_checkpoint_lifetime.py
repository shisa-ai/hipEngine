"""What a stored prompt keeps of a drafter, and what a request that drafts gets from it."""
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation.qwen35_gguf_prompts import DrafterPrompt
from hipengine.kvcache import prompt_reuse
from tests.support.gguf_prompts import begin_prompt, drafter_copy, prompt_runner, store_prompt, stored
from tests.support.gguf_prompts import without_header  # noqa: F401  (for all tests here)

TOKENS = (1,) * 513


def _begin(runner, tokens=TOKENS):
    row = SimpleNamespace(prompt_ids=tokens, slot=None, mtp2_candidate_budget=3, drafter=DrafterPrompt(),
                          kv_allocation=SimpleNamespace(block_ids=(3, 4, 5)))
    return row, begin_prompt(runner, row)


@pytest.mark.parametrize("copies, known", [((), 0), ((256,), 256), ((512,), 512), ((256, 512), 512)])
def test_a_drafter_that_knows_less_does_not_cost_the_target_anything(copies, known):
    """The target goes on from the longest beginning. The drafter gets the most that is stored of it."""

    runner = prompt_runner()
    for end, pages in ((256, (3,)), (512, (3, 4))):
        store_prompt(runner, TOKENS[:end], pages, drafter=drafter_copy(end) if end in copies else None)
    row, run = _begin(runner)
    run.close()
    assert (run.start, row.drafter.start, runner.placed) == (512, 512, [(3, 4)])
    assert (0 if row.drafter.copy is None else row.drafter.copy.prefix_len) == known
    # What it got is its own: the stored prompt may go before the drafter has read it.
    runner._prompts.clear()
    assert not known or row.drafter.copy.rows[0].nbytes == known


def test_a_prompt_that_starts_cold_has_a_drafter_that_starts_cold():
    row, run = _begin(prompt_runner())
    assert (run.start, row.drafter.start, row.drafter.copy) == (0, 0, None)


def test_a_drafter_that_was_behind_is_stored_when_it_has_caught_up():
    """A request without drafts stored the prompt. The next one adds the drafter's state, and copies nothing else."""

    runner, copied = prompt_runner(), []
    store_prompt(runner, TOKENS[:512], (3, 4), nbytes=10)
    before = runner._prompts.nbytes
    store_prompt(runner, TOKENS[:512], (3, 4), drafter=drafter_copy(512), close=lambda: copied.append(1))
    assert stored(runner) == [TOKENS[:512]] and not copied and runner._prompts.counts["saves"] == 1
    assert runner._prompts.nbytes == before + drafter_copy(512).nbytes
    assert _begin(runner)[0].drafter.copy.prefix_len == 512


def test_where_the_drafter_is_asked_to_stop_is_where_the_prompt_is_stored():
    runner = prompt_runner()
    row, run = _begin(runner)
    assert run.ends() == [512]
    run.close()
    assert run.ends() == []


def test_a_copy_that_no_stored_prompt_took_goes_with_its_request():
    """No room for the target's state: the drafter's alone is of no use."""

    runner = prompt_runner(limit=5)
    store_prompt(runner, TOKENS[:512], (3, 4), nbytes=10, drafter=drafter_copy(512))
    assert stored(runner) == [] and runner._prompts.nbytes == 0


def test_copies_have_one_limit_on_the_host_and_none_on_the_device():
    one = drafter_copy(256).nbytes
    runner = prompt_runner(limit=2 * one + 1)
    for token in range(1, 5):
        store_prompt(runner, (token,) * 256, (token,), drafter=drafter_copy(256))
        assert runner._prompts.nbytes <= runner._prefix_host_bytes_limit
    assert stored(runner) == [(3,) * 256, (4,) * 256]
    assert runner._retained_prefix_device_bytes(runner._prompts.states()) == 0
    assert isinstance(_begin(runner, (4,) * 300)[0].drafter.copy.rows[0], np.ndarray)


@pytest.mark.parametrize("length, last", [(512, 256), (519, 256), (520, 512), (263, 0)])
def test_a_prompt_that_ends_in_its_header_is_stored_a_step_before(monkeypatch, length, last):
    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 8)
    row, run = _begin(prompt_runner(), (1,) * length)
    assert (run.last, run.ends()) == (last, [last] if last else [])
