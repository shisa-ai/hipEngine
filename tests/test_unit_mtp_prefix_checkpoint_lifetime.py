from types import SimpleNamespace

import pytest

from hipengine.generation.qwen35_gguf_mtp2 import Qwen35GGUFMTP2Adapter
from hipengine.generation.qwen35_gguf_prompts import PromptSlot
from hipengine.speculative.prefix_checkpoint import PrefixCheckpointStore
from tests.support.gguf_prompts import prompt, prompt_runner, store_prompt, stored


def _adapter(released):
    adapter = object.__new__(Qwen35GGUFMTP2Adapter)
    adapter._prefix_checkpoint_store_instance = PrefixCheckpointStore(
        capacity=4, release=released.append,
    )
    adapter._prompt_streaming_sinks = {}
    adapter._states = {}
    adapter._intents = {}
    adapter._prompt_hidden_rows = {}
    adapter._disabled_requests = set()
    adapter._batch_accept_workspace = None
    adapter._target_pad_token_scratch = None
    adapter._close_cycle_workspace = lambda: None
    adapter._release_accept_staging = lambda: None
    return adapter


def test_adapter_close_releases_provider_checkpoints_exactly_once():
    released = []
    adapter = _adapter(released)
    adapter._prefix_checkpoint_store_instance.put((1, 2), (4,), "payload")
    adapter.close()
    adapter.close()
    assert released == ["payload"]
    assert len(adapter._prefix_checkpoint_store_instance) == 0


def test_target_prefix_eviction_also_releases_provider_checkpoint():
    released = []
    adapter = _adapter(released)
    runner = prompt_runner(drafter=adapter)
    store_prompt(runner, prompt(1), (4,), close=lambda: released.append("target"))
    adapter._prefix_checkpoint_store_instance.put(prompt(1), (4,), "provider")
    assert runner.evict_prefix_cache_for_pressure(1) == 1
    assert sorted(released) == ["provider", "target"]
    assert len(adapter._prefix_checkpoint_store_instance) == 0
    assert runner.evict_prefix_cache_for_pressure(1) == 0
    adapter.close()
    assert sorted(released) == ["provider", "target"]


@pytest.mark.parametrize("budget, shorter, start, lacking", [
    (0, False, 512, 0), (3, False, 0, 512), (3, True, 256, 512),
])
def test_a_drafting_request_goes_on_where_the_drafter_can(budget, shorter, start, lacking):
    """Without a checkpoint for the longest beginning, a shorter one that has it still saves work."""

    adapter = _adapter([])
    runner = prompt_runner(drafter=adapter)
    tokens = (1,) * 513
    store_prompt(runner, tokens[:256], (3,))
    store_prompt(runner, tokens[:512], (3, 4))
    if shorter:
        adapter._prefix_checkpoint_store_instance.put(tokens[:256], (3,), SimpleNamespace(boundary_hidden=1))
    placed = []
    runner.place_on_stored_pages = lambda slot, pages: placed.append(tuple(pages))
    runner.release_request_pages = lambda row, session: None
    row = SimpleNamespace(prompt_ids=tokens, slot=None, mtp2_candidate_budget=budget)
    session = SimpleNamespace(scratch=None, clone_prefix_state_from_snapshot=lambda snapshot: 1)
    slot = PromptSlot(runner, row, session, runner._prompt_pages)
    run = runner._prompts.begin(slot, tokens)
    run.close()
    assert (run.start, slot.lacking) == (start, lacking) and stored(runner) == [tokens[:256], tokens[:512]]
    assert placed == ([(3, 4)[: start // 256]] if start else [])
