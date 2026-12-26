"""A GGUF runner that stores prompts, on a host without a device."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.generation.qwen35_gguf_prompts import DrafterPrompt, PromptPages, PromptSlot
from hipengine.kvcache import prompt_reuse
from hipengine.kvcache.prefix_store import prefix_keys
from hipengine.kvcache.prompt_reuse import PromptReuse
from hipengine.runtime.qwen35_gguf_nextn import Qwen35GGUFNextNPrefixCheckpoint


_TOKENS: dict[bytes, tuple[int, ...]] = {}  # What the names in a store stand for. The store itself does not know.


def _noted(tokens: Any, *args: Any, **how: Any) -> dict[int, bytes]:
    found = prefix_keys(tokens, *args, **how)
    _TOKENS.update((name, tuple(int(token) for token in tokens[:end])) for end, name in found.items())
    return found


prompt_reuse.prefix_keys = _noted


@pytest.fixture(autouse=True)
def without_header(monkeypatch: Any) -> None:
    """The prompts of these tests end with a full step, and no chat template has added a header to them."""

    monkeypatch.setattr(prompt_reuse, "HEADER_TOKENS", 0)


class Pages:
    """The references to K/V pages that a pool counts."""

    page_bytes, high_water_pages, current_pages = 4096, None, 8

    def __init__(self) -> None:
        self.refs: Counter[int] = Counter()

    def refcount(self, page: int) -> int:
        return self.refs[page]

    def actively_leased(self, page: int) -> bool:
        return False

    def retain_blocks(self, pages: Any) -> None:
        self.refs.update(pages)

    def release_blocks(self, pages: Any) -> None:
        self.refs.subtract(pages)


def prompt(token: int) -> tuple[int, ...]:
    """The shortest prompt that is worth storing."""

    return (token,) * 256


def prompt_runner(pool: Any = None, *, limit: int = 1 << 20, drafter: Any = None) -> Qwen35GGUFResidentModelRunner:
    generator = SimpleNamespace(
        backend="hip_gfx1151", _get_shared_runner=lambda: None, _defer_resident_session_policy_resolution=True)
    runner = Qwen35GGUFResidentModelRunner(generator, capacity=1)
    runner._kv_pool = Pages() if pool is None else pool
    runner._prompt_pages = PromptPages(runner._kv_pool)
    runner._prompts.mode = "radix"
    runner._prefix_retained_state_bytes_limit = runner._prefix_host_bytes_limit = limit
    runner._mtp2_adapter = drafter
    return runner


def drafter_copy(tokens: int) -> Qwen35GGUFNextNPrefixCheckpoint:
    """What a drafter with one byte for each token has copied after ``tokens``."""

    return Qwen35GGUFNextNPrefixCheckpoint(tokens, (np.zeros(tokens, np.uint8),), (), np.zeros(4, np.uint8))


def store_prompt(runner: Any, tokens: Any, pages: Any, *, close: Any = lambda: None, drafter: Any = None,
                 **snapshot: Any) -> None:
    """Store ``tokens`` as a request does that holds ``pages``. The rest describes the copy of its state."""

    state = SimpleNamespace(position=len(tokens), block_ids=tuple(pages), close=close, **{"nbytes": 0, **snapshot})
    session = SimpleNamespace(
        scratch=SimpleNamespace(max_positions=1 << 20), capture_prefix_state_snapshot=lambda position: state)
    row = SimpleNamespace(
        prompt_ids=tuple(tokens), slot=None, kv_allocation=SimpleNamespace(block_ids=pages), drafter=DrafterPrompt())
    slot = PromptSlot(runner, row, session, runner._prompt_pages)
    run = runner._prompts.begin(slot, tokens, held=1)  # Its first token is there, so it looks for nothing.
    if drafter is not None:
        row.drafter.copies[len(tokens)] = drafter
    run.done(len(tokens))
    run.close()


def begin_prompt(runner: Any, row: Any) -> Any:
    """Look for ``row``'s prompt as admission does. The pages it is placed on are in ``runner.placed``."""

    runner.placed = []
    runner.place_on_stored_pages = lambda slot, pages: runner.placed.append(tuple(pages))
    runner.release_request_pages = lambda row, session: None
    session = SimpleNamespace(scratch=None, clone_prefix_state_from_snapshot=lambda snapshot: 1)
    return runner._prompts.begin(PromptSlot(runner, row, session, runner._prompt_pages), row.prompt_ids)


def stored(runner: Any) -> list[tuple[int, ...]]:
    """The tokens of every stored prompt, first stored first."""

    return [_TOKENS[entry.key] for entry in runner._prompts._store if not entry.bare]


def no_prompts(mode: str = "off") -> PromptReuse:
    """What a runner has that was made without its constructor."""

    prompts = PromptReuse(0)
    prompts.mode = mode
    return prompts


def without_prompts(runner):
    """Give a runner that was made without ``__init__`` what its reports read."""

    runner._prompts, runner._kv_pool = no_prompts(), None
    runner._prefix_retained_state_bytes_limit = runner._prefix_pressure_evictions = runner._prefix_snapshot_hits = 0
    return runner
