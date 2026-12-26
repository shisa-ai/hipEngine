"""A GGUF runner that stores prompts, on a host without a device."""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace
from typing import Any

from hipengine.generation.qwen35_gguf import Qwen35GGUFResidentModelRunner
from hipengine.generation.qwen35_gguf_prompts import PromptPages, PromptSlot, names
from hipengine.kvcache.prompt_reuse import PromptReuse


class Pages:
    """The references to K/V pages that a pool counts."""

    page_bytes = 4096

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


def store_prompt(runner: Any, tokens: Any, pages: Any, *, close: Any = lambda: None, **snapshot: Any) -> None:
    """Store ``tokens`` as a request does that holds ``pages``. The rest describes the copy of its state."""

    state = SimpleNamespace(position=len(tokens), block_ids=tuple(pages), close=close, **{"nbytes": 0, **snapshot})
    session = SimpleNamespace(
        scratch=SimpleNamespace(max_positions=1 << 20), capture_prefix_state_snapshot=lambda position: state)
    row = SimpleNamespace(
        prompt_ids=tuple(tokens), slot=None, kv_allocation=SimpleNamespace(block_ids=pages), mtp2_candidate_budget=0)
    slot = PromptSlot(runner, row, session, runner._prompt_pages)
    run = runner._prompts.begin(slot, tokens, held=1)  # Its first token is there, so it looks for nothing.
    run.done(len(tokens))
    run.close()


def stored(runner: Any) -> list[tuple[int, ...]]:
    """The tokens of every stored prompt, first stored first."""

    return [tokens for tokens, _pages in names(runner._prompts.states())]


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
