"""Prompt reuse for Qwen GGUF with a DFlash2 drafter: what the state of a request is, and where its prefill can stop.

``PromptReuse`` decides the rest. The target has K/V rows of its own and a recurrence that describes one
position. The drafter has a window over the latest positions, in K/V arrays of its own.
"""
from __future__ import annotations

from collections.abc import Sequence
import os
from typing import Any

import numpy as np

from hipengine.kvcache.prompt_parts import CopiedArrays, KVRows, StatePart, Stops
from hipengine.kvcache.prompt_reuse import PromptReuse

_LIMIT_ENV = "HIPENGINE_GGUF_PREFIX_RETAINED_STATE_BYTES"


def stored_prompts() -> PromptReuse:
    """The store of one provider. An operator's limit replaces the share of the free memory."""

    limit = int(os.environ.get(_LIMIT_ENV) or -1)
    return PromptReuse(0) if limit < 0 else PromptReuse(0, limit=limit, available=lambda: limit)


class DFlash2Stops(Stops):
    """A prompt is read in one call, which can stop anywhere. But each stop costs a pass more, or about 70 tokens."""

    least = apart = 128
    # A chat template ends the prompt with a header that the next turn may render differently, and a target pass over 32
    # rows is the cheapest on gfx1151 (172 ms; 8 rows take 245).
    early = 32

    def __init__(self, prompt_tokens: int, rows: int):
        self.call, self.rows = prompt_tokens, rows  # The convolution needs ``rows`` tokens in each call.

    def resumes(self, at: int, prompt_tokens: int, whole: bool) -> bool:
        return prompt_tokens - at >= self.rows

    def split(self, start: int, limit: int, end: int) -> int:
        stop = min(limit, end - self.rows)
        return stop if stop >= start + self.rows else start


class DFlash2Prompt:
    """The state of one request: ``session`` reads the prompt, and ``native`` drafts."""

    prefill_rows, stays = 256, False
    held_tokens = (np.empty(0, np.int64), None)

    def __init__(self, session: Any, native: Any, prompt_tokens: int):
        self.session, self.native, self.runtime = session, native, native.runtime
        self.stops = DFlash2Stops(prompt_tokens, int(session.runner.weights.config.ssm_conv_kernel))

    def kv_rows(self) -> Sequence[KVRows]:
        scratch = self.session.scratch
        rows = int(scratch.slot_count) * -(-int(scratch.max_positions) // int(scratch.block_size)) * int(scratch.block_size)
        arrays = [array for family in (
            scratch.full_key_caches, scratch.full_value_caches, scratch.full_bf16_mirror_key_caches,
            scratch.full_bf16_mirror_value_caches, scratch.full_k_scale_caches, scratch.full_v_scale_caches,
        ) for array in family if array is not None]
        if any(int(array.nbytes) % rows for array in arrays):
            return ()
        return [KVRows(int(array.ptr), int(array.nbytes) // rows, rows) for array in arrays]

    def other_state(self) -> Sequence[StatePart]:
        return (CopiedArrays(self.runtime, "recurrent", lambda end: [
                    (buffer.ptr, buffer.nbytes) for buffer in self.session.recurrent_buffers()]),
                CopiedArrays(self.runtime, "draft window", self.native.window_rows))

    def resume(self, tokens: Sequence[int], tags: Any) -> None:
        if len(tokens):
            self.session.go_on_from(len(tokens))
            self.native.stand_at(len(tokens))
        else:
            self.session.reset()
            self.native.reset_context()
