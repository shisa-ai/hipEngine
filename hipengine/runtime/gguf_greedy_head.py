"""The likeliest token of each row of a Qwen3.5 or 3.6 GGUF model without reading its whole output head.

It belongs to production plans, and only to passes of which nobody reads the scores. Its launches run kernels alone,
always the same for a number of rows, and leave the tokens on the device. So they can be recorded, and a next step can
follow without the host.
"""
from __future__ import annotations

import logging
from typing import Any

from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import ScreenedHead
from hipengine.runtime.head_sketch import sketch_of

_LOG = logging.getLogger(__name__)
_ROWS = 256  # Of a pass. Recordings name the buffers, so they never grow.
_SPARE = 1 << 30  # What has to stay free beside the sketch.


class GreedyHead:
    """The sketch of one resident output head, with the scratch of its model's passes. The weight owns it."""

    def __init__(self) -> None:
        self.head_sketch: Any = None
        self.screen: ScreenedHead | None = None
        self.tried = False

    def prepare(self, weight: Any, *, features: int, vocabulary: int, runtime: Any = None) -> bool:
        """Make the sketch if there are kernels for the head and memory for it. Only the first call does anything."""

        if self.tried:
            return self.screen is not None
        self.tried, runtime = True, runtime or get_hip_runtime()
        name = weight.spec.allocation_names[0]
        free = int(runtime.mem_get_info()[0])
        needed = vocabulary * (features // 4 + 32) + (64 << 20)
        if name not in ("raw", "tiles") or tuple(weight.spec.source.shape) != (vocabulary, features):
            return False
        if free < needed + _SPARE:
            _LOG.info("no sketch of the output head: %d MiB are free, and it needs %d beside %d",
                      free >> 20, needed >> 20, _SPARE >> 20)
            return False
        try:
            sketch = sketch_of(self, weight.allocation(name).tensor.ptr, quant=weight.spec.quant_key, features=features,
                               vocabulary=vocabulary, backend=weight.backend, runtime=runtime)
            self.screen = None if sketch is None else ScreenedHead(sketch, _ROWS, inputs="bf16")
        except BaseException:
            self.close()
            raise
        return self.screen is not None

    def close(self) -> None:
        screen, sketch, self.screen, self.head_sketch = self.screen, self.head_sketch, None, None
        for held in (screen, sketch):
            if held is not None:
                held.close()


def prepare_greedy_head(weight: Any, owner: Any, *, features: int, vocabulary: int, runtime: Any = None) -> bool:
    """Make the output head ``weight`` ready before any recording starts, if ``owner`` is a production plan."""

    return bool(owner is not None and owner.production and weight.greedy_head.prepare(
        weight, features=features, vocabulary=vocabulary, runtime=runtime))


def finds_greedy_tokens(weight: Any, owner: Any, rows: int) -> bool:
    """Whether ``launch_greedy_tokens`` would serve a pass of so many rows."""

    return bool(owner is not None and owner.production and rows <= _ROWS and weight.greedy_head.screen is not None)


def launch_greedy_tokens(
    weight: Any, owner: Any, hidden_ptr: int, rows: int, tokens_ptr: int, *, token_bytes: int = 4, values_ptr: int = 0,
    stream: int = 0,
) -> bool:
    """Write the likeliest token after each BF16 row, and its score. False, and nothing done, where the whole head has to.

    ``owner`` is the plan of the pass. Recordings are made outside of the block that binds it.
    """

    if not finds_greedy_tokens(weight, owner, rows):
        return False
    weight.greedy_head.screen.launch_tokens(hidden_ptr, rows, tokens_ptr, token_bytes=token_bytes, values_ptr=values_ptr, stream=stream)
    return True


__all__ = ["GreedyHead", "finds_greedy_tokens", "launch_greedy_tokens", "prepare_greedy_head"]
