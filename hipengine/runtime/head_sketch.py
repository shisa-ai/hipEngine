"""The sketch of a model's output head, one for everybody who looks for likely tokens in it."""
from __future__ import annotations

from typing import Any

from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import variant
from hipengine.kernels.registry import KernelKey, is_registered, resolve


def sketch_of(owner: Any, weights_ptr: int, *, quant: str, features: int, vocabulary: int, backend: str,
              runtime: Any = None) -> Any:
    """The sketch of the head at ``weights_ptr``, or None if there are no kernels for its format and width.

    The rows must lie there as in the file, one after the other. The first call makes the sketch. ``owner``, which owns
    the weights, holds it as ``head_sketch`` and closes it before it frees them.
    """

    held = getattr(owner, "head_sketch", None)
    if held is None and is_registered(key := KernelKey(backend, "head_sketch", quant, variant(features, quant))):
        held = owner.head_sketch = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
            weights_ptr, quant=quant, features=features, vocabulary=vocabulary, runtime=runtime)
    return held


__all__ = ["sketch_of"]
