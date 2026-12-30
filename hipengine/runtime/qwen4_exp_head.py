"""The sketch of a resident output head, one for everybody who looks for likely tokens in it."""
from __future__ import annotations

from typing import Any

from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SCREENED_HEAD_VARIANT
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen4_exp_materialize import LAYOUT_RAW_GGUF


def head_sketch(resident: Any, *, backend: str, vocabulary: int, hidden: int, runtime: Any) -> Any:
    """The sketch of ``resident``'s output head, or None if there are no kernels for its shape and format.

    The first call makes it. It lives as long as the weights.
    """

    head = resident.weight("root.lm_head")
    held = getattr(resident, "head_sketch", None)
    if held is not None:
        return held
    key = KernelKey(backend, "head_sketch", head.spec.quant_key, SCREENED_HEAD_VARIANT)
    if (head.spec.layout != LAYOUT_RAW_GGUF or tuple(head.spec.source.shape) != (vocabulary, hidden)
            or hidden != 2048 or not is_registered(key)):
        return None
    resident.head_sketch = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
        head.allocation("raw").tensor.ptr, quant=head.spec.quant_key, vocabulary=vocabulary, runtime=runtime)
    return resident.head_sketch


__all__ = ["head_sketch"]
