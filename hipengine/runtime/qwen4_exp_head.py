"""The sketch of a resident output head, one for everybody who looks for likely tokens in it."""
from __future__ import annotations

from typing import Any

import numpy as np

from hipengine.core.memory import DeviceBuffer, copy_device_to_host, host_array_ptr
from hipengine.kernels.hip_gfx1100.quant.gguf_screened_head import SCREENED_HEAD_VARIANT, ScreenedHead
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen4_exp_materialize import LAYOUT_RAW_GGUF
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data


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


def same_matrix(a: Any, b: Any, *, runtime: Any, rows: int = 32) -> bool:
    """Whether two weights hold the same matrix, each in its own format, by a sample of ``rows`` rows of each."""

    if a is b:
        return True
    shapes = [tuple(weight.spec.source.shape) for weight in (a, b)]
    if shapes[0] != shapes[1] or len(shapes[0]) != 2 or any(weight.spec.layout != LAYOUT_RAW_GGUF for weight in (a, b)):
        return False
    count, width = shapes[0]
    places = np.unique(np.linspace(0, count - 1, rows, dtype=np.int64)).tolist()
    values = []
    for weight in (a, b):
        raw, kind = weight.allocation("raw"), getattr(GGMLQuantizationType, weight.spec.quant_key.removeprefix("gguf_").upper(), None)
        row_bytes, rest = divmod(raw.buffer.nbytes, count)
        if kind is None or rest:
            return False
        host = np.empty((len(places), row_bytes), dtype=np.uint8)
        for row, place in zip(host, places, strict=True):
            copy_device_to_host(host_array_ptr(row), DeviceBuffer(raw.tensor.ptr + place * row_bytes, row_bytes), row_bytes,
                                runtime=runtime)
        values.append(dequantize_gguf_data(host, kind).reshape(len(places), width))
    return bool(np.linalg.norm(values[0] - values[1]) < 0.05 * np.linalg.norm(values[0]))


def draft_screen(resident: Any, *, backend: str, vocabulary: int, hidden: int, runtime: Any) -> Any:
    """What lists the likeliest tokens of one draft after the other, or None as ``head_sketch``.

    All drafters of these weights share it, as they launch on one stream and every list goes where its drafter says.
    """

    held = getattr(resident, "draft_screen", None)
    if held is None:
        sketch = head_sketch(resident, backend=backend, vocabulary=vocabulary, hidden=hidden, runtime=runtime)
        if sketch is not None:
            held = resident.draft_screen = ScreenedHead(sketch, 1)
    return held


__all__ = ["draft_screen", "head_sketch", "same_matrix"]
