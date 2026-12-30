"""Products of one to eight rows with 8-bit matrices, those of the same rows in one launch.

With so few rows the time is that of reading the weights. ``few_rows`` publishes the plan's decision
for a pass, and ``launch_few_rows`` is asked before the ordinary dispatch.
"""
from __future__ import annotations

import contextlib
from collections.abc import Sequence
from contextvars import ContextVar

from hipengine.kernels.hip_gfx1100.linear.f16_mirror import lookup_f16_mirror
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as wave
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f32_to_f16
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_DENSE_F32
from hipengine.runtime.gguf_weight import GGUFDeviceWeight

_FEW_ROWS: ContextVar[bool] = ContextVar("gguf_few_rows", default=False)
FP32_ROWS = 4  # From five on, reading FP32 rows takes longer than halving them and reading those.


@contextlib.contextmanager
def few_rows(enabled: bool):
    token = _FEW_ROWS.set(bool(enabled))
    try:
        yield
    finally:
        _FEW_ROWS.reset(token)


def few_rows_enabled() -> bool:
    return _FEW_ROWS.get()


def _part(weight: GGUFDeviceWeight, out_ptr: int, features: int) -> tuple[int, int, int, bool] | None:
    if weight.spec.quant_key == "gguf_q8_0" and "raw" in weight.allocations:
        return weight.allocation("raw").tensor.ptr, out_ptr, features, False
    if weight.spec.quant_key == "f32" and weight.spec.layout == LAYOUT_DENSE_F32:
        return weight.allocation().tensor.ptr, out_ptr, features, True
    return None


def launch_few_rows(
    products: Sequence[tuple[GGUFDeviceWeight, int, int]], x_ptr: int, *, rows: int, width: int,
    spare_ptr: int = 0, stream: int = 0, runtime=None,
) -> bool:
    """Multiply FP32 rows with each ``(weight, out, out_features)``. False, and nothing done, if it cannot.

    ``spare`` has room for the rows in half precision. More than four rows need it, unless the kernel
    that wrote them has left such a copy (``declare_f16_mirror``).
    """

    if not _FEW_ROWS.get() or not products or not wave.supports(rows, width):
        return False
    backend = str(products[0][0].backend)
    key = KernelKey(backend, "linear_set", "gguf_q8_0", wave.SET_VARIANT)
    half_ptr = lookup_f16_mirror(x_ptr, rows * width)
    if not is_registered(key) or (rows > FP32_ROWS and not (half_ptr or spare_ptr)):
        return False
    parts = [_part(*product) for product in products]
    if None in parts or all(dense for *_, dense in parts):
        return False
    if rows > FP32_ROWS and not half_ptr:
        f32_to_f16(x_ptr, spare_ptr, rows * width, stream=stream, runtime=runtime)
        half_ptr = spare_ptr
    # The dense ones first: as the last groups they would run alone.
    resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)(
        half_ptr or x_ptr, sorted(parts, key=lambda part: not part[3]), rows=rows, in_features=width,
        f16=bool(half_ptr), stream=stream, runtime=runtime)
    return True


__all__ = ["few_rows", "few_rows_enabled", "launch_few_rows"]
