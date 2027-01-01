"""Products with raw GGUF Q8_0 matrices in the kernels that all models share.

Up to eight rows run with a wave for each output feature, which reads the weights as fast as the memory gives them.
Prompts run in tiles on the matrix units. Their activations are copied to FP16 rows that start off the multiples of
4 KiB, where tiles that read one column range of many rows would find them all in a few sets of the caches.

They belong to production plans. Whatever does not fit here is left to the other kernels for raw weights.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.hip_gfx1100.linear.f16_mirror import ROW_PAD
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_register_tiles as tiles
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as wave
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.loading.qwen35_gguf_materialize import LAYOUT_RAW_GGUF
from hipengine.runtime.gguf_launch_policy import launch_decision_owner

QUANT = "gguf_q8_0"


def _kernel(backend: str, layer: str, variant: str) -> Any:
    key = KernelKey(backend, layer, QUANT, variant)
    return resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant) if is_registered(key) else None


def takes_raw_q8_0(weights: Sequence[Any], *, rows: int, width: int, backend: str | None = None) -> bool:
    """Whether products of BF16 rows with these weights to BF16 are for the kernels here."""

    owner = launch_decision_owner()
    if owner is None or not owner.production or any(
            weight.spec.quant_key != QUANT or weight.spec.layout != LAYOUT_RAW_GGUF for weight in weights):
        return False
    target = str(backend or weights[0].backend)
    if wave.supports(rows, width):
        return _kernel(target, "linear_set", wave.BF16_SET_VARIANT) is not None
    return _kernel(target, "linear", tiles.REGISTER_TILES_VARIANT) is not None and all(
        tiles.supports(rows, width, int(weight.spec.source.shape[0])) for weight in weights)


def launch_raw_q8_0(
    products: Sequence[tuple[Any, int, int]], x_ptr: int, *, rows: int, width: int, activation: str, output: str,
    backend: str | None = None, stream: int = 0, runtime: Any = None, record: Any = None,
) -> bool:
    """Multiply the same rows with each ``(weight, out, out_features)``. False, and nothing done, where it is not for these.

    ``activation`` and ``output`` are ``"bf16"`` or ``"f32"``. ``record`` hears of every launch by the key of its kernel,
    once for a set of matrices, with the outputs of all of them.
    """

    owner = launch_decision_owner()
    if owner is None or not owner.production:
        return False
    for weight, _, _ in products:
        if weight.spec.quant_key != QUANT or weight.spec.layout != LAYOUT_RAW_GGUF:
            return False
    target = str(backend or products[0][0].backend)
    raw = [(int(weight.allocation("raw").tensor.ptr), int(out), int(features)) for weight, out, features in products]
    runtime, how = runtime or get_hip_runtime(), {"stream": stream}

    def note(layer: str, variant: str, outputs: Sequence[int]) -> None:
        if record is not None:
            for features in outputs:  # Of one launch each.
                record(backend=target, layer=layer, quant=QUANT, variant=variant, abi="raw", rows=rows, in_features=width,
                       out_features=features, activation_dtype=activation, output_dtype=output)

    apart = [features for _, _, features in raw]

    form = f"{activation}_{output}"
    if wave.supports(rows, width):
        if 1 < len(raw) <= wave.MOST_PARTS and form == "bf16_bf16":
            kernel = _kernel(target, "linear_set", wave.BF16_SET_VARIANT)
            if kernel is None:
                return False
            kernel(x_ptr, [(*part, False) for part in raw], rows=rows, in_features=width, runtime=runtime, **how)
            note("linear_set", wave.BF16_SET_VARIANT, [sum(apart)])
            return True
        kernel = _kernel(target, "linear", wave.variant(form)) if form in wave.FORMS else None
        if kernel is None:
            return False
        for pointer, out, features in raw:
            kernel(x_ptr, pointer, out, rows, width, features, runtime=runtime, **how)
        note("linear", wave.variant(form), apart)
        return True
    if form != "bf16_bf16" or not all(tiles.supports(rows, width, features) for _, _, features in raw):
        return False
    product = _kernel(target, "linear", tiles.REGISTER_TILES_VARIANT)
    copy = _kernel(target, "activation_rows", tiles.ROWS_VARIANT)
    if product is None or copy is None:
        return False
    stride = width + ROW_PAD
    image, scales = owner.activation_rows.room(rows, stride, stream=stream, runtime=runtime)
    copy(x_ptr, image, scales, rows, width, stride, runtime=runtime, **how)
    for pointer, out, features in raw:
        product(image, pointer, out, rows, width, features, x_stride=stride, bf16_out=True, scales_ptr=scales,
                runtime=runtime, **how)
    note("linear", tiles.REGISTER_TILES_VARIANT, apart)
    return True


__all__ = ["launch_raw_q8_0", "takes_raw_q8_0"]
