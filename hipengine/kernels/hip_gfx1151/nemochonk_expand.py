"""ctypes launchers for NemoChonk expanded-weight BF16 tile products."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_V = ctypes.c_void_p
_I = ctypes.c_int
_S = ctypes.c_void_p

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_FUNCTIONS: dict[tuple[str, str], object] = {}


def build_nemochonk_expand(target_arch: str = "gfx1151") -> ctypes.CDLL:
    library = _LIBRARIES.get(target_arch)
    if library is None:
        library = build_hip(
            sources=[Path(__file__).with_suffix(".hip")],
            family="nemochonk_expand",
            target_arch=target_arch,
            extra_flags=("-ffp-contract=off",),
        )
        _LIBRARIES[target_arch] = library
    return library


def nemochonk_lowp_expand(
    values_ptr: int,
    scales_ptr: int,
    dst_ptr: int,
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    lib = library or build_nemochonk_expand("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_expand")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_expand",
            (_V, _V, _V, _I, _I, _I, _S),
            ctypes.c_int,
        )
    # n is the weight row count (out_features), k the input width.
    status = fn(
        values_ptr,
        scales_ptr,
        dst_ptr,
        int(out_features),
        int(in_features),
        int(bits),
        int(stream),
    )
    if status:
        (runtime or get_hip_runtime()).check(status)


def nemochonk_bf16_tile_product(
    x_ptr: int,
    w_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    rows_tile: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    if rows_tile not in (128, 256):
        raise ValueError("rows_tile must be 128 or 256")
    lib = library or build_nemochonk_expand("gfx1151")
    key = (id(lib), "hipengine_nemochonk_bf16_tile_product")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_bf16_tile_product",
            (_V, _V, _V, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        w_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(rows_tile),
        int(stream),
    )
    if status:
        (runtime or get_hip_runtime()).check(status)


def nemochonk_bf16_pack_input(
    x_ptr: int,
    dst_ptr: int,
    rows: int,
    in_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    lib = library or build_nemochonk_expand("gfx1151")
    key = (id(lib), "hipengine_nemochonk_bf16_pack_input")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_bf16_pack_input",
            (_V, _V, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(x_ptr, dst_ptr, int(rows), int(in_features), int(stream))
    if status:
        (runtime or get_hip_runtime()).check(status)


def nemochonk_bf16_tile_product_packed(
    xp_ptr: int,
    w_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    rows_tile: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    if rows_tile not in (128, 256):
        raise ValueError("rows_tile must be 128 or 256")
    lib = library or build_nemochonk_expand("gfx1151")
    key = (id(lib), "hipengine_nemochonk_bf16_tile_product_packed")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_bf16_tile_product_packed",
            (_V, _V, _V, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        xp_ptr,
        w_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(rows_tile),
        int(stream),
    )
    if status:
        (runtime or get_hip_runtime()).check(status)


def nemochonk_bf16_tile_product_packed_act(
    xp_ptr: int,
    w_ptr: int,
    out_packed_ptr: int,
    activation_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    lib = library or build_nemochonk_expand("gfx1151")
    key = (id(lib), "hipengine_nemochonk_bf16_tile_product_packed_act")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_bf16_tile_product_packed_act",
            (_V, _V, _V, _V, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        xp_ptr,
        w_ptr,
        out_packed_ptr,
        activation_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(stream),
    )
    if status:
        (runtime or get_hip_runtime()).check(status)
