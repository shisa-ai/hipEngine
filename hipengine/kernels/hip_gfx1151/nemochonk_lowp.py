"""ctypes launcher for NemoChonk low-bit packed G32 GEMV."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

_V = ctypes.c_void_p
_I = ctypes.c_int
_S = ctypes.c_void_p

# Output rows that a wave computes for a single input row. Two saturate the memory of gfx1100.
_SINGLE_COLS = {"gfx1100": 2}

_LIBRARIES: dict[str, ctypes.CDLL] = {}
_FUNCTIONS: dict[tuple[str, str], object] = {}


def build_nemochonk_lowp(target_arch: str = "gfx1151") -> ctypes.CDLL:
    library = _LIBRARIES.get(target_arch)
    if library is None:
        library = build_hip(
            sources=[Path(__file__).with_suffix(".hip")],
            family="nemochonk_lowp",
            target_arch=target_arch,
            extra_flags=("-ffp-contract=off", f"-DNEMO_LOWP_SINGLE_COLS={_SINGLE_COLS.get(target_arch, 1)}"),
        )
        _LIBRARIES[target_arch] = library
    return library


def nemochonk_lowp_gemv(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    bits: int,
    out_f32: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Launch a Q4/Q5/Q6/Q8 G32 BF16-input GEMV (BF16 or FP32 output)."""

    if bits not in (4, 5, 6, 8):
        raise ValueError("bits must be 4, 5, 6, or 8")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in_features and out_features must be positive")
    if in_features % 128 != 0:
        raise ValueError("in_features must be divisible by 128")
    if rows > 8:
        raise ValueError("rows must be at most 8 for the lowp GEMV")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_gemv")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_gemv",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        values_ptr,
        scales_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(bits),
        1 if out_f32 else 0,
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


def nemochonk_pack_g32(
    src_ptr: int,
    low_ptr: int,
    extra_ptr: int,
    scales_ptr: int,
    rows: int,
    cols: int,
    *,
    bits: int,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Pack a BF16 source chunk into Q4/Q5/Q6/Q8 G32 on the GPU."""

    if bits not in (4, 5, 6, 8):
        raise ValueError("bits must be 4, 5, 6, or 8")
    if rows <= 0 or cols <= 0:
        raise ValueError("rows and cols must be positive")
    if rows % 32 != 0:
        raise ValueError("rows must be divisible by 32")
    if cols % 128 != 0:
        raise ValueError("cols must be divisible by 128")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_pack_g32")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_pack_g32",
            (_V, _V, _V, _V, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        src_ptr,
        low_ptr,
        extra_ptr,
        scales_ptr,
        int(rows),
        int(cols),
        int(bits),
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


def nemochonk_lowp_prefill(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Launch the Q4/Q5/Q6 G32 packed-weight WMMA prefill (BF16 output)."""

    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in_features and out_features must be positive")
    if in_features % 128 != 0 or out_features % 128 != 0:
        raise ValueError("in_features and out_features must be divisible by 128")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_prefill")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_prefill",
            (_V, _V, _V, _V, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        values_ptr,
        scales_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(bits),
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


def nemochonk_lowp_prefill64(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Launch the 128x64 G32 packed-weight WMMA prefill tile."""

    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in_features and out_features must be positive")
    if in_features % 128 != 0 or out_features % 64 != 0:
        raise ValueError("in_features must be divisible by 128 and out_features by 64")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_prefill64")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_prefill64",
            (_V, _V, _V, _V, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        values_ptr,
        scales_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(bits),
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


def nemochonk_lowp_prefill512(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    bits: int = 4,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Launch the 512-thread G32 packed-weight WMMA prefill tile."""

    if bits not in (4, 5, 6):
        raise ValueError("bits must be 4, 5, or 6")
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or out_features <= 0:
        raise ValueError("in_features and out_features must be positive")
    if in_features % 128 != 0 or out_features % 128 != 0:
        raise ValueError("in_features and out_features must be divisible by 128")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_prefill512")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_prefill512",
            (_V, _V, _V, _V, _I, _I, _I, _I, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        values_ptr,
        scales_ptr,
        out_ptr,
        int(rows),
        int(out_features),
        int(in_features),
        int(bits),
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


def nemochonk_lowp_prefill_q4(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    nemochonk_lowp_prefill(
        x_ptr,
        values_ptr,
        scales_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        bits=4,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def nemochonk_lowp_draft_argmax(
    x_ptr: int,
    values_ptr: int,
    scales_ptr: int,
    prior_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    prefix: int,
    tail_count: int,
    prefix_logits_ptr: int,
    tail_ids_ptr: int,
    tail_scores_ptr: int,
    out_ids_ptr: int,
    out_probs_ptr: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime=None,
) -> None:
    """Run the banded Q4 draft head (prefix full + one candidate per band).

    ``out_probs_ptr`` takes each winner's softmax probability among the scored rows.
    """

    if rows <= 0 or rows > 8:
        raise ValueError("rows must be in 1..8")
    if in_features <= 0 or in_features % 128 != 0:
        raise ValueError("in_features must be divisible by 128")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    if prefix <= 0 or prefix % 32 != 0 or prefix >= out_features:
        raise ValueError("prefix must be a positive multiple of 32 below vocab")
    if out_features - prefix != tail_count * 32:
        raise ValueError("tail_count must match (vocab - prefix) / 32")
    if not all((prefix_logits_ptr, tail_ids_ptr, tail_scores_ptr, out_ids_ptr)):
        raise ValueError("draft scratch/output pointers must be non-zero")
    lib = library or build_nemochonk_lowp("gfx1151")
    key = (id(lib), "hipengine_nemochonk_lowp_draft_argmax")
    fn = _FUNCTIONS.get(key)
    if fn is None:
        fn = _FUNCTIONS[key] = signed_kernel_fn(
            lib,
            "hipengine_nemochonk_lowp_draft_argmax",
            (_V, _V, _V, _V, _I, _I, _I, _I, _I, _V, _V, _V, _V, _V, _S),
            ctypes.c_int,
        )
    status = fn(
        x_ptr,
        values_ptr,
        scales_ptr,
        prior_ptr,
        int(rows),
        int(in_features),
        int(out_features),
        int(prefix),
        int(tail_count),
        prefix_logits_ptr,
        tail_ids_ptr,
        tail_scores_ptr,
        out_ids_ptr,
        out_probs_ptr,
        int(stream),
    )
    if status:
        runtime = runtime or get_hip_runtime()
        runtime.check(status)


__all__ = [
    "build_nemochonk_lowp",
    "nemochonk_lowp_gemv",
    "nemochonk_pack_g32",
    "nemochonk_lowp_draft_argmax",
]
