"""Dense GGUF prefill GEMM with 256 x 256 output tiles (gfx1151).

FP16 activations, weights rounded to FP16, FP32 accumulation in K16 order and
BF16 output: the arithmetic of the FP16-input T16 and cooperative IQ owners.
See ``gguf_tile256_prefill.hip`` for the tile structure and its MIT provenance.
"""

from __future__ import annotations

import ctypes
from functools import partial
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime

_SOURCE = Path(__file__).with_suffix(".hip")
_FAMILY = "gguf_tile256_prefill"
_SYMBOL = "hipengine_gguf_tile256_prefill_fp16_in_bf16_out"
_ARGS = (ctypes.c_void_p,) * 3 + (ctypes.c_int64,) * 3 + (ctypes.c_int, ctypes.c_void_p)
_PAIR_SYMBOL = "hipengine_gguf_tile256_prefill_pair_silu_fp16_in_bf16_out"
_PAIR_ARGS = (
    (ctypes.c_void_p,) * 4 + (ctypes.c_int64,) * 3 + (ctypes.c_int,) * 2 + (ctypes.c_void_p,)
)
SOURCES = {
    "gguf_iq4_xs": 0,
    "gguf_iq4_nl": 1,
    "gguf_q4_k_t16_v1": 2,
    "gguf_q5_k_t16_v1": 3,
}
VARIANT = "dense_tile256_prefill_fp16_in_bf16_out"

def plan_gguf_tile256_prefill_build(**kwargs) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family=_FAMILY,
        target_arch="gfx1151",
        profile=kwargs.pop("profile", "prefill"),
        **kwargs,
    )


def build_gguf_tile256_prefill(*, profile: ProfileName = "prefill", **kwargs):
    return build_hip(
        sources=[_SOURCE], family=_FAMILY, target_arch="gfx1151", profile=profile, **kwargs
    )


_LIBRARY: ctypes.CDLL | None = None


def _default_library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = build_gguf_tile256_prefill(load=True)
    return _LIBRARY


def gguf_tile256_prefill(
    x_ptr: int,
    weights_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    quant: str,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    **_ignored,
) -> None:
    """Project FP16 rows ``x`` through one dense quantized matrix."""

    if min(int(x_ptr), int(weights_ptr), int(out_ptr)) <= 0:
        raise ValueError("tile256 prefill pointers must be non-zero")
    if min(int(rows), int(in_features), int(out_features)) <= 0:
        raise ValueError("tile256 prefill dimensions must be positive")
    if int(in_features) % 256:
        raise ValueError("tile256 prefill in_features must be a multiple of 256")
    if quant.endswith("_t16_v1") and int(out_features) % 16:
        raise ValueError("tile256 prefill T16 out_features must be a multiple of 16")
    del library  # One translation unit per family; callers pass another family's handle.
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(_default_library(), _SYMBOL, _ARGS, ctypes.c_int)
    status = fn(
        x_ptr, weights_ptr, out_ptr, rows, in_features, out_features, SOURCES[quant], stream
    )
    if int(status) != HIP_SUCCESS:
        runtime.check(int(status))


def gguf_tile256_prefill_pair_silu(
    x_ptr: int,
    gate_ptr: int,
    up_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    gate_quant: str,
    up_quant: str,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Write ``silu(x @ gate) * (x @ up)`` for FP16 rows ``x``."""

    if min(int(x_ptr), int(gate_ptr), int(up_ptr), int(out_ptr)) <= 0:
        raise ValueError("tile256 prefill pointers must be non-zero")
    if min(int(rows), int(in_features), int(out_features)) <= 0:
        raise ValueError("tile256 prefill dimensions must be positive")
    if int(in_features) % 256 or int(out_features) % 16:
        raise ValueError("tile256 prefill pair needs in_features % 256 == 0 and out_features % 16 == 0")
    del library
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(_default_library(), _PAIR_SYMBOL, _PAIR_ARGS, ctypes.c_int)
    status = fn(
        x_ptr, gate_ptr, up_ptr, out_ptr, rows, in_features, out_features,
        SOURCES[gate_quant], SOURCES[up_quant], stream,
    )
    if int(status) != HIP_SUCCESS:
        runtime.check(int(status))


PAIR_LAUNCHERS = {
    f"{gate}+{up}": partial(gguf_tile256_prefill_pair_silu, gate_quant=gate, up_quant=up)
    for gate in SOURCES
    for up in SOURCES
}
LAUNCHERS = {quant: partial(gguf_tile256_prefill, quant=quant) for quant in SOURCES}
