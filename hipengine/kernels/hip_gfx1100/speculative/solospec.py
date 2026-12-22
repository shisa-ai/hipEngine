"""Raw-pointer SoloSpec LoRA delta kernels (BF16 activation, F32 LoRA weights)."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("solospec.hip")
_OUTPUT_NAME = "solospec_lora.so"
_SYMBOL_DOWN = "hipengine_solospec_lora_down_bf16_f32"
_SYMBOL_UP = "hipengine_solospec_lora_up_add_bf16"
_SYMBOL_DELTA = "hipengine_solospec_lora_delta_bf16"
_P = ctypes.c_void_p
_I64 = ctypes.c_int64
_F = ctypes.c_float
_DOWN_ARGS = (_P, _P, _P, _I64, _I64, _I64, _P)
_UP_ARGS = (_P, _P, _P, _I64, _I64, _I64, _F, _P)
_DELTA_ARGS = (_P, _P, _P, _P, _P, _I64, _I64, _I64, _I64, _F, _P)

_LIBRARY: ctypes.CDLL | None = None


def plan_solospec_lora_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="solospec_lora",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_solospec_lora(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="solospec_lora",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def _library() -> ctypes.CDLL:
    global _LIBRARY
    if _LIBRARY is None:
        _LIBRARY = build_solospec_lora(load=True)
    return _LIBRARY


def solospec_lora_workspace_nbytes(rows: int, rank: int) -> int:
    if int(rows) <= 0 or int(rank) <= 0:
        raise ValueError("rows and rank must be positive")
    return int(rows) * int(rank) * 4


def _validate_common(rows: int, in_features: int, out_features: int, rank: int) -> None:
    if min(int(rows), int(in_features), int(out_features), int(rank)) <= 0:
        raise ValueError("SoloSpec LoRA dimensions must be positive")


def solospec_lora_down_bf16_f32(
    x_ptr: int,
    a_ptr: int,
    h_ptr: int,
    rows: int,
    in_features: int,
    rank: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if min(int(x_ptr), int(a_ptr), int(h_ptr)) <= 0:
        raise ValueError("SoloSpec LoRA down pointers must be non-zero")
    _validate_common(rows, in_features, 1, rank)
    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_DOWN, _DOWN_ARGS, ctypes.c_int)
    err = fn(x_ptr, a_ptr, h_ptr, rows, in_features, rank, stream)
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def solospec_lora_up_add_bf16(
    h_ptr: int,
    b_ptr: int,
    y_ptr: int,
    rows: int,
    rank: int,
    out_features: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if min(int(h_ptr), int(b_ptr), int(y_ptr)) <= 0:
        raise ValueError("SoloSpec LoRA up pointers must be non-zero")
    _validate_common(rows, 1, out_features, rank)
    if not float(scale) == float(scale):
        raise ValueError("SoloSpec LoRA scale must be finite")
    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_UP, _UP_ARGS, ctypes.c_int)
    err = fn(h_ptr, b_ptr, y_ptr, rows, rank, out_features, float(scale), stream)
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def solospec_lora_delta_bf16(
    x_ptr: int,
    a_ptr: int,
    b_ptr: int,
    y_ptr: int,
    h_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    rank: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply ``y += scale * B @ (A @ x)`` in place (BF16 rows, F32 LoRA weights)."""

    if min(int(x_ptr), int(a_ptr), int(b_ptr), int(y_ptr), int(h_ptr)) <= 0:
        raise ValueError("SoloSpec LoRA delta pointers must be non-zero")
    _validate_common(rows, in_features, out_features, rank)
    if not float(scale) == float(scale):
        raise ValueError("SoloSpec LoRA scale must be finite")
    library = library or _library()
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, _SYMBOL_DELTA, _DELTA_ARGS, ctypes.c_int)
    err = fn(
        x_ptr, a_ptr, b_ptr, y_ptr, h_ptr,
        rows, in_features, out_features, rank, float(scale), stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def register_solospec_lora_kernels(*, replace: bool = True) -> None:
    for backend in ("hip_gfx1100", "hip_gfx1151"):
        register(
            KernelKey(backend, "solospec_lora", "bf16_f32w", "delta_add"),
            solospec_lora_delta_bf16,
            replace=replace,
        )


register_solospec_lora_kernels()


__all__ = [
    "build_solospec_lora",
    "plan_solospec_lora_build",
    "register_solospec_lora_kernels",
    "solospec_lora_delta_bf16",
    "solospec_lora_down_bf16_f32",
    "solospec_lora_up_add_bf16",
    "solospec_lora_workspace_nbytes",
]
