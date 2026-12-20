"""WMMA causal flash prefill attention for 16/2/256 Qwen3.5 MoE layers."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("flash_prefill_wmma.hip")
_OUTPUT_NAME = "flash_prefill_wmma.so"
_SYMBOL = "hipengine_flash_prefill_wmma_bf16_head_major"

SUPPORTED_GEOMETRY = (16, 2, 256)
TOKEN_BLOCK = 8
RETURN_CODES = {
    1: "q, k_cache, v_cache and out must be non-zero",
    2: "rows must be positive, start non-negative, and capacity >= start + rows",
    3: "WMMA flash prefill requires (num_q_heads, num_kv_heads, head_dim) == (16, 2, 256)",
    4: "kernel launch failed",
}


class FlashPrefillWmmaUnsupported(Exception):
    """The WMMA flash prefill kernel cannot execute this shape."""


def plan_flash_prefill_wmma_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="flash_prefill_wmma",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_flash_prefill_wmma(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
) -> ctypes.CDLL | BuildArtifact:
    return build_hip(
        sources=[_SOURCE],
        family="flash_prefill_wmma",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def flash_prefill_wmma_admits(
    *,
    rows: int,
    start: int,
    capacity: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> str | None:
    """Return why this shape is refused, or ``None`` when admitted."""

    if int(rows) <= 0 or int(start) < 0 or int(capacity) < int(start) + int(rows):
        return RETURN_CODES[2]
    if (int(num_q_heads), int(num_kv_heads), int(head_dim)) != SUPPORTED_GEOMETRY:
        return RETURN_CODES[3]
    return None


def qwen35_flash_prefill_wmma_bf16_token_major(*args, **kwargs) -> None:
    """Attend an identity-mapped [token, kv_head, dim] BF16 slot."""
    _launch("hipengine_flash_prefill_wmma_bf16_token_major", *args, **kwargs)


def qwen35_flash_prefill_wmma_bf16_head_major(*args, **kwargs) -> None:
    """Attend contiguous head-major BF16 scratch."""
    _launch(_SYMBOL, *args, **kwargs)


def _launch(
    symbol: str,
    q_ptr: int,
    key_cache_ptr: int,
    value_cache_ptr: int,
    out_ptr: int,
    *,
    rows: int,
    start: int,
    capacity: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scale: float,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Validate geometry before launching either cache layout."""

    miss = flash_prefill_wmma_admits(
        rows=rows,
        start=start,
        capacity=capacity,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
    )
    if miss is not None:
        raise FlashPrefillWmmaUnsupported(miss)
    for name, pointer in (
        ("q_ptr", q_ptr),
        ("key_cache_ptr", key_cache_ptr),
        ("value_cache_ptr", value_cache_ptr),
        ("out_ptr", out_ptr),
    ):
        if int(pointer) <= 0:
            raise ValueError(RETURN_CODES[1])
    library = library or build_flash_prefill_wmma(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    code = fn(
        int(q_ptr),
        int(key_cache_ptr),
        int(value_cache_ptr),
        int(out_ptr),
        int(rows),
        int(start),
        int(capacity),
        float(scale),
        int(stream),
    )
    if code != 0:
        raise FlashPrefillWmmaUnsupported(
            f"WMMA flash prefill refused the launch: {RETURN_CODES.get(code, code)}"
        )


def register_flash_prefill_wmma_kernels(*, replace: bool = True) -> None:
    register(
        KernelKey(
            "hip_gfx1100",
            "full_attn_prefill",
            "gguf_qwen35",
            "flash_prefill_wmma_bf16_head_major",
        ),
        qwen35_flash_prefill_wmma_bf16_head_major,
        replace=replace,
    )


register_flash_prefill_wmma_kernels()

__all__ = [
    "FlashPrefillWmmaUnsupported",
    "RETURN_CODES",
    "SUPPORTED_GEOMETRY",
    "TOKEN_BLOCK",
    "build_flash_prefill_wmma",
    "flash_prefill_wmma_admits",
    "plan_flash_prefill_wmma_build",
    "qwen35_flash_prefill_wmma_bf16_head_major",
    "register_flash_prefill_wmma_kernels",
]
