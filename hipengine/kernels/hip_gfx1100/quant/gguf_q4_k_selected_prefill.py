"""Raw-pointer wrappers for GGUF Q4_K selected compact WMMA prefill.

P8.4 grouped/selected MoE gate+up kernel. The wrapper consumes the compact
scheduler ABI already emitted by ``qwen35_moe_group_count/prefix``,
``qwen35_moe_group_scatter_gather``, and ``qwen35_moe_wmma_tile_map``:

``x[compact_rows, in_features]``, ``expert_start_compact[E+1]``,
``expert_start_wmma[E+1]``, ``tile_expert[wmma_total_rows/16]``, raw rank-3
Q4_K expert weights ``[E, out_features, raw_bytes_per_row]``, and one
row-major concatenated output ``[compact_rows, out_features_a+out_features_b]``.

No new compact-MoE ABI and no resident weight sidecar/repack are introduced;
the HIP kernel only swaps the AWQ compact WMMA inner dequant loop for raw GGUF
``block_q4_K`` decoding.
"""

from __future__ import annotations

import ctypes
from hashlib import sha256
import os
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gguf_q4_k_selected_prefill.hip")
_OUTPUT_NAME = "gguf_q4_k_selected_prefill.so"
_TOKEN_PACK_HEADER_TAG = sha256(_SOURCE.with_name("gguf_k_token_activation.h").read_bytes()).hexdigest()
Q4K_REPAIR_WAVE32_VARIANT = "selected_dual_sparse_exact_repair_k2048_wave32_bf16"
Q4K_RISK_TOKEN_PACKED_VARIANT = "selected_dual_wmma_iu8_risk_token_packed_bf16"
_SYMBOL_GROUPED_ROW8_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out"
)
_SYMBOL_GROUPED_ROW8_OUT4_AMORTIZED_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_amortized_bundle_bf16_bf16_out"
)
_SYMBOL_GROUPED_ROW8_OUT4_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out"
)
_SYMBOL_GROUPED_ROW8_OUT4_EXPERTGRID64_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out"
)
_SYMBOL_GROUPED_ROW8_OUT4_EXPERTGRID64_M1_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out"
)
_SYMBOL_DUAL_BF16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out"
_SYMBOL_DUAL_COMP_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_comp_bf16_bf16_out"
)
_SYMBOL_IU8_BF16 = "hipengine_gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out"
_SYMBOL_IU8_RISK_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out"
)
_SYMBOL_SPARSE_EXACT_REPAIR_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_sparse_exact_repair_bf16"
)
_SYMBOL_RISK_BITMAP = "hipengine_gguf_q4_k_selected_dual_risk_bitmap"
_SYMBOL_ROW_BITMAP_REPAIR_BF16 = (
    "hipengine_gguf_q4_k_selected_dual_row_bitmap_repair_bf16"
)
_SYMBOL_DUAL_FP16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out"
_SYMBOL_HOT_BF16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out"
_SYMBOL_HOT_FP16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out"
_SYMBOL_SIDEMETA_BF16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out"
_SYMBOL_SIDEMETA_FP16 = "hipengine_gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out"
_Q4_K_BLOCK = 256
_ALLOWED_TILES = {(16, 16), (32, 16), (16, 32), (32, 32), (64, 16), (64, 32)}
_ENV_TILE_M = "HIPENGINE_GGUF_Q4_K_SELECTED_WMMA_TILE_M"
_ENV_TILE_N = "HIPENGINE_GGUF_Q4_K_SELECTED_WMMA_TILE_N"
_ENV_LAUNCH_BOUNDS = "HIPENGINE_GGUF_SELECTED_WMMA_LAUNCH_BOUNDS"


def plan_gguf_q4_k_selected_prefill_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "prefill",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="gguf_q4_k_selected_prefill",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=_extra_flags(),
        output_name=_OUTPUT_NAME,
    )


def build_gguf_q4_k_selected_prefill(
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
        family="gguf_q4_k_selected_prefill",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=_extra_flags(),
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def q4_k_predecode_scale_min_sidemeta(raw: object) -> object:
    """Predecode GGUF Q4_K per-block scale/min metadata to float32.

    ``raw`` must have shape ``[..., row_bytes]`` where ``row_bytes`` is a
    multiple of the Q4_K block size (144 bytes). The returned array has shape
    ``[..., blocks_per_row, 8, 2]`` with the last dimension ``(scale, min)``.
    The quant nibbles remain in the raw weight tensor; this sidecar only removes
    the d/dmin + packed-scale bitfield decode from the WMMA inner loop.
    """

    import numpy as np

    arr = np.ascontiguousarray(raw, dtype=np.uint8)
    if arr.ndim < 1 or arr.shape[-1] % 144 != 0:
        raise ValueError("raw Q4_K side metadata input must end in row_bytes divisible by 144")
    blocks_per_row = arr.shape[-1] // 144
    blocks = arr.reshape(*arr.shape[:-1], blocks_per_row, 144)
    d_bits = blocks[..., 0].astype(np.uint16) | (blocks[..., 1].astype(np.uint16) << 8)
    dmin_bits = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    d = d_bits.view(np.float16).astype(np.float32)
    dmin = dmin_bits.view(np.float16).astype(np.float32)
    packed = blocks[..., 4:16]
    scale = np.empty((*arr.shape[:-1], blocks_per_row, 8), dtype=np.uint8)
    mins = np.empty_like(scale)
    scale[..., 0:4] = packed[..., 0:4] & np.uint8(0x3F)
    mins[..., 0:4] = packed[..., 4:8] & np.uint8(0x3F)
    for idx in range(4):
        scale[..., 4 + idx] = (packed[..., 8 + idx] & np.uint8(0x0F)) | (
            (packed[..., idx] >> np.uint8(2)) & np.uint8(0x30)
        )
        mins[..., 4 + idx] = (packed[..., 8 + idx] >> np.uint8(4)) | (
            (packed[..., 4 + idx] >> np.uint8(2)) & np.uint8(0x30)
        )
    out = np.empty((*arr.shape[:-1], blocks_per_row, 8, 2), dtype=np.float16)
    out[..., 0] = (d[..., None] * scale.astype(np.float32)).astype(np.float16)
    out[..., 1] = (dmin[..., None] * mins.astype(np.float32)).astype(np.float16)
    return np.ascontiguousarray(out)


def _extra_flags() -> tuple[str, ...]:
    flags = ("-mcumode", f"-DGGUF_K_TOKEN_PACK_HEADER_TAG={_TOKEN_PACK_HEADER_TAG}")
    value = os.environ.get(_ENV_LAUNCH_BOUNDS)
    if not value:
        return flags
    min_blocks = int(value)
    if min_blocks not in {1, 2, 4, 8}:
        raise ValueError(f"{_ENV_LAUNCH_BOUNDS} must be one of 1, 2, 4, 8")
    return (*flags, f"-DHIPENGINE_SELECTED_WMMA_LAUNCH_BOUNDS={min_blocks}")


def gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    output_row_stride: int = 0,
    expert_stride_rows: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the exact grouped row-batched BF16 Q4_K gate+up kernel.

    ``output_row_stride`` and ``expert_stride_rows`` are both zero for the
    two-tensor layout, where each half is its own allocation and its row stride
    is its own width. A fused ``gate_up`` tensor stores both halves in one
    allocation, so it passes the fused width (``2 * out_features``) for both
    while each half still indexes from its own origin.
    """

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    for value, name in (
        (output_row_stride, "output_row_stride"),
        (expert_stride_rows, "expert_stride_rows"),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_ROW8_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        output_row_stride,
        expert_stride_rows,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    output_row_stride: int = 0,
    expert_stride_rows: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the exact grouped Q4_K gate+up kernel with amortized input reads.

    Same arithmetic and same arguments as
    :func:`gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out`, but each
    CTA covers four output columns of one expert and reuses the input row batch
    across them instead of re-reading it once per column. The stride arguments
    carry the same meaning. ``in_features`` must not exceed 4096, the largest
    width whose block metadata fits the kernel's shared slab.
    """

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    for value, name in (
        (output_row_stride, "output_row_stride"),
        (expert_stride_rows, "expert_stride_rows"),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    if in_features > 4096:
        raise ValueError("in_features must not exceed 4096")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_ROW8_OUT4_AMORTIZED_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        output_row_stride,
        expert_stride_rows,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


_SYMBOL_Q5_K_GROUPED_ROW8_OUT4_AMORTIZED_BF16 = (
    "hipengine_gguf_q5_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out"
)


def gguf_q5_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    output_row_stride: int = 0,
    expert_stride_rows: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the exact grouped Q5_K gate+up kernel with amortized input reads.

    The Q5_K counterpart of
    :func:`gguf_q4_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out`:
    the same kernel and the same 128-thread tree per output, with each weight's
    fifth bit taken from the block's ``qh`` slab and Q5_K's 176-byte superblock
    stride in place of Q4_K's 144.

    Measured bit-identical to two selected-GEMV calls at Gemma's fused gate_up
    geometry (8192 compact rows, 128 experts, in 2816, out 704 per half): 0 of
    5767168 elements differ in either half. It is also 1.55x faster there --
    50.29 ms against 77.97 ms -- which is what lets the two layers whose experts
    are Q5_K leave the per-row selected path.
    """

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    for value, name in (
        (output_row_stride, "output_row_stride"),
        (expert_stride_rows, "expert_stride_rows"),
    ):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q5_K block size 256")
    if in_features > 4096:
        raise ValueError("in_features must not exceed 4096")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_Q5_K_GROUPED_ROW8_OUT4_AMORTIZED_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        output_row_stride,
        expert_stride_rows,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch exact grouped row8/output4 BF16 Q4_K gate+up."""

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_ROW8_OUT4_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    _bundle: bool = False,
    _pair: bool = False,
) -> None:
    """Launch exact row8/output4 Q4_K over a fixed 64-CTA expert grid."""

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, (
        "hipengine_gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out"
        if _pair else
        "hipengine_gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out"
        if _bundle else _SYMBOL_GROUPED_ROW8_OUT4_EXPERTGRID64_BF16))
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out(*args, **kwargs):
    gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out(
        *args, **kwargs, _bundle=True)


def gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out(*args, **kwargs):
    gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out(
        *args, **kwargs, _pair=True)


def gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out(
    x_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    output_a_ptr: int,
    output_b_ptr: int,
    compact_rows: int,
    num_experts: int,
    in_features: int,
    out_features: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the PF-3 M1 candidate: PAIR=false row8/output4 Q4_K on the
    fixed 64-CTA expert grid (strict fallback:
    ``..._expertgrid64_bf16_bf16_out`` stays production and untouched)."""

    for value, name in (
        (compact_rows, "compact_rows"),
        (num_experts, "num_experts"),
        (in_features, "in_features"),
        (out_features, "out_features"),
    ):
        _check_positive(value, name)
    if in_features % _Q4_K_BLOCK:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_GROUPED_ROW8_OUT4_EXPERTGRID64_M1_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        x_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        output_a_ptr,
        output_b_ptr,
        compact_rows,
        num_experts,
        in_features,
        out_features,
        stream,
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    expert_stride_rows: int = 0,
    tile_m: int | None = None,
    tile_n: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch BF16 selected compact raw-Q4_K dual gate+up WMMA prefill.

    ``expert_stride_rows`` is zero for two separate tensors, where each half's
    expert stride is its own width, and ``2 * out_features_a`` for a fused
    ``gate_up`` tensor whose two halves share one allocation.
    """

    _launch_dual(
        _SYMBOL_DUAL_BF16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        expert_stride_rows=expert_stride_rows,
        tile_m=tile_m,
        tile_n=tile_n,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_comp_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    expert_stride_rows: int = 0,
    tile_m: int | None = None,
    tile_n: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the compensated BF16 selected compact raw-Q4_K dual WMMA prefill.

    Same contract as
    :func:`gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out`, but each
    dequantised weight is carried as an fp16 high part plus an fp16 residual and
    applied with two WMMA ops per k-tile. The represented weight is then
    accurate to ~2^-22 instead of ~2^-11, which is what the strict f32 dequant
    reference requires for a tail-free logits comparison.
    """

    _launch_dual(
        _SYMBOL_DUAL_COMP_BF16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        expert_stride_rows=expert_stride_rows,
        tile_m=tile_m,
        tile_n=tile_n,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    risk_multiplier: float,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the risk-collecting iu8-WMMA selected dual prefill.

    Identical published arithmetic to the plain iu8 kernel; outputs whose
    F32 value lies within ``risk_multiplier * (|kahan_err| +
    FLT_EPSILON * sum|term|)`` of a BF16 rounding boundary are queued by
    linear output index for the sparse exact repair pass. The caller must
    zero ``risk_count`` before every launch.
    """

    _launch_wmma_iu8_risk(
        3,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        risk_count_ptr,
        risk_indices_ptr,
        max_risks,
        risk_multiplier,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def q4_iu8_narrow_index_admissible(
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
) -> bool:
    """Admit complete signed-int32 byte ranges without touching HIP.

    Maps retain int64 entries; the leaf checks each tile's metadata before
    narrowing. Risk-buffer byte capacity is additionally checked at launch.
    """
    rows, k, a, b, experts, padded = (
        compact_rows, in_features, out_features_a, out_features_b,
        num_experts, wmma_total_rows,
    )
    limit = 2**31 - 1
    if any(v <= 0 or v > limit for v in (rows, k, a, b, experts, padded)):
        return False
    if k % 256 or a % 128 or b % 128 or padded % 16:
        return False
    if not rows <= padded <= rows + 15 * experts:
        return False
    row_bytes = (k // 256) * 144
    return all(v <= limit for v in (
        rows * k * 2,
        rows * (a + b) * 2,
        experts * a * row_bytes,
        experts * b * row_bytes,
        (experts + 1) * 8,
        (padded // 16) * 8,
    ))


def gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16(
    *args, workspace_ptr: int, sorted_lanes_ptr: int, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Use token-order BF16 input and 8 KiB of caller-owned scratch per token."""
    _launch_wmma_iu8_risk(
        3, *args, stream=stream, library=library, runtime=runtime,
        token_pack=(workspace_ptr, sorted_lanes_ptr),
    )


def gguf_q4_k_selected_dual_wmma_iu8_risk_narrow_prefill_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    risk_multiplier: float,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Diagnostic checked-index 3-plane16-row sibling; int64 host ABI."""
    _launch_wmma_iu8_risk(
        3, x_ptr, expert_start_compact_ptr, expert_start_wmma_ptr,
        tile_expert_ptr, qweight_a_ptr, qweight_b_ptr, out_ptr,
        risk_count_ptr, risk_indices_ptr, max_risks, risk_multiplier,
        compact_rows, in_features, out_features_a, out_features_b,
        num_experts, wmma_total_rows,
        stream=stream, library=library, runtime=runtime, narrow_index=True,
    )


def gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    risk_multiplier: float,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the risk-collecting iu8-WMMA dual prefill at a 32-row M tile.

    Same arithmetic as the 16-row owner - each output row's K-loop order, iu8
    planes, Kahan accumulation and risk bound are unchanged - but one weight
    read now covers 32 rows, which halves the expert-weight traffic whenever an
    expert holds 16 or fewer rows per tile. ``expert_start_wmma``,
    ``tile_expert`` and ``wmma_total_rows`` must come from a 32-row tile map
    (``qwen35_moe_mmq32_tile_map``), not the 16-row ``wmma_tile_map``.
    """

    _launch_wmma_iu8_risk(
        3,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        risk_count_ptr,
        risk_indices_ptr,
        max_risks,
        risk_multiplier,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
        tile_rows=32,
    )


def gguf_q4_k_selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    risk_multiplier: float,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """#29 R13 screen: two-plane iu8-WMMA selected dual prefill.

    Same kernel, same risk criterion and repair path as the retained
    three-plane chain; fewer WMMA passes, more rows queued for the
    sparse exact repair.
    """

    _launch_wmma_iu8_risk(
        2,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        risk_count_ptr,
        risk_indices_ptr,
        max_risks,
        risk_multiplier,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_sparse_exact_repair_bf16(
    input_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    *,
    grid_blocks: int = 1024,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Repair queued at-risk iu8-WMMA selected dual outputs exactly.

    Each queued index is recomputed with the grouped pair2 parent's exact
    arithmetic and reduction tree, overwriting the published BF16 value in
    the combined gate/up output buffer.
    """

    _launch_sparse_exact_repair(
        input_ptr,
        expert_start_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        risk_count_ptr,
        risk_indices_ptr,
        max_risks,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        grid_blocks=grid_blocks,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16(
    *args, grid_blocks: int = 1024, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None, **kwargs,
) -> None:
    """Repair the K2048/N512 pair with one wave per queued output."""
    _launch_sparse_exact_repair(
        *args, grid_blocks=grid_blocks, stream=stream, library=library, runtime=runtime,
        symbol=f"hipengine_gguf_q4_k_{Q4K_REPAIR_WAVE32_VARIANT}", **kwargs,
    )


def gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch the iu8-WMMA (llama mul_mat_q class) selected dual prefill."""

    _launch_wmma_iu8(
        _SYMBOL_IU8_BF16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    sidemeta_a_ptr: int,
    sidemeta_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch P9.C5 Q4_K side-metadata dual WMMA prototype (BF16)."""

    _launch_sidemeta(
        _SYMBOL_SIDEMETA_BF16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        sidemeta_a_ptr,
        sidemeta_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    sidemeta_a_ptr: int,
    sidemeta_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch P9.C5 Q4_K side-metadata dual WMMA prototype (FP16)."""

    _launch_sidemeta(
        _SYMBOL_SIDEMETA_FP16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        sidemeta_a_ptr,
        sidemeta_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    hot_threshold: int = 64,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch P9.C4 hot/full-tile Q4_K dual prototype (BF16)."""

    _launch_hot_fulltile(
        _SYMBOL_HOT_BF16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        hot_threshold=hot_threshold,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    tile_m: int | None = None,
    tile_n: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch FP16 selected compact raw-Q4_K dual gate+up WMMA prefill."""

    _launch_dual(
        _SYMBOL_DUAL_FP16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        tile_m=tile_m,
        tile_n=tile_n,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out(
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    hot_threshold: int = 64,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Launch P9.C4 hot/full-tile Q4_K dual prototype (FP16)."""

    _launch_hot_fulltile(
        _SYMBOL_HOT_FP16,
        x_ptr,
        expert_start_compact_ptr,
        expert_start_wmma_ptr,
        tile_expert_ptr,
        qweight_a_ptr,
        qweight_b_ptr,
        out_ptr,
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
        hot_threshold=hot_threshold,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def _launch_dual(
    symbol: str,
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    expert_stride_rows: int = 0,
    tile_m: int | None,
    tile_n: int | None,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    tile_m, tile_n = _resolve_tiles(tile_m, tile_n)
    _check_common(
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
    )
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_compact_ptr),
        ctypes.c_void_p(expert_start_wmma_ptr),
        ctypes.c_void_p(tile_expert_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(wmma_total_rows),
        ctypes.c_int64(expert_stride_rows),
        ctypes.c_int64(tile_m),
        ctypes.c_int64(tile_n),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_wmma_iu8(
    symbol: str,
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
    )
    if in_features % 256 != 0:
        raise ValueError("iu8 selected dual prefill requires in_features % 256 == 0")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_compact_ptr),
        ctypes.c_void_p(expert_start_wmma_ptr),
        ctypes.c_void_p(tile_expert_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(wmma_total_rows),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_wmma_iu8_risk(
    planes: int,
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    risk_multiplier: float,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
    tile_rows: int = 16,
    narrow_index: bool = False,
    token_pack: tuple[int, int] | None = None,
) -> None:
    if narrow_index and (
        planes != 3 or tile_rows != 16
        or not q4_iu8_narrow_index_admissible(
            compact_rows, in_features, out_features_a, out_features_b,
            num_experts, wmma_total_rows,
        )
        or max_risks > (2**31 - 1) // 4
    ):
        raise ValueError("narrow iu8 risk prefill requires complete int32 byte ranges")
    _check_common(
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
    )
    if in_features % 256 != 0:
        raise ValueError("iu8 selected dual prefill requires in_features % 256 == 0")
    if int(risk_count_ptr) <= 0 or int(risk_indices_ptr) <= 0:
        raise ValueError("iu8 risk prefill requires risk counter and index buffers")
    if int(max_risks) < 0 or int(max_risks) > 2**31 - 1:
        raise ValueError("max_risks must be a non-negative int32 count")
    if not (risk_multiplier >= 0.0):
        raise ValueError("risk_multiplier must be non-negative")
    if int(tile_rows) not in (16, 32):
        raise ValueError("iu8 risk prefill tile_rows must be 16 or 32")
    if wmma_total_rows % int(tile_rows) != 0:
        # The kernel derives row_tiles by integer division, so a row count that
        # is only 16-aligned would drop every row past the last whole tile.
        raise ValueError("wmma_total_rows must be a multiple of tile_rows")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    symbol = _SYMBOL_IU8_RISK_BF16
    if token_pack is not None:
        symbol = f"hipengine_gguf_q4_k_{Q4K_RISK_TOKEN_PACKED_VARIANT}"
    elif narrow_index:
        symbol = "hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_narrow_prefill_bf16_bf16_out"
    elif planes == 2:
        symbol = "hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out"
    elif int(tile_rows) == 32:
        symbol = "hipengine_gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out"
    fn = getattr(library, symbol)
    fn.argtypes = ([ctypes.c_void_p] * 9 + [ctypes.c_int64, ctypes.c_float] +
                   [ctypes.c_int64] * 6 + [ctypes.c_void_p] * (3 if token_pack else 1))
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_compact_ptr),
        ctypes.c_void_p(expert_start_wmma_ptr),
        ctypes.c_void_p(tile_expert_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(risk_count_ptr),
        ctypes.c_void_p(risk_indices_ptr),
        ctypes.c_int64(max_risks),
        ctypes.c_float(risk_multiplier),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(wmma_total_rows),
        ctypes.c_void_p(stream),
        *(ctypes.c_void_p(ptr) for ptr in (token_pack or ())),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_sparse_exact_repair(
    input_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    risk_count_ptr: int,
    risk_indices_ptr: int,
    max_risks: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    *,
    grid_blocks: int = 1024,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
    symbol: str = _SYMBOL_SPARSE_EXACT_REPAIR_BF16,
) -> None:
    for value, name in (
        (compact_rows, "compact_rows"),
        (in_features, "in_features"),
        (out_features_a, "out_features_a"),
        (out_features_b, "out_features_b"),
        (num_experts, "num_experts"),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if in_features % 256 != 0:
        raise ValueError("sparse exact repair requires in_features % 256 == 0")
    if int(risk_count_ptr) <= 0 or int(risk_indices_ptr) <= 0:
        raise ValueError("sparse exact repair requires risk buffers")
    if int(max_risks) < 0 or int(grid_blocks) <= 0:
        raise ValueError("max_risks must be non-negative and grid_blocks positive")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int64] * 7 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(input_ptr),
        ctypes.c_void_p(expert_start_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(risk_count_ptr),
        ctypes.c_void_p(risk_indices_ptr),
        ctypes.c_int64(max_risks),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(grid_blocks),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def risk_bitmap_words(out_features_total: int) -> int:
    """32-bit words per compact row in the row-bitmap repair layout."""

    if int(out_features_total) <= 0:
        raise ValueError("out_features_total must be positive")
    return (int(out_features_total) + 31) // 32


def risk_bitmap_bytes(compact_rows: int, out_features_total: int) -> int:
    """Bytes the row bitmap needs for one gate/up call."""

    if int(compact_rows) <= 0:
        raise ValueError("compact_rows must be positive")
    return (
        int(compact_rows)
        * risk_bitmap_words(out_features_total)
        * ctypes.sizeof(ctypes.c_uint32)
    )


def gguf_q4_k_selected_dual_risk_bitmap(
    risk_count_ptr: int,
    risk_indices_ptr: int,
    row_bits_ptr: int,
    max_risks: int,
    compact_rows: int,
    out_features_total: int,
    *,
    grid_blocks: int = 512,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Fold the flat risk queue into a per-row column bitmap.

    The bitmap must be zeroed before every call. Idempotent: a duplicated
    queue entry sets one bit, so the row-bitmap repair recomputes it once.
    """

    if int(compact_rows) <= 0 or int(out_features_total) <= 0:
        raise ValueError("compact_rows and out_features_total must be positive")
    if int(risk_count_ptr) <= 0 or int(risk_indices_ptr) <= 0 or int(row_bits_ptr) <= 0:
        raise ValueError("risk bitmap requires risk and bitmap buffers")
    if int(max_risks) < 0 or int(grid_blocks) <= 0:
        raise ValueError("max_risks must be non-negative and grid_blocks positive")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_RISK_BITMAP)
    fn.argtypes = (
        [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(risk_count_ptr),
        ctypes.c_void_p(risk_indices_ptr),
        ctypes.c_void_p(row_bits_ptr),
        ctypes.c_int64(max_risks),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(out_features_total),
        ctypes.c_int64(grid_blocks),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def gguf_q4_k_selected_dual_row_bitmap_repair_bf16(
    input_ptr: int,
    expert_start_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    row_bits_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Repair every bit set in the row bitmap, one block per compact row.

    Bit-identical to :func:`gguf_q4_k_selected_dual_sparse_exact_repair_bf16`
    for the same queue contents: the per-element reduction, shuffle tree and
    wave publication are the same instructions, and the activation values are
    the same bf16 bits, staged in LDS once per row instead of re-read per
    element.
    """

    for value, name in (
        (compact_rows, "compact_rows"),
        (in_features, "in_features"),
        (out_features_a, "out_features_a"),
        (out_features_b, "out_features_b"),
        (num_experts, "num_experts"),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive")
    if in_features % 256 != 0:
        raise ValueError("row bitmap repair requires in_features % 256 == 0")
    if int(row_bits_ptr) <= 0:
        raise ValueError("row bitmap repair requires the bitmap buffer")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _SYMBOL_ROW_BITMAP_REPAIR_BF16)
    fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int64] * 5 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(input_ptr),
        ctypes.c_void_p(expert_start_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_void_p(row_bits_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_sidemeta(
    symbol: str,
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    sidemeta_a_ptr: int,
    sidemeta_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
    )
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_compact_ptr),
        ctypes.c_void_p(expert_start_wmma_ptr),
        ctypes.c_void_p(tile_expert_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(sidemeta_a_ptr),
        ctypes.c_void_p(sidemeta_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(wmma_total_rows),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _launch_hot_fulltile(
    symbol: str,
    x_ptr: int,
    expert_start_compact_ptr: int,
    expert_start_wmma_ptr: int,
    tile_expert_ptr: int,
    qweight_a_ptr: int,
    qweight_b_ptr: int,
    out_ptr: int,
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
    *,
    hot_threshold: int,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    _check_common(
        compact_rows,
        in_features,
        out_features_a,
        out_features_b,
        num_experts,
        wmma_total_rows,
    )
    if hot_threshold <= 0:
        raise ValueError("hot_threshold must be positive")
    library = library or build_gguf_q4_k_selected_prefill(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(expert_start_compact_ptr),
        ctypes.c_void_p(expert_start_wmma_ptr),
        ctypes.c_void_p(tile_expert_ptr),
        ctypes.c_void_p(qweight_a_ptr),
        ctypes.c_void_p(qweight_b_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(compact_rows),
        ctypes.c_int64(in_features),
        ctypes.c_int64(out_features_a),
        ctypes.c_int64(out_features_b),
        ctypes.c_int64(num_experts),
        ctypes.c_int64(wmma_total_rows),
        ctypes.c_int64(hot_threshold),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _resolve_tiles(tile_m: int | None, tile_n: int | None) -> tuple[int, int]:
    if tile_m is None:
        value = os.environ.get(_ENV_TILE_M)
        tile_m = int(value) if value else 32
    if tile_n is None:
        value = os.environ.get(_ENV_TILE_N)
        tile_n = int(value) if value else 16
    if (tile_m, tile_n) not in _ALLOWED_TILES:
        allowed = ", ".join(f"({m}, {n})" for m, n in sorted(_ALLOWED_TILES))
        raise ValueError(
            f"tile (tile_m={tile_m}, tile_n={tile_n}) is not supported; "
            f"supported tiles: {allowed}"
        )
    return tile_m, tile_n


def selected_dual_wmma_prefill_compact_default_tiles() -> tuple[int, int]:
    """Return the P9.C1 default tile for Q4_K selected dual WMMA prefill.

    The generic multi-tile variants remain available for sweeps via env
    overrides; measured qwen35moe 512/0 rocprof evidence picks 32x16 as the
    default for the Q4_K dual gate+up shape.
    """

    return _resolve_tiles(None, None)


def _check_common(
    compact_rows: int,
    in_features: int,
    out_features_a: int,
    out_features_b: int,
    num_experts: int,
    wmma_total_rows: int,
) -> None:
    _check_positive(compact_rows, "compact_rows")
    _check_positive(in_features, "in_features")
    _check_positive(out_features_a, "out_features_a")
    _check_positive(out_features_b, "out_features_b")
    _check_positive(num_experts, "num_experts")
    _check_positive(wmma_total_rows, "wmma_total_rows")
    if in_features % _Q4_K_BLOCK != 0:
        raise ValueError("in_features must be divisible by GGUF Q4_K block size 256")
    if out_features_a % 16 != 0:
        raise ValueError("out_features_a must be a multiple of 16")
    if out_features_b % 16 != 0:
        raise ValueError("out_features_b must be a multiple of 16")
    if wmma_total_rows % 16 != 0:
        raise ValueError("wmma_total_rows must be a multiple of 16")


def _check_positive(value: int, name: str) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive")


def register_gguf_q4_k_selected_prefill_kernels(*, replace: bool = True) -> None:
    """Register P8.4 compact selected raw-Q4_K WMMA kernels."""

    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_grouped_rowbatch8_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out,
        replace=replace,
    )
    # Q5_K serves this one ABI name from this module because it is the same
    # kernel: only the fifth weight bit and the superblock stride differ. The
    # grouped prefill probe in the Gemma expert forward resolves owners by
    # variant name and quant key, so registering it here is what moves those
    # layers off the selected GEMV.
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q5_k",
            "selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out",
        ),
        gguf_q5_k_selected_dual_grouped_rowbatch8_out4_amortized_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_grouped_rowbatch8_out4_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out,
        replace=replace,
    )
    # Primary P8.4 key: compact ABI, row-major concatenated gate+up output.
    register(
        KernelKey("hip_gfx1100", "moe_linear", "gguf_q4_k",
                  "selected_dual_grouped_pair2_bf16_bf16_out"),
        gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "moe_linear", "gguf_q4_k",
                  "selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out"),
        gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_comp_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_comp_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_iu8_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_iu8_risk_narrow_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_iu8_risk_narrow_prefill_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_iu8_risk_p2_prefill_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_sparse_exact_repair_bf16",
        ),
        gguf_q4_k_selected_dual_sparse_exact_repair_bf16,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_row_bitmap_repair_bf16",
        ),
        gguf_q4_k_selected_dual_row_bitmap_repair_bf16,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_risk_bitmap",
        ),
        gguf_q4_k_selected_dual_risk_bitmap,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_fp16_fp16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out,
        replace=replace,
    )
    # Alias matching the docs/reference/GGUF.md pipeline shorthand
    # ``gguf_q4_k_selected_dual_wmma_prefill``. Future runtime code can choose
    # either spelling without changing the wrapper ABI.
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_fp16_fp16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out,
        replace=replace,
    )
    register(
        KernelKey(
            "hip_gfx1100",
            "moe_linear",
            "gguf_q4_k",
            "selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out",
        ),
        gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out,
        replace=replace,
    )


register_gguf_q4_k_selected_prefill_kernels()


__all__ = [
    "gguf_q4_k_selected_dual_wmma_iu8_prefill_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_iu8_risk_j32_prefill_bf16_bf16_out",
    "gguf_q4_k_selected_dual_sparse_exact_repair_bf16",
    "gguf_q4_k_selected_dual_risk_bitmap",
    "gguf_q4_k_selected_dual_row_bitmap_repair_bf16",
    "risk_bitmap_bytes",
    "risk_bitmap_words",
    "build_gguf_q4_k_selected_prefill",
    "gguf_q4_k_selected_dual_grouped_rowbatch8_bf16_bf16_out",
    "gguf_q4_k_selected_dual_grouped_rowbatch8_out4_bf16_bf16_out",
    "gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bf16_bf16_out",
    "gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_bundle_bf16_bf16_out",
    "gguf_q4_k_selected_dual_grouped_pair2_bf16_bf16_out",
    "gguf_q4_k_selected_dual_grouped_rowbatch8_out4_expertgrid64_m1_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_comp_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_fp16_fp16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_hot_fulltile_fp16_fp16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_bf16_bf16_out",
    "gguf_q4_k_selected_dual_wmma_prefill_compact_sidemeta_fp16_fp16_out",
    "q4_k_predecode_scale_min_sidemeta",
    "plan_gguf_q4_k_selected_prefill_build",
    "register_gguf_q4_k_selected_prefill_kernels",
    "selected_dual_wmma_prefill_compact_default_tiles",
]
