"""gfx1151 / Strix Halo backend registration.

The initial gfx1151 backend intentionally reuses the proven gfx11 HIP kernel
bodies from ``hip_gfx1100`` and compiles them as native ``gfx1151`` code objects
through ``HIPENGINE_HIP_ARCH=gfx1151`` / ``--offload-arch=gfx1151``.  This gives
Strix Halo a peer backend key while keeping tuning changes separate from the
source-lineage port.
"""

from __future__ import annotations

import sys

from functools import partial
from importlib import import_module

from hipengine.core.specdec2_scope import single_native_verifier_enabled
from hipengine.kernels.backends import (
    backend_package_capability_from_module,
    hip_target_arch_for_backend,
)
from hipengine.kernels.policy import (
    QWEN35_DENSE_H1024_GEOMETRY,
    QWEN35_DENSE_H5120_GEOMETRY,
    QWEN35_MOE_H2048_E256_GEOMETRY,
    tile_rows_admitted,
)
from hipengine.kernels.hip_gfx1100.attention.laguna_kv import (
    laguna_global_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
    laguna_swa_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
)
from hipengine.kernels.hip_gfx1100.attention.paged_attn_decode import (
    QSA_DENSE_HEAD_PAIR_VARIANT,
    qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans,
    qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_threads_spans,
    qwen4_qsa_dense_head_pair_spans,
)
from hipengine.kernels.hip_gfx1100.fused.gguf_iq4_q4_pair import (
    gguf_iq4_q4_pair_silu_bf16_bf16_out,
    gguf_q4_iq4_pair_silu_bf16_bf16_out,
    launch_mixed_pair_silu_shared_rows,
)
from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
    qwen35_gdn_recurrent_rmsnorm_gate_indexed_shared_statecache24_lowp_bf16,
    qwen35_gdn_recurrent_rmsnorm_gate_indexed_shared_statecache24_lowp_bf16_fp16state,
)
from hipengine.kernels.hip_gfx1100.moe.router import (
    qwen35_router_logits_bf16_f32w,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_iq_dense import (
    launch_local32_dual_silu,
    launch_local32_rows,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_prefill import (
    gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out,
    gguf_q8_0_t16_wmma_prefill_auto_4wave_f16w_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_prefill import (
    gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out,
    gguf_q5_k_wmma_m256_bf16_bf16_out,
    gguf_q5_k_wmma_m256_vec_bf16_bf16_out,
    gguf_q6_k_wmma_m256_bf16_bf16_out,
    gguf_q6_k_wmma_m256x64_bf16_bf16_out,
    gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m256_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m256x64_bf16_bf16_out,
    gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    gguf_q5_k_wmma128_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_q8_1_selected_prefill import (
    gguf_q6_k_t16_qmicro_planar_dense_q8_1_mmq64x64_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_pack8_dual_prefill_bf16_bf16_out,
    gguf_q4_k_pack8_dual_silu_bf16_bf16_out,
    gguf_q4_k_pack8_gemv_bf16_bf16_out,
    gguf_q4_k_pack8_preload_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_t16_selected_prefill import (
    gguf_q4_k_t16_wmma_prefill_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b1r1_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2r1_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2r1_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b_row64_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2t2_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2w4_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b3w8r1s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b4w8r1s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b5w8r1s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b4w8r2s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b5w8r2s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b6w8r2s_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_fp16_in_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b2w4_bf16_bf16_out,
    gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared8r3_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared8r3_pair_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared2r1n1_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared4r1_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared8r1_pair_fp16_in_bf16_out,
    gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_shared8r3_bf16_bf16_out,
    gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1151.gguf_tile256_prefill import (
    LAUNCHERS as TILE256_LAUNCHERS,
    PAIR_LAUNCHERS as TILE256_PAIR_LAUNCHERS,
    VARIANT as TILE256_VARIANT,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_q6_k_t16_gemv import (
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared3r1_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_gfx1100_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r9_bf16_bf16_out,
    gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared3r1_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared4_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared6r1_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared8r2o4_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared8r3_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared_loom4x4_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared_loom8x2_bf16_bf16_out,
    gguf_q6_k_t16_wmma_prefill_shared_loom16x2_bf16_bf16_out,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_t16_selected_gemv import (
    gguf_q4_k_t16_dense_dual_interleaved_tile2_local32_silu_bf16_bf16_out,
    gguf_q4_k_t16_dense_dual_local32_silu_bf16_bf16_out,
    gguf_q4_k_t16_dense_rowtile_bf16_bf16_out,
    gguf_q5_k_t16_gemv_rowtile_bf16_bf16_out,
    gguf_q5_k_t16_gemv_rowtile_col8_bf16_bf16_out,
    gguf_q5_k_t16_gemv_rowtile_parallel_epilogue_bf16_bf16_out,
    gguf_q5_k_t16_gemv_rowtile_wave_metadata_bf16_bf16_out,
)
from hipengine.kernels.registry import (
    KernelKey,
    is_registered,
    register,
    registered_keys,
    resolve,
)
from hipengine.kernels.hip_gfx1151 import policy_laguna as _policy_laguna
from hipengine.kernels.hip_gfx1151 import policy_capability as _policy_capability
from hipengine.kernels.hip_gfx1151 import policy_gguf as _policy_gguf

# Ordered owners of this backend's capability declarations, most specific
# first. This is the only place the owner list is written down: the module
# references below are derived from it, and the cold source reader reads the
# same declaration, so runtime and source ownership cannot drift apart.
# A name the package binds itself always wins over its owner.
POLICY_MODULE_NAMES = ("policy_capability", "policy_gguf", "policy_laguna")
_POLICY_MODULES = tuple(
    import_module(f"{__name__}.{_owner}") for _owner in POLICY_MODULE_NAMES
)

# The live package module object (not a snapshot or proxy). Backend functions
# resolve policy settings at each reached operand, so a package reassignment is
# honored and the declared owner is consulted only while the binding is absent.
_SELF = sys.modules[__name__]


def _capability(name):
    """Read one policy setting: package binding first, then its declared owner."""

    missing = object()
    value = backend_package_capability_from_module(_SELF, name, missing)
    if value is missing:
        raise NameError(name)
    return value

# Architecture identity is part of the backend contract and stays on the
# package. Every other policy value is read from its declared owner through
# ``backend_package_capability`` / ``_capability``; there are no policy
# re-export aliases here.
TARGET_ARCH = _policy_capability.TARGET_ARCH


def _q4_pack8_t128(*args, **kwargs):
    kwargs["threads"] = 128
    return gguf_q4_k_pack8_preload_bf16_bf16_out(*args, **kwargs)


def _qwen35_08b_q4_pack8_dual_silu_t128(*args, **kwargs):
    """Bind the qualified 0.8B fused gate/up schedule to 128 threads."""

    kwargs["threads"] = 128
    return gguf_q4_k_pack8_dual_silu_bf16_bf16_out(*args, **kwargs)


_LARGE_PREFILL_MIN_ROWS = 1024


def gguf_q5_k_wmma_prefill_gfx1151_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select the pipelined 256x128 raw-Q5 owner for full prefill chunks."""

    if (
        int(rows) >= _LARGE_PREFILL_MIN_ROWS
        and int(in_features) % 256 == 0
        and int(out_features) >= 128
    ):
        kwargs.pop("threads", None)
        return gguf_q5_k_wmma_m256_vec_bf16_bf16_out(
            x_ptr,
            qweight_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
    return gguf_q5_k_wmma128_bf16_bf16_out(
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q6_k_wmma_m256_gfx1151_bf16_bf16_out(
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Launch the production-only raw-Q6 prefill owner.

    Narrow-output 1024-row chunks use the 256x64 tile so the grid fills the
    gfx1151 CUs instead of running 16 blocks on 40 CUs; larger chunks already
    fill the CUs and keep the 256x128 tile for its higher x-reuse.
    """

    if int(rows) <= 1024 and int(out_features) <= 512:
        return gguf_q6_k_wmma_m256x64_bf16_bf16_out(
            x_ptr,
            qweight_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
    return gguf_q6_k_wmma_m256_bf16_bf16_out(
        x_ptr,
        qweight_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q8_0_t16_wmma_m256_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Launch the production-only Q8T16 prefill owner.

    Chunks up to 1024 rows use the 128x64 occupancy owner so the grid fills
    the gfx1151 CUs; larger chunks use 256x128 for its higher x-reuse.
    """

    if int(rows) <= 1024:
        return gguf_q8_0_t16_wmma_m128x64_bf16_bf16_out(
            x_ptr,
            tiles_ptr,
            out_ptr,
            rows,
            in_features,
            out_features,
            **kwargs,
        )
    return gguf_q8_0_t16_wmma_m256_bf16_bf16_out(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select the admitted strict one-row-tile WMMA owner for physical rows.

    Owner bands follow measured owner crossovers on the six physical Qwen3.8
    dense prefill shapes (synthetic Q4T16 microbench, bit-exact siblings):
    the low-VGPR 16-column owners (one out tile per 32-thread block, 16/24-
    float accumulators) roughly double effective weight bandwidth at rows
    17-144 where the 48-column owners are latency-bound at ~2 waves/SIMD
    (248 VGPRs). Per-shape periodic bands select 32-row/48-row low-VGPR,
    48-column, or shared-B owners; rows145+ keep shared-B. Unadmitted shapes
    retain the shared-B fail-closed fallback. Where a measured owner is faster
    for one shape and row band, it runs instead of the ladder's owner.
    """

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    measured = _measured_owner(
        _capability("GGUF_Q4_T16_BF16_MEASURED_OWNERS"), _Q4_BF16_OWNERS, shape, row_count)
    if measured is not None:
        fn = measured
    elif (
        row_count <= _capability("GGUF_Q4_T16_PHYSICAL_SMALLM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_PHYSICAL_SMALLM_SHAPES")
    ):
        # Scaling-campaign M2j (2026-08-31 rows2-20 sibling screens, all six
        # physical shapes, bit-exact vs shared-B): the 16-column low-VGPR
        # owner beats the one-row-tile smallm at every physical verify row
        # (1.19-1.65x at rows2-16), and the 32-thread shared-B sibling beats
        # even low-VGPR on the N5120 down-projection (0.716-0.727 ms vs
        # 0.772-0.775 ms). The former smallm band {6,8,12,16} is superseded
        # here; the smallm launcher stays registered under its explicit
        # variant for inventory and rollback.
        fn = (
            gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out
            if shape == (17_408, 5_120)
            else gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
        )
    elif (
        17 <= row_count <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR80_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_PLAIN128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_144_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W4_192_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w4_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_192_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_256_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_256_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED3W8R3_384_MIN_ROWS")
        <= row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_384_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED3W8R3_384_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED2_256_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_384_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_384_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_bf16_bf16_out
    else:
        fn = gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select measured low-VGPR Q5 owners on physical low-M shapes.

    Rows 17-32 take the 32-row/16-column owner on all six shapes. Later
    periodic bands through row144 select 32-row, 48-row, or plain owners by
    measured shape crossover. Shape and row misses retain plain. This
    selector is registered only for
    the dense linear prefill key; compact MoE and verifier aliases keep their
    independently qualified owners. Where a measured owner is faster for one
    shape and row band, it runs instead.
    """

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    measured = _measured_owner(
        _capability("GGUF_Q5_T16_BF16_MEASURED_OWNERS"), _Q5_BF16_OWNERS, shape, row_count)
    if measured is not None:
        fn = measured
    elif (
        _capability("GGUF_Q5_T16_DENSE_SHARED8R3_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q5_T16_DENSE_SHARED8R3_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_SHARED8R3_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_shared8r3_bf16_bf16_out
    elif (
        17 <= row_count <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_128_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_bf16_bf16_out
    else:
        fn = gguf_q5_k_t16_wmma_prefill_bf16_bf16_out
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


_Q4_BF16_OWNERS = {
    "shared_b1r1": gguf_q4_k_t16_wmma_prefill_shared_b1r1_bf16_bf16_out,
    "shared_b2r1": gguf_q4_k_t16_wmma_prefill_shared_b2r1_bf16_bf16_out,
    "shared_b_row64": gguf_q4_k_t16_wmma_prefill_shared_b_row64_bf16_bf16_out,
}


_Q4_F16_OWNERS = {
    "shared_b": gguf_q4_k_t16_wmma_prefill_shared_b_fp16_in_bf16_out,
    "shared_b2r1": gguf_q4_k_t16_wmma_prefill_shared_b2r1_fp16_in_bf16_out,
    "shared_b2t2": gguf_q4_k_t16_wmma_prefill_shared_b2t2_fp16_in_bf16_out,
    "shared_b2w2": gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out,
    "lowvgpr": gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out,
    "lowvgpr48": gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out,
    "shared_b3w8r1s": gguf_q4_k_t16_wmma_prefill_shared_b3w8r1s_fp16_in_bf16_out,
    "shared_b4w8r1s": gguf_q4_k_t16_wmma_prefill_shared_b4w8r1s_fp16_in_bf16_out,
    "shared_b5w8r1s": gguf_q4_k_t16_wmma_prefill_shared_b5w8r1s_fp16_in_bf16_out,
    "shared_b4w8r2s": gguf_q4_k_t16_wmma_prefill_shared_b4w8r2s_fp16_in_bf16_out,
    "shared_b5w8r2s": gguf_q4_k_t16_wmma_prefill_shared_b5w8r2s_fp16_in_bf16_out,
    "shared_b6w8r2s": gguf_q4_k_t16_wmma_prefill_shared_b6w8r2s_fp16_in_bf16_out,
}


_Q5_BF16_OWNERS = {
    "shared2r1n1": gguf_q5_k_t16_wmma_prefill_shared2r1n1_bf16_bf16_out,
    "shared4r1": gguf_q5_k_t16_wmma_prefill_shared4r1_bf16_bf16_out,
}


_Q5_F16_OWNERS = {
    "shared8r1_pair": gguf_q5_k_t16_wmma_prefill_shared8r1_pair_fp16_in_bf16_out,
    "lowvgpr48": gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out,
}


def _tile256_owner(quant, shape, row_count):
    """The 256 x 256 tile owner when it runs this shape and row count."""

    min_rows = _capability("GGUF_TILE256_PREFILL_MIN_ROWS")[quant].get(shape)
    admitted = tile_rows_admitted(row_count, 256, min_rows)
    return TILE256_LAUNCHERS[quant] if admitted else None


def _measured_owner(table, owners, shape, row_count):
    """Owner measured fastest for this shape and row band, or None."""

    for in_features, out_features, min_rows, max_rows, owner in table:
        if shape == (in_features, out_features) and min_rows <= row_count <= max_rows:
            return owners[owner]
    return None


def gguf_q4_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """F16-staged twin of the Q4 dense prefill router (B2 P1).

    Same band ladder as the BF16 router; every band body is the registered
    input-F16 sibling. The BF16 router remains the selected strict fallback.
    Where a measured owner is faster for one shape and row band, it runs
    instead of the ladder's owner.
    """

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    measured = _tile256_owner("gguf_q4_k_t16_v1", shape, row_count) or _measured_owner(
        _capability("GGUF_Q4_T16_F16_MEASURED_OWNERS"),
        _Q4_F16_OWNERS,
        shape,
        row_count,
    )
    if measured is not None:
        fn = measured
    elif (
        row_count <= _capability("GGUF_Q4_T16_PHYSICAL_SMALLM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_PHYSICAL_SMALLM_SHAPES")
    ):
        fn = (
            gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out
            if shape == (17_408, 5_120)
            else gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
        )
    elif (
        17 <= row_count <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR80_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_PLAIN128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_128_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_144_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W4_192_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w4_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR144_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_192_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED2_192_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_256_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_256_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED3W8R3_384_MIN_ROWS")
        <= row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_384_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED3W8R3_384_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_SHARED2_256_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_SHARED2_384_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_SHARED2W2_384_SHAPES")
    ):
        fn = gguf_q4_k_t16_wmma_prefill_shared_b2w2_fp16_in_bf16_out
    else:
        fn = gguf_q4_k_t16_wmma_prefill_shared_b_fp16_in_bf16_out
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q5_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select the measured shared or low-VGPR owner for F16-staged Q5.

    Where the measured table names an owner for this shape and row band, it
    runs instead of the ladder's owner.
    """

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    measured = _tile256_owner("gguf_q5_k_t16_v1", shape, row_count) or _measured_owner(
        _capability("GGUF_Q5_T16_F16_MEASURED_OWNERS"),
        _Q5_F16_OWNERS,
        shape,
        row_count,
    )
    shared_min, shared_max = _capability("GGUF_Q5_T16_F16_SHARED8R3_ROW_BAND")
    if measured is not None:
        fn = measured
    elif (
        row_count == _capability("GGUF_Q5_T16_F16_SHARED8R3_PAIR_ROWS")
        and shape in _capability("GGUF_Q5_T16_F16_SHARED8R3_PAIR_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_shared8r1_pair_fp16_in_bf16_out
    elif (
        (
            _capability("GGUF_Q5_T16_DENSE_SHARED8R3_MIN_ROWS") <= row_count
            <= _capability("GGUF_Q5_T16_DENSE_SHARED8R3_MAX_ROWS")
            and shape in _capability("GGUF_Q5_T16_DENSE_SHARED8R3_SHAPES")
        )
        or (
            shared_min <= row_count <= shared_max
            and shape in _capability("GGUF_Q5_T16_F16_SHARED8R3_SHAPES")
        )
    ):
        fn = gguf_q5_k_t16_wmma_prefill_shared8r3_fp16_in_bf16_out
    elif (
        17 <= row_count <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR80_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWVGPR48_128_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    elif (
        _capability("GGUF_Q5_T16_DENSE_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q5_T16_DENSE_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q5_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q5_k_t16_wmma_prefill_lowvgpr48_fp16_in_bf16_out
    else:
        fn = gguf_q5_k_t16_wmma_prefill_fp16_in_bf16_out
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select shared-weight WMMA only for the admitted standard-Q6 QKV."""

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    fn = (
        gguf_q6_k_t16_wmma_prefill_bf16_bf16_out
        if row_count <= 16
        else gguf_q6_k_t16_wmma_prefill_shared_loom4x4_bf16_bf16_out
        if row_count <= _capability("GGUF_Q6_STANDARD_PREFILL_LOOM4X4_MAX_ROWS")
        and shape in _capability("GGUF_Q6_STANDARD_PREFILL_LOOM4X4_SHAPES")
        else gguf_q6_k_t16_wmma_prefill_shared6r1_bf16_bf16_out
        if _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MAX_ROWS")
        and shape in _capability("GGUF_Q6_STANDARD_PREFILL_SHARED3R1_SHAPES")
        else gguf_q6_k_t16_wmma_prefill_shared_loom8x2_bf16_bf16_out
        if _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_MAX_ROWS")
        and shape in _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_SHAPES")
        else gguf_q6_k_t16_wmma_prefill_shared6r1_bf16_bf16_out
        if shape in _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_SHAPES")
        and (
            _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MID_MIN_ROWS")
            <= row_count
            <= _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_MID_MAX_ROWS")
            or _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_HIGH_MIN_ROWS")
            <= row_count
            <= _capability("GGUF_Q6_STANDARD_PREFILL_SHARED6R1_HIGH_MAX_ROWS")
        )
        else gguf_q6_k_t16_wmma_prefill_shared_loom16x2_bf16_bf16_out
        if shape in _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_SHAPES")
        and _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_MIN_ROWS")
        <= row_count
        <= _capability("GGUF_Q6_STANDARD_PREFILL_LOOM16X2_MAX_ROWS")
        else gguf_q6_k_t16_wmma_prefill_shared_loom8x2_bf16_bf16_out
        if shape in _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_SHAPES")
        and _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_MIN_ROWS")
        <= row_count
        <= _capability("GGUF_Q6_STANDARD_PREFILL_LOOM8X2_WIDE_MAX_ROWS")
        else gguf_q6_k_t16_wmma_prefill_shared8r2o4_bf16_bf16_out
        if row_count >= _capability("GGUF_Q6_STANDARD_PREFILL_SHARED8R2O4_MIN_ROWS")
        and shape in _capability("GGUF_Q6_STANDARD_PREFILL_SHARED8R2O4_SHAPES")
        else gguf_q6_k_t16_wmma_prefill_bf16_bf16_out
    )
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


def gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
):
    """Select shared-weight WMMA only for the admitted wide Q6 down shape.

    Rows17-144 use measured periodic low-VGPR/shared4 bands (bit-exact
    siblings; low-VGPR cuts 184 -> 88 VGPR). Rows145-255 keep plain, and the
    six physical shapes use shared4 from row256, except the wide down shape,
    whose rows288+ bands follow its own 256-4096 row screen. Shape misses
    keep plain.
    """

    row_count = int(rows)
    shape = (int(in_features), int(out_features))
    if (
        _capability("GGUF_Q6_PLANAR_SERVING_MIN_ROWS")
        <= row_count
        <= _capability("GGUF_Q6_PLANAR_SERVING_R3_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_SERVING_R3_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_SERVING_R3_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_SERVING_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_SERVING_R4_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_SERVING_R3_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_SERVING_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_SERVING_R3_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out
    elif (
        row_count == _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R9_ROWS")
        and shape == _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R9_SHAPE")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r9_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R6_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R6_MAX_ROWS_BY_SHAPE").get(shape, -1)
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r6_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R4_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R4_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R4_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out
    elif (
        row_count >= _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_GFX1100_MIN_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_GFX1100_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_gfx1100_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PREFILL_SHARED3R1_MIN_ROWS") <= row_count
        <= _capability("GGUF_Q6_PREFILL_SHARED3R1_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED3R1_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared3r1_bf16_bf16_out
    elif (
        row_count == _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R4_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R4_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r4_bf16_bf16_out
    elif (
        row_count == _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R3_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4R3_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4r3_bf16_bf16_out
    elif (
        17 <= row_count <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape == (5_120, 17_408)
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR48_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_LOWVGPR80_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWVGPR64_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_LOWVGPR96_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q4_T16_DENSE_LOWM_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR96_MAX_ROWS")
        and shape in _capability("GGUF_Q4_T16_DENSE_LOWM_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_LOWVGPR128_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_LOWVGPR48_128_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_LOWVGPR96_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR128_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_SHARED4_128_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_LOWVGPR48_144_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_lowvgpr48_bf16_bf16_out
    elif (
        _capability("GGUF_Q6_PLANAR_LOWVGPR128_MAX_ROWS")
        < row_count
        <= _capability("GGUF_Q6_PLANAR_LOWVGPR144_MAX_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_SHARED4_144_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out
    elif (
        row_count >= _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_MIN_ROWS")
        and shape in _capability("GGUF_Q6_PLANAR_PREFILL_SHARED4_SHAPES")
    ):
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_shared4_bf16_bf16_out
    else:
        fn = gguf_q6_k_t16_qmicro_planar_wmma_prefill_bf16_bf16_out
    return fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )




def _gguf_iq4_xs_local32_rows_gfx1151(
    x_ptr, weight_ptr, out_ptr, rows, in_features, out_features, **kwargs
):
    prefer_col2 = (
        rows == 4
        and (in_features, out_features) in ((5120, 17408), (17408, 5120))
        and single_native_verifier_enabled()
    )
    return launch_local32_rows(
        x_ptr, weight_ptr, out_ptr, rows, in_features, out_features,
        quant="gguf_iq4_xs", prefer_col2=prefer_col2, **kwargs,
    )


def _gguf_mixed_pair_silu_gfx1151(
    x_ptr, gate_ptr, up_ptr, out_ptr, rows, in_features, out_features, *, reverse, **kwargs
):
    args = (x_ptr, gate_ptr, up_ptr, out_ptr, rows, in_features, out_features)
    if (
        2 <= rows <= 4
        and (in_features, out_features) == (5120, 17408)
        and single_native_verifier_enabled()
    ):
        return launch_mixed_pair_silu_shared_rows(*args, reverse=reverse, **kwargs)
    parent = gguf_q4_iq4_pair_silu_bf16_bf16_out if reverse else gguf_iq4_q4_pair_silu_bf16_bf16_out
    return parent(*args, **kwargs)


def _gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out(
    x_ptr: int,
    tiles_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    **kwargs,
) -> None:
    shape = (int(in_features), int(out_features))
    col8 = shape in _capability("_GGUF_Q5_T16_ROWTILE_COL8_SHAPES")
    if single_native_verifier_enabled():
        geometry = (rows, *shape)
        if geometry in _capability("_GGUF_Q5_T16_VERIFIER_PARALLEL_EPILOGUE"):
            return gguf_q5_k_t16_gemv_rowtile_parallel_epilogue_bf16_bf16_out(
                x_ptr, tiles_ptr, out_ptr, rows, in_features, out_features, **kwargs,
            )
        packed = _capability("_GGUF_Q5_T16_VERIFIER_WAVE_METADATA").get(geometry)
        if packed is not None:
            return gguf_q5_k_t16_gemv_rowtile_wave_metadata_bf16_bf16_out(
                x_ptr, tiles_ptr, out_ptr, rows, in_features, out_features,
                columns=8 if col8 else 4, packed=packed, **kwargs,
            )
    fn = (
        gguf_q5_k_t16_gemv_rowtile_col8_bf16_bf16_out
        if col8 else gguf_q5_k_t16_gemv_rowtile_bf16_bf16_out
    )
    fn(
        x_ptr,
        tiles_ptr,
        out_ptr,
        rows,
        in_features,
        out_features,
        **kwargs,
    )


_SOURCE_BACKEND = "hip_gfx1100"
# Native speculative-cycle providers use dedicated backend registrations rather
# than this generic shared-body alias refresh. The GGUF target launcher has an
# independent gfx1151 parity gate; the proposal graph remains unadmitted here.
_GFX1151_ALIAS_EXCLUSIONS = frozenset(
    {
        # Packed Q8 retains CU placement here; WGP won on discrete gfx1100.
        ('linear', 'gguf_q8_0', 'dense_wide128x128_wgp_f16in_f32_f32_out_packed'),
        # The gfx1100 verifier grid is a discrete launch policy. Keep the
        # gfx1151 rowtile owner independent of backend registration order.
        ("linear", "gguf_q6_k", "vocab_verify_pair_dpp_f32_f32_out"),
        # The padded draft grid belongs to the gfx1100 DFlash2 provider.
        ("draft_head", "gguf_q6_k", "loom_padded_bf16_m16"),
        # NVFP4 launchers already bind the backend's exact build target.
        ("linear", "gguf_nvfp4", "gemv_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_register_fp4_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_shared_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_shared_register_fp4_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_shared_situ_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_q8_dot_f32_f32_out"),
        ("moe_linear", "gguf_nvfp4", "selected_tile4_f32_f32_out"),
        # The dense-H5120 narrow Q4T16 col4 rowtile and the dense-H5120
        # down+residual rowtile were admitted on 2026-09-12: independent gfx1151
        # shape crossovers (rows 2-4, bit-exact) and complete-model gates now
        # exist. See
        # benchmarks/results/2026-09-12-gfx1151-qwen38-27b-q4km-dense-rowtile-withheld-variants-qualified.json.
        # The exact scalar F32 alpha/beta pair is independently admitted on
        # gfx1151; wider/native rows retain singleton projections.
        # The dependent alpha/beta-to-GDN owner is screened only on gfx1100;
        # gfx1151 retains scalar projections plus snapshot chain GDN.
        (
            "linear_attn_alpha_beta+gdn_chain_recurrent_rmsnorm_gate+cast+snapshot",
            "f32+gguf_q5_k_t16_v1",
            "bf16_k5120_n48_hk16_hv48_d128_exact_state_rows_tloop_f32_bf16_out",
        ),
        # The rounded next-input RMSNorm fusion is W7900-only pending an
        # independent gfx1151 boundary/model gate. Its sibling dense-H5120
        # down+residual rowtile is admitted (2026-09-12 qualification).
        (
            "add+rmsnorm",
            "gguf_f32_weight",
            "rounded_bf16_out",
        ),
        # The scalar Q5T16 ssm_out GDN+cast handoff is independently admitted
        # on gfx1151; verifier-chain ownership remains W7900-only. D08-P1
        # aliases the generic direct/rowtile/WMMA leaves for its QKV role.
        (
            "gdn_chain_recurrent_rmsnorm_gate+cast",
            "gguf_q5_k_t16_v1",
            "bf16_c1_exact_state_rows_tloop_f32_bf16_out",
        ),
        # Producer-folded capture remains separate from the registered
        # pointer-table rollback copy.
        (
            "linear_attn_chain_conv_decode+snapshot",
            "gguf_qwen35",
            "bf16_c1_exact_state_rows_tloop",
        ),
        (
            "gdn_chain_recurrent_rmsnorm_gate+snapshot",
            "gguf_qwen35",
            "bf16_c1_exact_state_rows_tloop",
        ),
        (
            "gdn_chain_recurrent_rmsnorm_gate+cast+snapshot",
            "gguf_q5_k_t16_v1",
            "bf16_c1_exact_state_rows_tloop_f32_bf16_out",
        ),
        # P2 admits the exact native planar-qmicro Q6 leaves on gfx1151. The
        # changed-math source-F16 library route remains independently excluded.
        (
            "linear",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "f16_rocblas_t16_qmicro_planar_bf16_bf16_out",
        ),
        # Qwen3.8-27B actual down weights reject the exact fused rowtile at
        # rows2/3/4 by 17.35%/11.44%/11.15%; retain planar projection plus
        # primitive BF16 add as the exact, faster chain on gfx1151.
        (
            "linear+residual",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_gemv_rowtile_bf16_residual_bf16_out",
        ),
        (
            "linear_q8_1",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_q8_1_dp4a_gemv_bf16_bf16_out",
        ),
        (
            "linear_q8_1+residual",
            "gguf_q6_k_t16_qmicro_planar_v1",
            "t16_q8_1_dp4a_gemv_bf16_residual_bf16_out",
        ),
        # Exact single-page and P2 split attention are W7900-only until gfx1151
        # receives independent crossover, full-state, and performance gates.
        (
            "laguna_attention_decode",
            "bf16",
            "global_context_single_page_spans",
        ),
        (
            "laguna_attention_decode+attention_gate",
            "bf16",
            "global_single_page_softplus_bf16_spans",
        ),
        # The exact split-attention producer/reducer bundle is registered for
        # an independent gfx1151 threshold and full-model screen. Automatic
        # selection remains off until that architecture-local gate passes.
        # The global-only wave-0 tree remains W7900-only. The retained scalar
        # current-P4 global/SWA bodies are independently gated on gfx1151.
        (
            "head_rmsnorm+partial_rotary+kv_write",
            "laguna_f32_weight",
            "global_wave0_tree_f32_bf16_spans",
        ),
        # D9's wave-0 RMS tree has an independent gfx1151 gate. The exact
        # top-10 split sibling remains W7900-only.
        (
            "weighted_sum+moe_tail",
            "bf16",
            "laguna_top10_routed_hidden_out",
        ),
        # Staged unrounded-F32 Laguna add+RMSNorm is W7900-only until an
        # independent gfx1151 correctness and performance gate.
        (
            "add_rmsnorm",
            "gguf_f32_weight",
            "bf16_out_staged_f32_local256",
        ),
        # IQ2 fixed-local64 DPP reduction is W7900-only pending an independent gate.
        (
            "moe_linear",
            "gguf_iq2_xs",
            "selected_dual_silu_gemv_decode_tile2_grid64_local64_reduce_bf16_bf16_out",
        ),
        # IQ3 selected-down tiling is gfx1100-only: gfx1151 tile4 was
        # trajectory-equivalent to tile1 but noise-flat/regressive at complete
        # DFlash wall, while the shared route also failed true-AR equality.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_gemv_decode_tile4_bf16_bf16_out",
        ),
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_gemv_decode_k1024_wave4_signbit_bf16_bf16_out",
        ),
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_weighted_down_gemv_decode_k1024_wave10_bf16_bf16_out",
        ),
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_weighted_down_gemv_decode_k1024_wave10_signbit_bf16_bf16_out",
        ),
        # Laguna top-10/K1024 IQ4 weighted ownership is gfx1100-only pending an
        # independent gfx1151 correctness and performance gate.
        (
            "moe_linear",
            "gguf_iq4_xs",
            "selected_weighted_down_gemv_decode_bf16_bf16_out",
        ),
        # WPF-H7C transfers the exact H6U reduction instruction form to two
        # W7900 raw-Q6 leaves and remains absent without a gfx1151 screen.
        (
            "linear",
            "gguf_q6_k",
            "dpp_wave_reduction_coltile4_rowbatch8_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q6_k",
            "dpp_wave_reduction_coltile2_rowbatch16_bf16_f32_out",
        ),
        # WPF-H7I removes H7C's inner live-row predicate only for exactly-full
        # W7900 natural-M512 role groups; gfx1151 remains unscreened.
        (
            "linear",
            "gguf_q6_k",
            "dpp_wave_reduction_full_group_compute_"
            "coltile4_rowbatch8_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q6_k",
            "dpp_wave_reduction_full_group_compute_"
            "coltile2_rowbatch16_bf16_f32_out",
        ),
        # WPF-H5U and H6A local256 cached-only global leaves are W7900-only
        # pending independent gfx1151 resource/performance gates.
        (
            "laguna_attention_prefill",
            "bf16",
            "global_context_rows_cached_exact_spans",
        ),
        (
            "laguna_attention_prefill",
            "bf16",
            "global_context_rows_dense_initial_cached_exact_spans",
        ),
        # WPF-H6N's retained fixed-arena leaf is W7900-only pending independent
        # gfx1151 resource/performance evidence and any bounded runtime owner.
        (
            "laguna_attention_prefill",
            "bf16",
            "global_context_rows_dense_initial_fixed512_cached_exact_spans",
        ),
        # WPF-H6Z exact late-start global qrow4 score/weight replay is W7900-
        # only pending independent gfx1151 resource/performance evidence.
        (
            "laguna_attention_prefill",
            "bf16",
            "global_context_rows_qrow4_dense_initial_global_score_weight_replay_exact_spans",
        ),
        # WPF-H5R and H6A exact cached-only two-pass SWA qrow4 leaves are
        # W7900-only pending independent gfx1151 resource/performance gates.
        (
            "laguna_attention_prefill",
            "bf16",
            "swa_context_rows_qrow4_cached_exact_spans",
        ),
        (
            "laguna_attention_prefill",
            "bf16",
            "swa_context_rows_qrow4_dense_initial_cached_exact_spans",
        ),
        # WPF-H6W exact late-start global score replay is W7900-only pending
        # independent gfx1151 resource/performance evidence.
        (
            "laguna_attention_prefill",
            "bf16",
            "swa_context_rows_qrow4_dense_initial_global_score_replay_exact_spans",
        ),
        # WPF-H5M exact source-qualified qrow4 is W7900-only pending an
        # independent gfx1151 resource/performance gate.
        (
            "laguna_attention_prefill",
            "bf16",
            "swa_context_rows_qrow4_sourcequal_exact_spans",
        ),
        # WPF-H5N's identity/no-wrap exact specialization is likewise scoped to
        # gfx1100 until it has independent gfx1151 evidence.
        (
            "laguna_attention_prefill",
            "bf16",
            "swa_context_rows_qrow4_dense_first_fill_exact_spans",
        ),
        # WPF-H2 copies llama.cpp's gfx1100 F16-WMMA FlashAttention geometry
        # and remains excluded until gfx1151 receives an independent gate.
        (
            "laguna_attention_prefill",
            "bf16",
            "source_f16_wmma_q8_gqa8_spans",
        ),
        # WPF-H1 copies the gfx1100/RDNA3 source geometry and remains excluded
        # until gfx1151 receives an independent resource/correctness gate.
        ("activation_quant", "q8_1_ds4", "bf16_kmajor"),
        ("activation_quant", "q8_1_d4s4_f32", "bf16_kmajor"),
        (
            "linear",
            "gguf_q5_k",
            "mmq_i128_j128_k256_q8_1_ds4_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q5_k",
            "mmq_i128_j128_k256_q8_1_ds4_bf16_f32_out",
        ),
        (
            "linear",
            "gguf_q5_k",
            "mmq_i64_j16_j32_k256_q8_1_d4s4_f32_kmajor_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q5_k",
            "mmq_i64_j16_j32_k256_q8_1_d4s4_f32_kmajor_bf16_f32_out",
        ),
        # WPF-H6L's exact K3072/N1024/E256 pair16 rowbatch16 leaf is
        # W7900-only pending independent gfx1151 resource/performance gates.
        (
            "moe_linear",
            "gguf_iq2_xs",
            "selected_dual_silu_grouped_prefill_compact_"
            "k3072_n1024_e256_pair16_rowbatch16_bf16_bf16_out",
        ),
        # WPF-H6C's K3072/N1024/E256 expert-major fused-SiLU leaf is
        # W7900-only pending independent gfx1151 resource/performance gates.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_dual_silu_grouped_prefill_compact_"
            "k3072_n1024_e256_rowbatch4_bf16_bf16_out",
        ),
        # WPF-H5J's K1024 resident-segment IQ3 and one-wave IQ4 schedules are
        # W7900-only pending independent gfx1151 resource/performance gates.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_resident_rowbatch8_bf16_bf16_out",
        ),
        (
            "moe_linear",
            "gguf_iq4_xs",
            "selected_grouped_prefill_compact_k1024_wave32_bf16_bf16_out",
        ),
        # H5Q's active-expert persistent traversal is likewise gfx1100-only
        # until gfx1151 receives independent resource/performance evidence.
        *(
            (
                "moe_linear",
                "gguf_iq3_xxs",
                "selected_grouped_prefill_compact_k1024_active_expert_p"
                f"{partition}_resident_rowbatch8_bf16_bf16_out",
            )
            for partition in (64,)
        ),
        # H5Z's activation-resident output sweep keeps H5Q expert P64 but is
        # gfx1100-only until independently screened on gfx1151.
        *(
            (
                "moe_linear",
                "gguf_iq3_xxs",
                "selected_grouped_prefill_compact_k1024_active_expert_p64_"
                "activation_resident_out_p"
                f"{output_partition}_rowbatch8_bf16_bf16_out",
            )
            for output_partition in (256,)
        ),
        # H6D interleaves independent H5Z row accumulators specifically for
        # gfx1100 VOPD and remains absent without a gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_rowbatch8_"
            "bf16_bf16_out",
        ),
        # H6F pairs two independent H6D output reductions to amortize gfx1100
        # barriers and remains absent without an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_paired_output_"
            "rowbatch8_bf16_bf16_out",
        ),
        # H6I groups three independent H6F output reductions and remains
        # gfx1100-only until an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_triple_output_"
            "rowbatch8_bf16_bf16_out",
        ),
        # H6P changes H6I accumulator liveness with gfx1100 wave publication
        # and remains absent without an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_"
            "staged_wave_publication_triple_output_rowbatch8_bf16_bf16_out",
        ),
        # H6Q changes only H6P's gfx1100 shuffle-loop code footprint and
        # remains absent without an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_"
            "staged_wave_publication_compact_shuffle_loop_triple_output_"
            "rowbatch8_bf16_bf16_out",
        ),
        # H6R changes only H6Q's gfx1100 wave peer-exchange instructions and
        # remains absent without an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_"
            "staged_wave_publication_dpp_peer_exchange_triple_output_"
            "rowbatch8_bf16_bf16_out",
        ),
        # H6T changes only H6R's final gfx1100 DPP move/add instruction form
        # and remains absent without an independent gfx1151 screen.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_grouped_prefill_compact_k1024_active_expert_p64_"
            "activation_resident_out_p256_row_interleaved_vopd_staged_wave_"
            "publication_dpp_peer_exchange_fused_add_triple_output_"
            "rowbatch8_bf16_bf16_out",
        ),
        # WPF-H3 reuses the DS4 producer but has independently qualified raw-IQ
        # consumers. Both remain gfx1100-only pending a gfx1151 gate.
        *(
            (
                "moe_linear",
                quant,
                "selected_mmq_i128_j128_k256_q8_1_ds4_prefill_compact_bf16_bf16_out",
            )
            for quant in ("gguf_iq3_xxs", "gguf_iq4_xs")
        ),
        # H7E's residual-D4x2 IQ3 consumer remains gfx1100-only until an
        # independently qualified gfx1151 residual-plane gate exists.
        (
            "moe_linear",
            "gguf_iq3_xxs",
            "selected_mmq_i128_j128_k256_q8_1_ds4x2_"
            "prefill_compact_bf16_bf16_out",
        ),
        # WPF-H4 copies llama.cpp's gfx1100 Q6-to-F16/rocBLAS ownership and
        # remains excluded until gfx1151 receives an independent gate.
        ("dequant", "gguf_q6_k", "raw_f16_source_local64"),
        (
            "dequant_cast",
            "gguf_q6_k",
            "raw_f16_bf16_input_source_local64",
        ),
        (
            "linear",
            "gguf_q6_k",
            "f16_rocblas_source_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q6_k",
            "f16_rocblas_source_bf16_f32_out",
        ),
        # WPF-H5A/H5I transient exact-F32 Q5/Q6 producers are gfx1100-only
        # until gfx1151 receives independent resource, timing, and quality gates.
        ("dequant", "gguf_q5_k", "raw_f32_exact_local64"),
        ("dequant", "gguf_q6_k", "raw_f32_exact_local64"),
        (
            "dequant_cast",
            "gguf_q5_k",
            "raw_f32_bf16_input_exact_local64",
        ),
        (
            "linear",
            "gguf_q5_k",
            "f32_rocblas_exact_values_bf16_bf16_out",
        ),
        (
            "linear",
            "gguf_q5_k",
            "f32_rocblas_exact_values_bf16_f32_out",
        ),
        # WPF-H5C/H5I production-ordered and H5L weight-major F32 consumers
        # plus raw-Q5/Q6 composites stay gfx1100-only pending a gfx1151 gate.
        *(
            (
                "linear",
                quant,
                f"{prefix}coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_"),
                ("gguf_q5_k", "f32_ordered_"),
                ("gguf_q6_k", "f32_ordered_"),
            )
            for col_tile, row_batch in (
                (4, 8),
                (8, 4),
                (4, 16),
                (8, 8),
                (16, 4),
                (12, 4),
                (8, 10),
                (16, 5),
                (8, 12),
                (12, 8),
            )
            if quant != "gguf_q6_k"
            or (col_tile, row_batch) in {(8, 4), (16, 4), (16, 5)}
            for output_dtype in ("bf16", "f32")
        ),
        *(
            (
                "linear",
                quant,
                f"{prefix}coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_weight_major_"),
                ("gguf_q5_k", "f32_ordered_weight_major_"),
            )
            for col_tile, row_batch, output_dtype in (
                (8, 4, "bf16"),
                (8, 12, "bf16"),
                (16, 5, "bf16"),
                (12, 8, "bf16"),
                (16, 4, "bf16"),
                (16, 5, "f32"),
                (8, 10, "f32"),
            )
        ),
        *(
            (
                "linear",
                "gguf_q6_k",
                f"f32_ordered_weight_major_coltile{col_tile}_"
                f"rowbatch{row_batch}_bf16_{output_dtype}_out",
            )
            for col_tile, row_batch, output_dtype in (
                (16, 5, "bf16"),
                (16, 4, "bf16"),
                (16, 5, "f32"),
            )
        ),
        # H5X exact tile-K-col Q5 producers/consumers are W7900-only until an
        # independent gfx1151 layout/resource/performance gate qualifies them.
        *(
            (
                layer,
                quant,
                f"{prefix}coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for layer, quant, prefix in (
                ("dequant", "gguf_q5_k", "raw_f32_exact_tile_k_col_"),
                (
                    "linear",
                    "f32_weight",
                    "ordered_weight_major_tile_k_col_",
                ),
                (
                    "linear",
                    "gguf_q5_k",
                    "f32_ordered_weight_major_tile_k_col_",
                ),
            )
            for col_tile, row_batch, output_dtype in (
                (8, 4, "bf16"),
                (16, 5, "bf16"),
                (16, 5, "f32"),
                (8, 10, "f32"),
            )
        ),
        # H5Y exact activation-tile-K-row packs/consumers are likewise
        # W7900-only pending an independent gfx1151 transfer gate.
        *(
            (
                "activation_pack",
                "bf16",
                f"tile_k_row_coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for col_tile, row_batch, output_dtype, _weight_layout in (
                (8, 4, "bf16", "tile_k_col"),
                (8, 12, "bf16", "row_major"),
                (16, 5, "bf16", "tile_k_col"),
                (12, 8, "bf16", "row_major"),
                (16, 5, "f32", "tile_k_col"),
                (8, 10, "f32", "tile_k_col"),
            )
        ),
        *(
            (
                "linear",
                quant,
                f"{prefix}{weight_layout}_activation_tile_k_row_"
                f"coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_weight_major_"),
                ("gguf_q5_k", "f32_ordered_weight_major_"),
            )
            for col_tile, row_batch, output_dtype, weight_layout in (
                (8, 4, "bf16", "tile_k_col"),
                (8, 12, "bf16", "row_major"),
                (16, 5, "bf16", "tile_k_col"),
                (12, 8, "bf16", "row_major"),
                (16, 5, "f32", "tile_k_col"),
                (8, 10, "f32", "tile_k_col"),
            )
        ),
        # H7G exact padded-row Q5 consumers are gfx1100-only pending an
        # independent gfx1151 physical/performance transfer gate.
        *(
            (
                "linear",
                quant,
                f"{prefix}{weight_layout}_activation_tile_k_row_"
                f"padded_compute_coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_weight_major_"),
                ("gguf_q5_k", "f32_ordered_weight_major_"),
            )
            for col_tile, row_batch, output_dtype, weight_layout in (
                (8, 12, "bf16", "row_major"),
                (16, 5, "bf16", "tile_k_col"),
                (16, 5, "f32", "tile_k_col"),
                (8, 10, "f32", "tile_k_col"),
            )
        ),
        # H8A's resident-plane composites remain gfx1100-only; gfx1151 has no
        # package capability or independently qualified owner/cache policy.
        *(
            (
                "linear",
                "gguf_q5_k",
                "f32_resident_ordered_weight_major_tile_k_col_"
                "activation_tile_k_row_padded_compute_coltile16_rowbatch5_"
                f"bf16_{output_dtype}_out",
            )
            for output_dtype in ("bf16", "f32")
        ),
        # H7H exact full-group Q5 consumers are separately scoped to gfx1100.
        *(
            (
                "linear",
                quant,
                f"{prefix}{weight_layout}_activation_tile_k_row_"
                f"full_group_compute_coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_weight_major_"),
                ("gguf_q5_k", "f32_ordered_weight_major_"),
            )
            for col_tile, row_batch, output_dtype, weight_layout in (
                (8, 4, "bf16", "tile_k_col"),
                (12, 8, "bf16", "row_major"),
            )
        ),
        # H6E exact Q6 activation-row consumers are separately scoped to
        # gfx1100 pending their standalone physical/performance gate.
        *(
            (
                "linear",
                quant,
                f"{prefix}weight_major_row_major_activation_tile_k_row_"
                f"coltile{col_tile}_rowbatch{row_batch}_"
                f"bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_"),
                ("gguf_q6_k", "f32_ordered_"),
            )
            for col_tile, row_batch, output_dtype in (
                (16, 5, "bf16"),
                (16, 4, "bf16"),
                (16, 5, "f32"),
            )
        ),
        # H6U exact DPP-reduction candidates remain gfx1100-only unless their
        # standalone W7900 screen and a later gfx1151 transfer both pass.
        *(
            (
                "linear",
                quant,
                f"{prefix}weight_major_row_major_activation_tile_k_row_"
                f"dpp_wave_reduction_coltile{col_tile}_"
                f"rowbatch{row_batch}_bf16_{output_dtype}_out",
            )
            for quant, prefix in (
                ("f32_weight", "ordered_"),
                ("gguf_q6_k", "f32_ordered_"),
            )
            for col_tile, row_batch, output_dtype in (
                (16, 5, "bf16"),
                (16, 4, "bf16"),
                (16, 5, "f32"),
            )
        ),
        # Rejected WPF-1B producer/MMQ primitives remain gfx1100-only
        # diagnostic evidence, with no runtime policy owner on either backend.
        ("activation_quant", "q8_1_d4s4_f32", "bf16"),
        ("activation_quant", "q8_1_d8s8_f32", "bf16"),
        ("activation_quant", "q8_1_d8r8s8_f32", "bf16"),
        *(
            (
                "linear",
                quant,
                f"mmq32_q8_1_{producer}_f32_bf16_{output_dtype}_out",
            )
            for quant in ("gguf_q5_k", "gguf_q6_k")
            for producer in ("d4s4", "d8s8", "d8r8s8")
            for output_dtype in ("bf16", "f32")
        ),
        # Q4 local32 LM-head ownership is W7900-only pending an independent gate.
        (
            "linear",
            "gguf_q4_k",
            "local32_fixed_meta_gemv_decode_bf16_f32_out",
        ),
        # Paired-output SWAR Q5 reconstruction is W7900-only pending an independent gate.
        (
            "linear",
            "gguf_q5_k",
            "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        (
            "linear_pair",
            "gguf_q5_k",
            "wave32x2_swar_pair_fixed_meta_gemv_decode_bf16_bf16_out",
        ),
        (
            "attention_projection_quad",
            "gguf_q5_k+gguf_q6_k+gguf_q6_k+gguf_q5_k",
            "mixed_local32_q5_swar_pair_fixed_meta_gemv_decode_bf16_f32_out",
        ),
        # Heterogeneous Q5/Q6 pair reuse is W7900-only pending an independent gate.
        (
            "attention_projection_quad",
            "gguf_q5_k+gguf_q6_k+gguf_q6_k+gguf_q5_k",
            "mixed_pair_reuse_local32_fixed_meta_pack8_gemv_decode_bf16_f32_out",
        ),
        # Laguna compact/persistent routing is W7900-only pending independent gates.
        (
            "laguna_sigmoid_router_topk",
            "f32",
            "correction_bias_compact_wave32",
        ),
        (
            "laguna_router_topk",
            "f32",
            "bf16_hidden_correction_bias_persistent_wave_top10",
        ),
        (
            "speculative_cycle",
            "w4_gguf",
            "native_v1_b2_target_graph",
        ),
        (
            "speculative_cycle",
            "w4_gguf",
            "native_v1_b2_proposal_graph",
        ),
    }
)
_GFX1151_OVERRIDES = {
    ("linear", "gguf_q4_k_t16_v1", "dense_rowtile_gemv_bf16_bf16_out"):
        gguf_q4_k_t16_dense_rowtile_bf16_bf16_out,
    ("linear", "gguf_iq4_xs", "local32_rows_gemv_bf16_bf16_out"):
        _gguf_iq4_xs_local32_rows_gfx1151,
    (
        "linear_pair_silu", "gguf_iq4_xs+gguf_q4_k_t16_v1", "iq4_q4_pair_silu_bf16_bf16_out",
    ): partial(_gguf_mixed_pair_silu_gfx1151, reverse=False),
    (
        "linear_pair_silu", "gguf_q4_k_t16_v1+gguf_iq4_xs", "q4_iq4_pair_silu_bf16_bf16_out",
    ): partial(_gguf_mixed_pair_silu_gfx1151, reverse=True),
    (
        "linear_pair_silu",
        "gguf_iq4_xs",
        "local32_pair_silu_bf16_bf16_out",
    ): partial(launch_local32_dual_silu, prefer_col4=True),
    # Source-faithful Vulkan DMMV output-row reuse, adapted without Vulkan's
    # rejected wave64/local64 geometry: one retained local256 block owns two
    # adjacent F16 columns, shares the BF16 activation load/conversion, and
    # reduces both exact accumulator trees through one barrier.
    (
        "attention_projection+head_rmsnorm+partial_rotary+kv_write",
        "fp16_weight+laguna_f32_weight",
        "global_fixedk_nontemporal_bf16_f32_spans",
    ): laguna_global_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
    (
        "attention_projection+head_rmsnorm+partial_rotary+kv_write",
        "fp16_weight+laguna_f32_weight",
        "swa_fixedk_nontemporal_bf16_f32_spans",
    ): laguna_swa_f16_projection_head_kv_nontemporal_tile2_bf16_spans,
    # F3Q caches 24 of 128 FP32 state rows across the GDN dependency barrier.
    # Its 15 KiB LDS footprint preserves four resident blocks on gfx1151.
    (
        "gdn_recurrent_rmsnorm_gate",
        "gguf_qwen35",
        "bf16_indexed_singleton",
    ): qwen35_gdn_recurrent_rmsnorm_gate_indexed_shared_statecache24_lowp_bf16,
    # fp16-state sibling for the production route (half-sized per-slot state);
    # rows < 8 delegate to the plain fp16 indexed wrapper inside the wrapper.
    (
        "gdn_recurrent_rmsnorm_gate",
        "gguf_qwen35",
        "bf16_indexed_singleton_fp16state",
    ): qwen35_gdn_recurrent_rmsnorm_gate_indexed_shared_statecache24_lowp_bf16_fp16state,
    # The GGUF short-context batch route. The scalar-tree c1-exact kernel that
    # gfx1100 registers under this shared name diverges from gfx1151's
    # established paged-c1 arithmetic at model scale, so this backend keeps the
    # generic reduction and pins its geometry to the c4/c8-proven 256-thread
    # shape: the generic rows<=2 1024-thread fast path diverges over p512/d128.
    # PARO does not resolve this name; it owns
    # ``bf16_context_batch_c1_exact_paro_spans``, which is aliased to the
    # c1-exact callable below and is deliberately absent from this table.
    (
        "paged_attn_decode",
        "w4_paro",
        "bf16_context_batch_c1_exact_spans",
    ): qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_spans,
    (
        "router_logits",
        "f32",
        "bf16_hidden",
    ): qwen35_router_logits_bf16_f32w,
    (
        "linear",
        "gguf_q5_k_t16_v1",
        "t16_gemv_rowtile_bf16_bf16_out",
    ): _gguf_q5_k_t16_gemv_rowtile_gfx1151_bf16_bf16_out,
    (
        "linear",
        "gguf_q8_0_t16_v1",
        "wmma_prefill_bf16_bf16_out",
    ): gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out,
    (
        "linear",
        "gguf_q8_0_t16_v1",
        "t16_wmma_prefill_bf16_bf16_out",
    ): gguf_q8_0_t16_wmma_prefill_auto_4wave_bf16_bf16_out,
    # The explicit two-operand form of the same launch: the schedule must stay
    # the four-wave one on this backend, or the f16w route would silently fall
    # back to the gfx1100 two-wave default.
    (
        "linear",
        "gguf_q8_0_t16_v1",
        "t16_wmma_prefill_f16w_bf16_bf16_out",
    ): gguf_q8_0_t16_wmma_prefill_auto_4wave_f16w_bf16_bf16_out,
    (
        "linear",
        "gguf_q4_k",
        "pack8_wmma_prefill_bf16_bf16_out",
    ): gguf_q4_k_pack8_wmma_prefill_gfx1151_bf16_bf16_out,
    (
        "linear",
        "gguf_q6_k",
        "wmma_prefill_bf16_bf16_out",
    ): gguf_q6_k_wmma_prefill_16x32_bf16_bf16_out,
    (
        "linear",
        "gguf_q4_k_t16_v1",
        "t16_wmma_prefill_bf16_bf16_out",
    ): gguf_q4_k_t16_wmma_prefill_gfx1151_bf16_bf16_out,
    (
        "linear",
        "gguf_q5_k_t16_v1",
        "t16_wmma_prefill_bf16_bf16_out",
    ): gguf_q5_k_t16_wmma_prefill_gfx1151_bf16_bf16_out,
    # B2 P1: F16-staged activation siblings, admitted unselected; the
    # bf16 routers above stay the selected strict fallback.
    (
        "linear",
        "gguf_q4_k_t16_v1",
        "t16_wmma_prefill_fp16_in_bf16_out",
    ): gguf_q4_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out,
    (
        "linear",
        "gguf_q4_k_t16_v1",
        "t16_wmma_prefill_shared_b_fp16_in_bf16_out",
    ): gguf_q4_k_t16_wmma_prefill_shared_b_fp16_in_bf16_out,
    (
        "linear",
        "gguf_q5_k_t16_v1",
        "t16_wmma_prefill_fp16_in_bf16_out",
    ): gguf_q5_k_t16_wmma_prefill_gfx1151_fp16_in_bf16_out,
    (
        "linear",
        "gguf_q6_k_t16_v1",
        "t16_wmma_prefill_bf16_bf16_out",
    ): gguf_q6_k_t16_wmma_prefill_gfx1151_bf16_bf16_out,
    (
        "linear",
        "gguf_q6_k_t16_qmicro_planar_v1",
        "t16_wmma_prefill_bf16_bf16_out",
    ): gguf_q6_k_t16_qmicro_planar_wmma_prefill_gfx1151_bf16_bf16_out,
}
_GFX1100_MODULES = (
    "hipengine.kernels.hip_gfx1100.attention",
    "hipengine.kernels.hip_gfx1100.attention.maple_attention",
    "hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention",
    "hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa_wmma",
    "hipengine.kernels.hip_gfx1100.convert",
    "hipengine.kernels.hip_gfx1100.fused",
    "hipengine.kernels.hip_gfx1100.linear",
    "hipengine.kernels.hip_gfx1100.linear.dense_f16_gemm",
    "hipengine.kernels.hip_gfx1100.linear.dense_small_n",
    "hipengine.kernels.hip_gfx1100.linear_attn",
    "hipengine.kernels.hip_gfx1100.moe",
    "hipengine.kernels.hip_gfx1100.moe.maple_moe",
    "hipengine.kernels.hip_gfx1100.norm",
    "hipengine.kernels.hip_gfx1100.quant",
    "hipengine.kernels.hip_gfx1100.quant.gguf_k_selected_prefill",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_selected_prefill",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_mmq_prefill",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_prefill",
    "hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_t16_gemv",
    "hipengine.kernels.hip_gfx1100.quant.qwen4_exp_routed_f16",
    "hipengine.kernels.hip_gfx1100.quant.qwen4_exp_shared_experts",
    "hipengine.kernels.hip_gfx1100.quant.gguf_screened_head",
    "hipengine.kernels.hip_gfx1100.quant.maple_ternary",
    "hipengine.kernels.hip_gfx1100.rotary",
    "hipengine.kernels.hip_gfx1100.runtime",
    "hipengine.kernels.hip_gfx1100.sampling",
    "hipengine.kernels.hip_gfx1100.smoke",
    "hipengine.kernels.hip_gfx1100.speculative",
    "hipengine.kernels.hip_gfx1100.wmma",
)


def import_gfx1100_kernel_modules() -> None:
    """Import every gfx1100 kernel module so import-time registrations run.

    Several gfx1100 kernel modules register their kernels at module import
    time. Importing a module is a once-per-process side effect, so callers that
    need those registrations to exist (the alias pass below, the unit-test
    conftest baseline snapshot) must trigger the imports through this helper
    instead of assuming a previous caller already did.
    """

    for module_name in _GFX1100_MODULES:
        import_module(module_name)


def register_gfx1151_kernels(*, replace: bool = False) -> None:
    """Register gfx1151 aliases for the current gfx1100 kernel key space."""

    import_gfx1100_kernel_modules()

    from hipengine.kernels.hip_gfx1100.moe.router import (
        QWEN4_ROUTER_FIXED_VARIANT,
        qwen4_router_logits_f32_k2048_e256_vector_dpp_exact,
    )

    from hipengine.kernels.hip_gfx1100.linear_attn.gdn import paro_gdn_prefill_rowsplit_segments_fp16

    from hipengine.kernels.hip_gfx1100.attention.flash_prefill_wmma import (
        qwen35_flash_prefill_wmma_bf16_token_major,
    )

    flash_key = KernelKey(_capability("BACKEND"), "full_attn_prefill", "w4_paro", "flash_bf16_token_major")
    if replace or not is_registered(flash_key):
        register(flash_key, qwen35_flash_prefill_wmma_bf16_token_major, replace=replace)

    paro_key = KernelKey(_capability("BACKEND"), "gdn_prefill_recurrent", "w4_paro", "fp16_rowsplit_segments")
    if replace or not is_registered(paro_key):
        register(paro_key, paro_gdn_prefill_rowsplit_segments_fp16, replace=replace)

    router_key = KernelKey(_capability("BACKEND"), "router_logits", "f32", QWEN4_ROUTER_FIXED_VARIANT)
    if replace or not is_registered(router_key):
        register(router_key, qwen4_router_logits_f32_k2048_e256_vector_dpp_exact, replace=replace)

    dense_pair_key = KernelKey(_capability("BACKEND"), "qsa_dense_prefill", "bf16_kv", QSA_DENSE_HEAD_PAIR_VARIANT)
    if replace or not is_registered(dense_pair_key):
        register(dense_pair_key, qwen4_qsa_dense_head_pair_spans, replace=replace)

    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import (
        DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT,
        DENSE_BF16_K2048_ROWTILE8_VARIANT,
        QWEN4_GDN_COEFF_PAIR_VARIANT,
        dense_gemv_bf16w_k2048_rowtile8,
        dense_gemv_bf16w_k2048_rowtile8_col2,
        qwen4_gdn_coeff_pair_f32,
    )
    coeff_key = KernelKey(_capability("BACKEND"), "linear_pair", "f32", QWEN4_GDN_COEFF_PAIR_VARIANT)
    if replace or not is_registered(coeff_key):
        register(coeff_key, qwen4_gdn_coeff_pair_f32, replace=replace)
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q5_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out,
        gguf_q5_k_selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out,
        gguf_q5_k_selected_grouped_k512_col4_gemv_bf16_bf16_out,
        Q5_GROUPED_K512_PINGPONG_VARIANT,
        DOWN_K512_DECODE_BLOCK_VARIANT,
        GR_DOWN_K256_COL2_DPP_VARIANT,
        GR_UP_K256_DPP_VARIANT,
        GR_UP_K256_PARALLEL_PREFILL_VARIANT,
        GR_DOWN_WMMA_SMALL_M_VARIANT,
        GR_UP_WMMA_SMALL_M_VARIANT,
        qwen4_exp_gr_down_inject_wmma_small_m,
        qwen4_exp_gr_up_mean_wmma_small_m,
        Q5_GATE_DECODE_BLOCK_VARIANT,
        Q6_GROUPED_K512_COL8_COALESCED_VARIANT,
        Q6_GROUPED_K512_COL8_DPP_VARIANT,
        qwen4_exp_gr_down_k256_col2_dpp_decode,
        qwen4_exp_gr_up_mean_k256_dpp_decode,
        gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32,
        gguf_q5_k_selected_pack8_gemv_bf16_bf16_out,
        gguf_q6_k_selected_pack8_gemv_bf16_bf16_out,
        gguf_q5_k_selected_k512_block_t32_decode_bf16_bf16_out,
        gguf_q6_k_selected_k512_block_t32_decode_bf16_bf16_out,
        gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out,
        gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out,
        gguf_q6_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out,
        gguf_q6_k_selected_grouped_k512_col4_gemv_bf16_bf16_out,
        gguf_q6_k_selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out,
        gguf_q6_k_selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out,
        Q6_VOCAB_FIXED_DECODE_VARIANT,
        Q8_BLOCK_STAGE_PREFILL_VARIANT,
        Q8_FIXED_DECODE_VARIANT,
        gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out,
        Q8_FIXED_PREFILL_VARIANT,
        Q8_GROUP4_PREFILL_VARIANT,
        gguf_q8_0_gemv_coltile8_rowbatch8_dpp_block_stage4_f32_f32_out,
        gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out,
        gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out,
        gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out,
        gguf_q8_0_head_fourrows_f32, gguf_q8_0_head_pairrows_f32,
        gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out,
        gguf_q8_0_group5_pack8_f32_f32_out,
    )
    q5_wmma = KernelKey(_capability("BACKEND"), "linear", "gguf_q5_k", "wmma128_bf16_bf16_out")
    if replace or not is_registered(q5_wmma):
        register(q5_wmma, gguf_q5_k_wmma_prefill_gfx1151_bf16_bf16_out, replace=replace)
    for quant, variant, fn in (
        (
            "gguf_q6_k",
            "wmma_m256_bf16_bf16_out",
            gguf_q6_k_wmma_m256_gfx1151_bf16_bf16_out,
        ),
        (
            "gguf_q8_0_t16_v1",
            "t16_wmma_m256_bf16_bf16_out",
            gguf_q8_0_t16_wmma_m256_gfx1151_bf16_bf16_out,
        ),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", quant, variant)
        if replace or not is_registered(key):
            register(key, fn, replace=replace)
    from hipengine.kernels.hip_gfx1100.moe.inkling2_route_tiles import launch_decode_routes
    routes = KernelKey(_capability('BACKEND'), 'inkling2_router', 'f32', 'top8_128')
    if replace or not is_registered(routes):
        register(routes, launch_decode_routes, replace=replace)
    group5 = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "group5_pack8_f32_f32_out")
    if replace or not is_registered(group5):
        register(group5, gguf_q8_0_group5_pack8_f32_f32_out, replace=replace)
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
        Q4_GATE_DECODE_NATIVE_VARIANT,
        gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out,
        gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out,
        gguf_q4_k_selected_wavecol_pairrows_routebranch_f32,
        gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out,
        gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out,
    )
    for layer, launchers in (
        ("linear", TILE256_LAUNCHERS),
        ("linear_pair_silu", TILE256_PAIR_LAUNCHERS),
    ):
        for quant, launch in launchers.items():
            key = KernelKey(_capability("BACKEND"), layer, quant, TILE256_VARIANT)
            if replace or not is_registered(key):
                register(key, launch, replace=replace)

    for variant, launch in (
        (DENSE_BF16_K2048_ROWTILE8_VARIANT, dense_gemv_bf16w_k2048_rowtile8),
        (DENSE_BF16_K2048_ROWTILE8_COL2_VARIANT, dense_gemv_bf16w_k2048_rowtile8_col2),
    ):
        key = KernelKey(_capability("BACKEND"), "dense_gemv", "bf16", variant)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    from hipengine.kernels.hip_gfx1151.hy4_routed_sum import hy4_routed_sum
    from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import mtp_mul_f32

    mul_key = KernelKey(_capability("BACKEND"), "elementwise", "fp32", "mul")
    if replace or not is_registered(mul_key):
        register(mul_key, mtp_mul_f32, replace=replace)

    q6_vocab_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q6_k", Q6_VOCAB_FIXED_DECODE_VARIANT)
    if replace or not is_registered(q6_vocab_key):
        register(q6_vocab_key, gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out, replace=replace)

    for variant, launch in (
        ("head_pairrows_f32", gguf_q8_0_head_pairrows_f32),
        ("head_fourrows_f32", gguf_q8_0_head_fourrows_f32),
        (Q8_FIXED_DECODE_VARIANT, gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out),
        ("coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out",
         gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out),
        (Q8_FIXED_PREFILL_VARIANT,
         gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out),
        (Q8_GROUP4_PREFILL_VARIANT,
         gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out),
        (Q8_BLOCK_STAGE_PREFILL_VARIANT, gguf_q8_0_gemv_coltile8_rowbatch8_dpp_block_stage4_f32_f32_out),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", variant)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    for variant, launch in (
        (GR_DOWN_K256_COL2_DPP_VARIANT, qwen4_exp_gr_down_k256_col2_dpp_decode),
        (GR_UP_K256_DPP_VARIANT, qwen4_exp_gr_up_mean_k256_dpp_decode),
        (GR_DOWN_WMMA_SMALL_M_VARIANT, qwen4_exp_gr_down_inject_wmma_small_m),
        (GR_UP_WMMA_SMALL_M_VARIANT, qwen4_exp_gr_up_mean_wmma_small_m),
    ):
        key = KernelKey(_capability("BACKEND"), "gr_decode", "gguf_q8_0", variant)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    gr_prefill_key = KernelKey(_capability("BACKEND"), "linear+gr_gated_mean", "gguf_q8_0",
                               GR_UP_K256_PARALLEL_PREFILL_VARIANT)
    if replace or not is_registered(gr_prefill_key):
        register(gr_prefill_key,
                 gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_wave_scale_dpp_k256_full_rows_parallel_f32,
                 replace=replace)

    for quant, shuffle, dpp in (
        ("gguf_q5_k", gguf_q5_k_selected_grouped_k512_col4_gemv_bf16_bf16_out,
         gguf_q5_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out),
        ("gguf_q6_k", gguf_q6_k_selected_grouped_k512_col4_gemv_bf16_bf16_out,
         gguf_q6_k_selected_grouped_k512_col4_dpp_gemv_bf16_bf16_out),
    ):
        for tile, launch in (("col4", shuffle), ("col4_dpp", dpp)):
            key = KernelKey(_capability("BACKEND"), "linear", quant,
                            f"selected_grouped_k512_{tile}_gemv_bf16_bf16_out")
            if replace or not is_registered(key):
                register(key, launch, replace=replace)

    q5_pingpong = KernelKey(_capability("BACKEND"), "linear", "gguf_q5_k", Q5_GROUPED_K512_PINGPONG_VARIANT)
    if replace or not is_registered(q5_pingpong):
        register(q5_pingpong, gguf_q5_k_selected_grouped_k512_col4_dpp_pingpong_gemv_bf16_bf16_out, replace=replace)

    for variant, launch in (
        (Q6_GROUPED_K512_COL8_DPP_VARIANT, gguf_q6_k_selected_grouped_k512_col8_dpp_gemv_bf16_bf16_out),
        (Q6_GROUPED_K512_COL8_COALESCED_VARIANT, gguf_q6_k_selected_grouped_k512_col8_dpp_coalesced_gemv_bf16_bf16_out),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", "gguf_q6_k", variant)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    for quant, launch in (
        ("gguf_q5_k", gguf_q5_k_selected_k512_block_t32_decode_bf16_bf16_out),
        ("gguf_q6_k", gguf_q6_k_selected_k512_block_t32_decode_bf16_bf16_out),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", quant, DOWN_K512_DECODE_BLOCK_VARIANT)
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    for quant, launch in (
        ("gguf_q5_k", gguf_q5_k_selected_pack8_gemv_bf16_bf16_out),
        ("gguf_q6_k", gguf_q6_k_selected_pack8_gemv_bf16_bf16_out),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", quant, "selected_batch_pack8_bf16_bf16_out")
        if replace or not is_registered(key):
            register(key, launch, replace=replace)

    gate_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q5_k",
                         "selected_k2048_dpp_decode_bf16_bf16_out")
    if replace or not is_registered(gate_key):
        register(gate_key, gguf_q5_k_selected_k2048_dpp_decode_bf16_bf16_out, replace=replace)
    block_gate_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q5_k", Q5_GATE_DECODE_BLOCK_VARIANT)
    if replace or not is_registered(block_gate_key):
        register(block_gate_key, gguf_q5_k_selected_k2048_block_t32_decode_bf16_bf16_out, replace=replace)

    fused_gate_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", Q4_GATE_DECODE_NATIVE_VARIANT)
    if replace or not is_registered(fused_gate_key):
        register(fused_gate_key, gguf_q4_k_selected_dual_silu_logical128_k2048_t32_gemv_bf16_bf16_out,
                 replace=replace)

    from hipengine.kernels.hip_gfx1100.quant.gguf_q5_k_q8_1_selected_prefill import (
        Q5K_REPAIR_NATIVE_VARIANT,
        Q5K_RISK_TOKEN_PACKED_VARIANT,
        gguf_q5_k_selected_dual_sparse_exact_repair_k2048_dpp_bf16,
        gguf_q5_k_selected_dual_wmma_iu8_risk_token_packed_bf16,
    )

    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_selected_prefill import (
        Q4K_REPAIR_WAVE32_VARIANT,
        Q4K_RISK_TOKEN_PACKED_VARIANT,
        gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16,
        gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16,
    )

    q4_pack_key = KernelKey(_capability("BACKEND"), "moe_linear", "gguf_q4_k", Q4K_RISK_TOKEN_PACKED_VARIANT)
    if replace or not is_registered(q4_pack_key):
        register(q4_pack_key, gguf_q4_k_selected_dual_wmma_iu8_risk_token_packed_bf16, replace=replace)

    q4_repair_key = KernelKey(_capability("BACKEND"), "moe_linear", "gguf_q4_k", Q4K_REPAIR_WAVE32_VARIANT)
    if replace or not is_registered(q4_repair_key):
        register(q4_repair_key, gguf_q4_k_selected_dual_sparse_exact_repair_k2048_wave32_bf16, replace=replace)

    packed_key = KernelKey(_capability("BACKEND"), "moe_linear", "gguf_q5_k", Q5K_RISK_TOKEN_PACKED_VARIANT)
    if replace or not is_registered(packed_key):
        register(packed_key, gguf_q5_k_selected_dual_wmma_iu8_risk_token_packed_bf16, replace=replace)

    repair_key = KernelKey(_capability("BACKEND"), "moe_linear", "gguf_q5_k", Q5K_REPAIR_NATIVE_VARIANT)
    if replace or not is_registered(repair_key):
        register(repair_key, gguf_q5_k_selected_dual_sparse_exact_repair_k2048_dpp_bf16, replace=replace)

    pair_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", "selected_wavecol_pairrows_f32")
    if replace or not is_registered(pair_key):
        register(pair_key, gguf_q4_k_selected_wavecol_pairrows_routebranch_f32, replace=replace)

    for variant, launch in (
        ("selected_wavecol_aligned_gemv_f32_f32_out", gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out),
        ("selected_wavecol_uniform_gemv_f32_f32_out", gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out),
        ("selected_wavecol_uniform_fixed_gemv_f32_f32_out", gguf_q4_k_selected_wavecol_uniform_fixed_gemv_f32_f32_out),
    ):
        decode_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", variant)
        if replace or not is_registered(decode_key):
            register(decode_key, launch, replace=replace)

    sum_key = KernelKey(_capability("BACKEND"), "moe_weighted_sum", "fp32", "ordered")
    if replace or not is_registered(sum_key):
        register(sum_key, hy4_routed_sum, replace=replace)

    # Grouped expert projection on raw Q4_K with exact int8 weights: tiles of 16
    # rows of one expert on the int8 WMMA unit. Hy4DeviceSession composes it
    # with ``hy4_expert_stage_i8`` from the same module.
    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import hy4_expert_gemm_q4k_i8, hy4_expert_gemm_q8_i8

    grouped_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", "grouped_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(grouped_key):
        register(grouped_key, hy4_expert_gemm_q4k_i8, replace=replace)

    from hipengine.kernels.hip_gfx1151.hy4_expert_super import hy4_expert_gate_up_super, hy4_expert_gemm_super

    super_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", "grouped_superblock_wmma_prefill_f32_f32")
    if replace or not is_registered(super_key):
        register(super_key, hy4_expert_gemm_super, replace=replace)
    gate_up_key = KernelKey(_capability("BACKEND"), "moe_gate_up", "gguf_q4_k", "grouped_superblock_swiglu_f32")
    if replace or not is_registered(gate_up_key):
        register(gate_up_key, hy4_expert_gate_up_super, replace=replace)
    for layer, variant, launcher in (
        ('linear', 'single_part_superblock_f32', hy4_expert_gemm_super),
        ('moe_gate_up', 'single_part_swiglu_f32', hy4_expert_gate_up_super),
    ):
        key = KernelKey(_capability('BACKEND'), layer, 'gguf_q4_k', variant)
        if replace or not is_registered(key):
            register(key, launcher, replace=replace)

    # Hy4.1 Flash routed experts: INT4 group-128 codes with BF16 scales.
    from functools import partial

    from hipengine.kernels.hip_gfx1151 import ternary_g128

    for ggml_type, quant in ternary_g128.QUANT_NAMES.items():
        for variant, launch in ternary_g128.VARIANTS.items():
            key = KernelKey(_capability("BACKEND"), "linear", quant, variant)
            if replace or not is_registered(key):
                register(key, partial(launch, ggml_type), replace=replace)
    from hipengine.kernels.hip_gfx1151.int4_g128_expert import (
        int4_g128_gate_up, int4_g128_gemm, int4_g128_selected, int4_g128_selected_shared,
    )

    for layer, variant, launcher in (
        ("linear", "selected_gemv_f32_f32_out", int4_g128_selected),
        ("linear", "selected_dot4_decode_f32", int4_g128_selected),
        ("linear", "selected_dot4_shared_rows_f32", int4_g128_selected_shared),
        ("linear", "grouped_fp16_wmma_prefill_f32", int4_g128_gemm),
        ("moe_gate_up", "grouped_fp16_wmma_swiglu_f32", int4_g128_gate_up),
    ):
        key = KernelKey(_capability("BACKEND"), layer, "int4_g128", variant)
        if replace or not is_registered(key):
            register(key, launcher, replace=replace)

    from hipengine.kernels.hip_gfx1151.attention.hy4_value import (
        full_scores, full_strided_value, half_scores, half_values, wmma_scores,
    )

    for variant, product in (('strided_fp32', full_scores), ('strided_fp16_acc32', half_scores),
                             ('wmma_score_fp16_acc32', wmma_scores)):
        score_key = KernelKey(_capability('BACKEND'), 'attention_score', 'fp32', variant)
        if replace or not is_registered(score_key):
            register(score_key, product, replace=replace)

    for variant, product in (('full_strided_solution', full_strided_value), ('wmma_fp16_acc32', half_values)):
        value_key = KernelKey(_capability('BACKEND'), 'attention_value', 'fp32', variant)
        if replace or not is_registered(value_key):
            register(value_key, product, replace=replace)

    from hipengine.kernels.hip_gfx1151.attention.hy4_fused import fused_attention
    from hipengine.kernels.hip_gfx1151.hy4_dense_fp16 import dense_fp16

    for layer, quant, variant, launcher in (
        ("attention_prefill", "fp32", "shared_history_fused_fp16_acc32", fused_attention),
        ("linear", "gguf_q8_0", "panel_fp16_wmma_prefill_f32", dense_fp16),
    ):
        key = KernelKey(_capability("BACKEND"), layer, quant, variant)
        if replace or not is_registered(key):
            register(key, launcher, replace=replace)

    # Per-head Q8_0 projections on the same tiling (expert = head).
    grouped_q8_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "grouped_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(grouped_q8_key):
        register(grouped_q8_key, hy4_expert_gemm_q8_i8, replace=replace)

    from hipengine.kernels.hip_gfx1151.hy4_expert_i8 import (
        hy4_decode_heads_q8_rows, hy4_decode_panel_q8, hy4_decode_panel_q8_rows, hy4_decode_q4, hy4_dense_panel_q8_i8, hy4_dense_panel_q8_single, hy4_head_panel_q8_i8,
    )

    routed_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", "selected_dot4_decode_f32")
    if replace or not is_registered(routed_key):
        register(routed_key, hy4_decode_q4, replace=replace)
    decode_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "dense_panel_dot4_group16_decode_f32")
    if replace or not is_registered(decode_key):
        register(decode_key, hy4_decode_panel_q8, replace=replace)
    # Up to 8 rows, for the verify pass of speculative decoding.
    from hipengine.kernels.hip_gfx1151.hy4_glue import hy4_bf16_rows

    for quant, variant, launcher in (("gguf_q8_0", "dense_panel_dot4_rows_decode_f32", hy4_decode_panel_q8_rows),
                                     ("gguf_q8_0", "head_panel_dot4_rows_decode_f32", hy4_decode_heads_q8_rows),
                                     ("bf16", "dense_shared_rows_f32", hy4_bf16_rows)):
        rows_key = KernelKey(_capability("BACKEND"), "linear", quant, variant)
        if replace or not is_registered(rows_key):
            register(rows_key, launcher, replace=replace)
    single_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "dense_panel_single_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(single_key):
        register(single_key, hy4_dense_panel_q8_single, replace=replace)

    panel_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "dense_panel_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(panel_key):
        register(panel_key, hy4_dense_panel_q8_i8, replace=replace)
    head_panel_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "head_panel_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(head_panel_key):
        register(head_panel_key, hy4_head_panel_q8_i8, replace=replace)
    head_single_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", "head_panel_single_i8_wmma_prefill_f32_f32")
    if replace or not is_registered(head_single_key):
        register(head_single_key, hy4_head_panel_q8_i8, replace=replace)

    # LDS-staged f32 dense Q8_0 tile. A production-gate candidate, not a default:
    # it is measured 1.23x to 2.22x faster than the exact coltile leaf across all
    # six Q8_0 dense projections of a layer step (see
    # ``benchmarks/results/2026-09-29-dp8-staged-f32-dense-family/``), but its
    # output is NOT bit-identical to that leaf, so selecting it requires the
    # ``docs/EXECUTION-PROFILES.md`` production gate rather than strict parity.
    # Nothing selects it by default; see ``_raw_k_staged_f32_dispatch`` in
    # ``hipengine.runtime.gguf_linear``.
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_gr_staged_f32 import (
        gr_staged_f32_up,
    )

    staged_key = KernelKey(_capability("BACKEND"), "linear", "gguf_q8_0", _capability("STAGED_F32_VARIANT"))
    if replace or not is_registered(staged_key):
        register(staged_key, gr_staged_f32_up, replace=replace)

    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_prefill import (
        gguf_q8_0_selected_grouped_blockscale_prefill_bf16_bf16_out,
        gguf_q8_0_selected_grouped_blockscale_guarded_prefill_bf16_bf16_out,
    )
    blockscale_key = KernelKey(
        _capability("BACKEND"), "linear", "gguf_q8_0",
        "selected_grouped_blockscale_prefill_bf16_bf16_out",
    )
    if replace or not is_registered(blockscale_key):
        register(blockscale_key, gguf_q8_0_selected_grouped_blockscale_prefill_bf16_bf16_out,
                 replace=replace)
    guarded_key = KernelKey(
        _capability("BACKEND"), "linear", "gguf_q8_0",
        "selected_grouped_blockscale_guarded_prefill_bf16_bf16_out",
    )
    if replace or not is_registered(guarded_key):
        register(guarded_key, gguf_q8_0_selected_grouped_blockscale_guarded_prefill_bf16_bf16_out,
                 replace=replace)
    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        qwen4_exp_gdn_decode_rowsplit_f32,
        qwen4_exp_gdn_prefill_rowsplit_f32,
        qwen4_exp_gdn_prescale_prefill_f32,
        qwen4_exp_gdn_prefill_tiled16_dpp_f32,
        qwen4_exp_gdn_prefill_tiled16_multi_f32,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
        gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out,
    )
    from hipengine.kernels.hip_gfx1100.quant.qwen4_exp_q5_1 import (
        qwen4_exp_q5_1_selected_weighted_sum_warp256_fast_bf16_bf16_out,
    )
    for warp_key, warp_fn in (
        (KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k",
                   "selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out"),
         gguf_q4_k_selected_dual_q8_1_dp4a_silu_warp256_gemv_bf16_bf16_out),
        (KernelKey(_capability("BACKEND"), "linear", "gguf_q5_1",
                   "selected_weighted_sum_warp256_fast_bf16_bf16_out"),
         qwen4_exp_q5_1_selected_weighted_sum_warp256_fast_bf16_bf16_out),
    ):
        if replace or not is_registered(warp_key):
            register(warp_key, warp_fn, replace=replace)
    prescale_key = KernelKey(_capability("BACKEND"), "gdn_recurrence_norm_gate", "f32_state",
                             "qwen4exp_sigmoid_prescale_prefill")
    if replace or not is_registered(prescale_key):
        register(prescale_key, qwen4_exp_gdn_prescale_prefill_f32, replace=replace)
    rowsplit_key = KernelKey(
        _capability("BACKEND"), "gdn_recurrence_norm_gate", "f32_state",
        "qwen4exp_gdn_rowsplit_prefill",
    )
    if replace or not is_registered(rowsplit_key):
        register(rowsplit_key, qwen4_exp_gdn_prefill_rowsplit_f32, replace=replace)
    rowsplit_decode_key = KernelKey(
        _capability("BACKEND"), "gdn_recurrence_norm_gate", "f32_state",
        "qwen4exp_gdn_rowsplit_decode",
    )
    if replace or not is_registered(rowsplit_decode_key):
        register(
            rowsplit_decode_key, qwen4_exp_gdn_decode_rowsplit_f32, replace=replace
        )
    from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
        QSA_HEAD_QUAD_SINGLE_EXP_VARIANT,
        QSA_ORDERED_C1_VARIANT,
        QSA_ORDERED_DENSE_C1_VARIANT,
        QSA_ORDERED_ROWS_VARIANT,
        QSA_SPLIT_VARIANT,
        qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32,
        qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32,
        qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32,
        qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32,
        qwen4_exp_qsa_split_sparse_f32,
    )
    quad_single_exp_key = KernelKey(
        _capability("BACKEND"), "qsa_sparse_attention", "bf16_kv", QSA_HEAD_QUAD_SINGLE_EXP_VARIANT,
    )
    if replace or not is_registered(quad_single_exp_key):
        register(quad_single_exp_key, qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_quad_single_exp_rows_f32, replace=replace)
    ordered_c1_key = KernelKey(_capability("BACKEND"), "qsa_sparse_attention", "bf16_kv", QSA_ORDERED_C1_VARIANT)
    if replace or not is_registered(ordered_c1_key):
        register(ordered_c1_key, qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_c1_f32, replace=replace)
    dense_c1_key = KernelKey(_capability("BACKEND"), "qsa_sparse_attention", "bf16_kv", QSA_ORDERED_DENSE_C1_VARIANT)
    if replace or not is_registered(dense_c1_key):
        register(dense_c1_key, qwen4_exp_qsa_attention_paged_bf16_ordered_dense_c1_f32, replace=replace)
    ordered_rows_key = KernelKey(
        _capability("BACKEND"), "qsa_sparse_attention", "bf16_kv", QSA_ORDERED_ROWS_VARIANT)
    if replace or not is_registered(ordered_rows_key):
        register(ordered_rows_key, qwen4_exp_qsa_sparse_attention_paged_bf16_ordered_rows_f32, replace=replace)
    split_key = KernelKey(
        _capability("BACKEND"), "qsa_sparse_attention", "bf16_kv", QSA_SPLIT_VARIANT)
    if replace or not is_registered(split_key):
        register(split_key, qwen4_exp_qsa_split_sparse_f32, replace=replace)
    dpp_key = KernelKey(
        _capability("BACKEND"), "gdn_recurrence_norm_gate", "f32_state",
        "qwen4exp_gdn_tiled16_dpp_prefill",
    )
    if replace or not is_registered(dpp_key):
        register(dpp_key, qwen4_exp_gdn_prefill_tiled16_dpp_f32, replace=replace)
    multi_key = KernelKey(
        _capability("BACKEND"), "gdn_recurrence_norm_gate", "f32_state",
        "qwen4exp_gdn_tiled16_multi_prefill",
    )
    if replace or not is_registered(multi_key):
        register(multi_key, qwen4_exp_gdn_prefill_tiled16_multi_f32, replace=replace)
    from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
        qwen4_exp_grouped_rmsnorm_bf16_f32_f16,
    )
    publish_key = KernelKey(
        _capability("BACKEND"), "gr_grouped_rmsnorm", "bf16_f32", "f32_f16_publish",
    )
    if replace or not is_registered(publish_key):
        register(publish_key, qwen4_exp_grouped_rmsnorm_bf16_f32_f16, replace=replace)

    from hipengine.kernels.hip_gfx1100.timesfm.registered import (
        register_timesfm_kernels as register_timesfm_shared,
    )
    timesfm_keys = register_timesfm_shared(_capability("BACKEND"), replace=replace)
    source_keys = [key for key in registered_keys() if key.backend == _SOURCE_BACKEND]
    for key in source_keys:
        if (key.layer, key.quant, key.variant) in _GFX1151_ALIAS_EXCLUSIONS:
            continue
        target_key = KernelKey(_capability("BACKEND"), key.layer, key.quant, key.variant)
        # TimesFM launchers bind an architecture; do not alias gfx1100 closures.
        if target_key in timesfm_keys:
            continue
        if not replace and is_registered(target_key):
            continue
        source_fn = resolve(
            backend=key.backend,
            layer=key.layer,
            quant=key.quant,
            variant=key.variant,
        )
        register(
            target_key,
            _GFX1151_OVERRIDES.get((key.layer, key.quant, key.variant), source_fn),
            replace=replace,
        )
    short_attention_key = KernelKey(
        _capability("BACKEND"), "paged_attn_decode", "w4_paro",
        "bf16_context_batch_threads1024_spans",
    )
    if replace or not is_registered(short_attention_key):
        register(
            short_attention_key,
            partial(qwen35_paged_full_attn_decode_context_bf16_batch_fixed256_threads_spans,
                    threads=1024),
            replace=replace,
        )
    q6_integer_mmq_key = KernelKey(
        _capability("BACKEND"),
        "linear",
        "gguf_q6_k_t16_qmicro_planar_v1",
        "t16_q8_1_planar_integer_mmq64x64_bf16_bf16_out",
    )
    if replace or not is_registered(q6_integer_mmq_key):
        register(
            q6_integer_mmq_key,
            gguf_q6_k_t16_qmicro_planar_dense_q8_1_mmq64x64_bf16_bf16_out,
            replace=replace,
        )
    for variant, fn in (
        (
            "t16_wmma_prefill_single_wave_bf16_bf16_out",
            gguf_q4_k_t16_wmma_prefill_bf16_bf16_out,
        ),
        (
            "t16_wmma_prefill_smallm_bf16_bf16_out",
            gguf_q4_k_t16_wmma_prefill_smallm_bf16_bf16_out,
        ),
        (
            "t16_wmma_prefill_shared_b_bf16_bf16_out",
            gguf_q4_k_t16_wmma_prefill_shared_b_bf16_bf16_out,
        ),
        (
            "t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out",
            gguf_q4_k_t16_wmma_prefill_shared_b3w8r3_bf16_bf16_out,
        ),
    ):
        key = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k_t16_v1", variant)
        if replace or not is_registered(key):
            register(key, fn, replace=replace)
    single = KernelKey(_capability("BACKEND"), "linear", "gguf_q4_k", "pack8_t128_bf16_bf16_out")
    if replace or not is_registered(single):
        register(single, _q4_pack8_t128, replace=replace)
    q4_pack8_decode_pair_key = KernelKey(
        _capability("BACKEND"),
        "linear_pair",
        "gguf_q4_k",
        "pack8_dual_decode_bf16_bf16_out",
    )
    if replace or not is_registered(q4_pack8_decode_pair_key):
        register(
            q4_pack8_decode_pair_key,
            gguf_q4_k_pack8_dual_prefill_bf16_bf16_out,
            replace=replace,
        )
    q4_pack8_decode_pair_silu_key = KernelKey(
        _capability("BACKEND"),
        "linear_pair_silu",
        "gguf_q4_k",
        "pack8_dual_decode_bf16_bf16_out",
    )
    if replace or not is_registered(q4_pack8_decode_pair_silu_key):
        register(
            q4_pack8_decode_pair_silu_key,
            gguf_q4_k_pack8_dual_silu_bf16_bf16_out,
            replace=replace,
        )
    q4_pack8_decode_pair_silu_t128_key = KernelKey(
        _capability("BACKEND"),
        "linear_pair_silu",
        "gguf_q4_k",
        "pack8_dual_decode_t128_bf16_bf16_out",
    )
    if replace or not is_registered(q4_pack8_decode_pair_silu_t128_key):
        register(
            q4_pack8_decode_pair_silu_t128_key,
            _qwen35_08b_q4_pack8_dual_silu_t128,
            replace=replace,
        )
    q4_t16_sidecar_pair_silu_key = KernelKey(
        _capability("BACKEND"),
        "linear_pair_silu",
        "gguf_q4_k",
        "t16_sidecar_dual_decode_bf16_bf16_out",
    )
    if replace or not is_registered(q4_t16_sidecar_pair_silu_key):
        register(
            q4_t16_sidecar_pair_silu_key,
            gguf_q4_k_t16_dense_dual_local32_silu_bf16_bf16_out,
            replace=replace,
        )
    q4_t16_dual_interleaved_pair_silu_key = KernelKey(
        _capability("BACKEND"),
        "linear_pair_silu",
        "gguf_q4_k",
        "t16_dual_interleaved_sidecar_decode_bf16_bf16_out",
    )
    if replace or not is_registered(
        q4_t16_dual_interleaved_pair_silu_key
    ):
        register(
            q4_t16_dual_interleaved_pair_silu_key,
            gguf_q4_k_t16_dense_dual_interleaved_tile2_local32_silu_bf16_bf16_out,
            replace=replace,
        )


# Muse Glimmer decode grouped-GEMV wave counts per launch group, retaining
# the Strix Halo tuning. Each choice keeps decode logits bit-identical.
MUSE_GLIMMER_DECODE_GEMV_WAVES = {
    "attn_group": 2,
    "attn_output": 4,
    "ffn_group": 1,
    "ffn_down": 1,
}

register_gfx1151_kernels()
register_backend_kernels = register_gfx1151_kernels

__all__ = [
    "TARGET_ARCH",
    "MUSE_GLIMMER_DECODE_GEMV_WAVES",
    "register_backend_kernels",
    "register_gfx1151_kernels",
]


def register_vibevoice_kernels():
    from hipengine.kernels.hip_gfx1100.vibevoice.registered import register_vibevoice_kernels as register_shared
    register_shared('hip_gfx1151')


def register_vibevoice_q4_kernels():
    from hipengine.kernels.hip_gfx1100.vibevoice.q4 import register_vibevoice_q4_kernels as register_q4
    register_q4('hip_gfx1151')


def register_timesfm_kernels():
    from hipengine.kernels.hip_gfx1100.timesfm.registered import register_timesfm_kernels as register_shared
    register_shared("hip_gfx1151")


register_timesfm_kernels()
register_vibevoice_kernels()
