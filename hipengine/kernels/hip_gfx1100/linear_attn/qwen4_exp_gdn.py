"""Raw-pointer strict Qwen4Exp GDN decode wrapper."""

from __future__ import annotations

import ctypes
from hipengine.kernels.indexed_state import indexed_state_indices
from pathlib import Path

import numpy as np

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.gdn_output_gate import normalize_gdn_output_gate_type
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("qwen4_exp_gdn.hip")
_OUTPUT_NAME = "qwen4_exp_gdn.so"
_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 4 + (ctypes.c_void_p,)
_PREFILL_ARGS = (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,)
_PREPARE_ARGS = (ctypes.c_void_p,) * 10 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,)
_GATE_ARGS = (ctypes.c_void_p,) * 3 + (ctypes.c_int64,) * 3 + (ctypes.c_void_p,)
_STATE_LAYOUT_ARGS = (ctypes.c_void_p,) * 2 + (ctypes.c_int64,) * 3 + (ctypes.c_int32, ctypes.c_void_p)
_STATE_INPLACE_ARGS = (ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p)
_TRANSPOSED_DECODE_ARGS = (ctypes.c_void_p,) * 7 + (ctypes.c_int64,) * 4 + (ctypes.c_void_p,)
_INDEXED_ARGS = (ctypes.c_void_p,) * 10 + (ctypes.c_int64,) * 10 + (ctypes.c_void_p,)

QWEN4_EXP_GDN_INDEXED_MAX_ROWS = 64
"""Admitted row width of the indexed decode ABI.

Mirrors ``kQwen4ExpGdnIndexedMaxRows`` in ``qwen4_exp_gdn.hip``; the two must
agree. The bound exists so a work item cannot ask for an unbounded state slab
or an unbounded grid.y; it is wider than the serving campaign's C1..C8 range.
"""

QWEN4_EXP_GDN_INDEXED_MAX_STATE_SLOTS = 4096
"""Admitted slab width of the indexed decode ABI.

Mirrors ``kQwen4ExpGdnIndexedMaxStateSlots`` in ``qwen4_exp_gdn.hip``. The device
rejects a duplicate-slot batch with a shared-memory bitmap over the declared
slab, so the slab is bounded to keep that bitmap a fixed 512 bytes.
"""


def _qwen4_gdn_output_gate_build_options(
    output_gate_type: str,
) -> tuple[str, tuple[str, ...]]:
    gate_type = normalize_gdn_output_gate_type(
        output_gate_type, field="output_gate_type"
    )
    if gate_type == "sigmoid":
        return "", ()
    return f"_{gate_type}", ("-DHIPENGINE_QWEN4_GDN_OUTPUT_GATE_SILU=1",)


def plan_qwen4_exp_gdn_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    output_gate_type: str = "sigmoid",
) -> BuildArtifact:
    suffix, extra_flags = _qwen4_gdn_output_gate_build_options(output_gate_type)
    return plan_hip_build(
        sources=[_SOURCE],
        family="qwen4_exp_gdn",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=extra_flags,
        output_name=f"qwen4_exp_gdn{suffix}.so",
    )


def build_qwen4_exp_gdn(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
    dry_run: bool = False,
    load: bool = True,
    require_cached: bool = False,
    output_gate_type: str = "sigmoid",
) -> ctypes.CDLL | BuildArtifact:
    suffix, extra_flags = _qwen4_gdn_output_gate_build_options(output_gate_type)
    return build_hip(
        sources=[_SOURCE],
        family="qwen4_exp_gdn",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        extra_flags=extra_flags,
        output_name=f"qwen4_exp_gdn{suffix}.so",
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def build_qwen4_exp_gdn_dpp(
    *, compiler_version=None, cache_root=None, require_cached=False, load=True,
    multi_column=False, output_gate_type="sigmoid",
):
    suffix, gate_flags = _qwen4_gdn_output_gate_build_options(output_gate_type)
    flags = ("-DHIPENGINE_QWEN4_GDN_DPP=1", *gate_flags)
    if multi_column:
        flags += ("-DHIPENGINE_QWEN4_GDN_MULTI_COLUMN=1",)
    return build_hip(
        sources=[_SOURCE], family="qwen4_exp_gdn_multi" if multi_column else "qwen4_exp_gdn_dpp", profile="decode",
        cache_root=cache_root, compiler_version=compiler_version,
        extra_flags=flags,
        output_name=f"qwen4_exp_gdn_dpp{suffix}.so", require_cached=require_cached, load=load,
    )


def qwen4_exp_gdn_prefill_tiled16_dpp_f32(*args, library=None, **kwargs):
    library = library or build_qwen4_exp_gdn_dpp()
    return qwen4_exp_gdn_prefill_tiled16_f32(*args, library=library, **kwargs)


def qwen4_exp_gdn_prefill_tiled16_multi_f32(*args, library=None, **kwargs):
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    return qwen4_exp_gdn_prefill_tiled16_f32(*args, library=library, **kwargs)


def qwen4_exp_gdn_decode_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    output_ptr: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run one strict FP32-state Qwen4Exp decode recurrence with sigmoid gate."""

    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim <= 0 or head_v_dim <= 0:
        raise ValueError("head dimensions must be positive")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_decode_f32",
        _ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        output_ptr,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def _qwen4_exp_gdn_state_transpose_f32(
    source_ptr: int, destination_ptr: int, heads: int, key_dim: int,
    value_dim: int, *, strict_to_transposed: bool, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_exp_gdn_state_transpose_f32", _STATE_LAYOUT_ARGS, ctypes.c_int)
    error = fn(source_ptr, destination_ptr, heads, key_dim, value_dim, int(strict_to_transposed), stream)
    if int(error) != HIP_SUCCESS: runtime.check(int(error))


def qwen4_exp_gdn_state_strict_to_transposed_f32(*args, **kwargs) -> None:
    kwargs["strict_to_transposed"] = True
    _qwen4_exp_gdn_state_transpose_f32(*args, **kwargs)


def qwen4_exp_gdn_state_transposed_to_strict_f32(*args, **kwargs) -> None:
    kwargs["strict_to_transposed"] = False
    _qwen4_exp_gdn_state_transpose_f32(*args, **kwargs)


def qwen4_exp_gdn_state_transpose_inplace_f32(state_ptr: int, matrices: int, dimension: int, *, stream: int = 0, library=None, runtime=None) -> None:
    library = library or build_qwen4_exp_gdn(load=True); runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_exp_gdn_state_transpose_inplace_f32", _STATE_INPLACE_ARGS, ctypes.c_int)
    error = fn(state_ptr, matrices, dimension, stream)
    if int(error) != HIP_SUCCESS: runtime.check(int(error))


def qwen4_exp_gdn_decode_transposed_f32(query_ptr: int, key_ptr: int, value_ptr: int, beta_ptr: int, decay_ptr: int, state_ptr: int, core_ptr: int, num_k_heads: int, num_v_heads: int, head_k_dim: int, head_v_dim: int, *, stream: int = 0, library=None, runtime=None) -> None:
    library = library or build_qwen4_exp_gdn(load=True); runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_exp_gdn_decode_transposed_f32", _TRANSPOSED_DECODE_ARGS, ctypes.c_int)
    error = fn(query_ptr, key_ptr, value_ptr, beta_ptr, decay_ptr, state_ptr, core_ptr, num_k_heads, num_v_heads, head_k_dim, head_v_dim, stream)
    if int(error) != HIP_SUCCESS: runtime.check(int(error))


def qwen4_exp_gdn_prefill_prepare_f32(
    conv_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    beta_ptr: int,
    decay_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Prepare exact Qwen4Exp normalized Q/K and recurrent scalars."""

    if tokens <= 0 or num_k_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("invalid Qwen4Exp GDN prepare geometry")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_prepare_f32",
        _PREPARE_ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr, a_ptr,
        query_ptr, key_ptr, value_ptr, beta_ptr, decay_ptr,
        tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim, stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_prefill_sigmoid_gate_f32(
    core_ptr: int,
    output_gate_ptr: int,
    norm_weight_ptr: int,
    tokens: int,
    num_v_heads: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply Qwen4Exp sigmoid output gate and RMSNorm in place."""

    if tokens <= 0 or num_v_heads <= 0 or head_v_dim <= 0:
        raise ValueError("invalid Qwen4Exp GDN gate geometry")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_sigmoid_gate_f32",
        _GATE_ARGS,
        ctypes.c_int,
    )
    error = fn(
        core_ptr, output_gate_ptr, norm_weight_ptr,
        tokens, num_v_heads, head_v_dim, stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_peer_prefill_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    query_ptr: int,
    key_ptr: int,
    value_ptr: int,
    output_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the compact peer-wave32 Qwen4Exp GDN prefill chain."""

    from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
        qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_f32,
    )

    runtime = runtime or get_hip_runtime()
    qwen4_exp_gdn_prefill_prepare_f32(
        conv_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        query_ptr,
        key_ptr,
        value_ptr,
        beta_logits_ptr,
        alpha_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_f32(
        query_ptr,
        key_ptr,
        value_ptr,
        beta_logits_ptr,
        alpha_ptr,
        recurrent_state_ptr,
        output_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    qwen4_exp_gdn_prefill_sigmoid_gate_f32(
        output_ptr,
        output_gate_ptr,
        norm_weight_ptr,
        tokens,
        num_v_heads,
        head_v_dim,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen4_exp_gdn_prefill_columnwarps_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    core_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the column-warp (llama-layout) FP32-state GDN recurrence."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("column-warp GDN prefill requires 128x128 heads")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    args = (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,)
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_columnwarps_f32",
        args,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        core_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def _qwen4_exp_gdn_core_norm_gate(
    symbol: str,
    core_ptr: int,
    output_gate_ptr: int,
    norm_weight_ptr: int,
    tokens: int,
    num_v_heads: int,
    head_v_dim: int,
    *,
    stream: int,
    library: ctypes.CDLL | None,
    runtime: HipRuntime | None,
) -> None:
    if tokens <= 0 or num_v_heads <= 0 or head_v_dim <= 0:
        raise ValueError("GDN norm/gate needs positive sizes")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 3 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    runtime.check(
        fn(
            ctypes.c_void_p(core_ptr),
            ctypes.c_void_p(output_gate_ptr),
            ctypes.c_void_p(norm_weight_ptr),
            ctypes.c_int64(tokens),
            ctypes.c_int64(num_v_heads),
            ctypes.c_int64(head_v_dim),
            ctypes.c_void_p(stream),
        )
    )


def qwen4_exp_gdn_core_norm_gate_f32(
    core_ptr: int, output_gate_ptr: int, norm_weight_ptr: int,
    tokens: int, num_v_heads: int, head_v_dim: int,
    *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """In-place per-head RMS norm, weight and sigmoid gate: the strict parent
    geometry, one 32-thread workgroup per (token, head)."""

    _qwen4_exp_gdn_core_norm_gate(
        "hipengine_qwen4_exp_gdn_core_norm_gate_f32",
        core_ptr, output_gate_ptr, norm_weight_ptr, tokens, num_v_heads,
        head_v_dim, stream=stream, library=library, runtime=runtime,
    )


def qwen4_exp_gdn_core_norm_gate_waves_f32(
    core_ptr: int, output_gate_ptr: int, norm_weight_ptr: int,
    tokens: int, num_v_heads: int, head_v_dim: int,
    *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """The same norm/gate with eight (token, head) pairs per workgroup;
    bit-identical to the per-pair parent."""

    _qwen4_exp_gdn_core_norm_gate(
        "hipengine_qwen4_exp_gdn_core_norm_gate_waves_f32",
        core_ptr, output_gate_ptr, norm_weight_ptr, tokens, num_v_heads,
        head_v_dim, stream=stream, library=library, runtime=runtime,
    )


def qwen4_exp_gdn_decode_rowsplit_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    output_ptr: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Row-split Qwen4Exp GDN decode step with the norm/gate epilogue.

    Same operands and outputs as :func:`qwen4_exp_gdn_decode_f32`. The state
    is read and written once with both dot products in registers; the result
    differs from the column-major decode owner by FP32 summation order.
    """

    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("row-split GDN decode requires 128x128 heads")
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_decode_rowsplit_f32",
        _ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr,
        a_ptr, norm_weight_ptr, recurrent_state_ptr, output_ptr,
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_indexed_state_indices(
    state_indices: object, *, rows: int, state_slots: int
) -> np.ndarray:
    """Validate per-row state-slot indices for the indexed decode ABI.

    Returns a contiguous ``int64`` vector of ``rows`` entries in ``[0,
    state_slots)``. This is the authoritative admission check for the primitive:
    the kernel sees only a device pointer and can reject a malformed batch but
    cannot report which row was wrong.

    **Slots must be distinct.** Each row is one independent request's decode
    step, so two rows naming one slot would both read the same initial state and
    both write it: the surviving state would depend on block completion order,
    which is an ownership violation rather than numerical drift. The kernel also
    rejects a duplicate batch as a whole (see the device kernel), but a caller
    that ignores this check has already lost the ability to tell which request
    was dropped.
    """

    return indexed_state_indices(
        state_indices, rows=rows, state_slots=state_slots,
        max_rows=QWEN4_EXP_GDN_INDEXED_MAX_ROWS,
        max_state_slots=QWEN4_EXP_GDN_INDEXED_MAX_STATE_SLOTS,
        operation='GDN', state_name='recurrent state',
    )


def qwen4_exp_gdn_decode_rowsplit_indexed_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    output_ptr: int,
    state_indices_ptr: int,
    *,
    rows: int,
    state_slots: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_row_stride: int | None = None,
    scalar_row_stride: int | None = None,
    gate_row_stride: int | None = None,
    output_row_stride: int | None = None,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Row-split Qwen4Exp GDN decode for independent rows over state slots.

    The multi-row form of :func:`qwen4_exp_gdn_decode_rowsplit_f32`. Row ``r``
    of every packed operand is one independent request's decode step, and row
    ``r`` reads and writes exactly the recurrent-state slot
    ``state_indices[r]`` (an ``int64[rows]`` device vector). Slots no row
    selects are not touched, so a ragged active subset leaves the other
    requests' state byte-identical.

    Each block runs the single-row owner's instruction sequence on its own row,
    so one row's output and final state are that owner's bytes at the same
    inputs. ``recurrent_state_ptr`` addresses a ``[state_slots][num_v_heads]
    [128][128]`` FP32 slab; the per-row strides default to the tightly packed
    ``2*num_k_heads*128 + num_v_heads*128`` Conv row, ``num_v_heads`` scalar row,
    and ``num_v_heads*128`` gate/output row.

    A slot outside the declared slab is rejected on the device before any write,
    leaving that row's output and every slot unchanged; use
    :func:`qwen4_exp_gdn_indexed_state_indices` to reject it on the host instead.
    """

    count = int(rows)
    slots = int(state_slots)
    if not 1 <= count <= QWEN4_EXP_GDN_INDEXED_MAX_ROWS:
        raise ValueError(
            "indexed GDN decode rows must be in "
            f"1..{QWEN4_EXP_GDN_INDEXED_MAX_ROWS}"
        )
    if slots <= 0:
        raise ValueError("state_slots must be positive")
    if slots > QWEN4_EXP_GDN_INDEXED_MAX_STATE_SLOTS:
        raise ValueError(
            "state_slots must be in "
            f"1..{QWEN4_EXP_GDN_INDEXED_MAX_STATE_SLOTS}"
        )
    if slots < count:
        raise ValueError(
            "state_slots must cover one slot per row (state slab too small)"
        )
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("indexed GDN decode requires 128x128 heads")
    if conv_ptr % 16:
        raise ValueError(
            "conv must be 16-byte aligned for the float4 Q/K loads"
        )
    if state_indices_ptr % 8:
        raise ValueError("state_indices must be 8-byte aligned for int64 loads")
    conv_width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    core_width = num_v_heads * head_v_dim
    resolved_conv_stride = (
        conv_width if conv_row_stride is None else int(conv_row_stride)
    )
    strides = (
        ("conv_row_stride", resolved_conv_stride, conv_width),
        (
            "scalar_row_stride",
            num_v_heads if scalar_row_stride is None else int(scalar_row_stride),
            num_v_heads,
        ),
        (
            "gate_row_stride",
            core_width if gate_row_stride is None else int(gate_row_stride),
            core_width,
        ),
        (
            "output_row_stride",
            core_width if output_row_stride is None else int(output_row_stride),
            core_width,
        ),
    )
    for name, value, minimum in strides:
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        if value < minimum:
            raise ValueError(f"{name} is shorter than one packed row")
    if resolved_conv_stride % 4:
        raise ValueError(
            "conv_row_stride must be a multiple of 4 floats so every row base "
            "stays 16-byte aligned for the float4 Q/K loads"
        )
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_decode_rowsplit_indexed_f32",
        _INDEXED_ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr,
        a_ptr, norm_weight_ptr, recurrent_state_ptr, output_ptr,
        state_indices_ptr, count, slots,
        *(value for _, value, _ in strides),
        num_k_heads, num_v_heads, head_k_dim, head_v_dim, stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_prefill_rowsplit_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    core_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    core_f16_ptr: int = 0,
    state_rows_ptr: int = 0,
    replay_records_ptr: int = 0,
    prefixes_only: bool = False,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Row-split Qwen4Exp GDN prefill recurrence plus the norm/gate epilogue.

    ``core_f16_ptr`` additionally receives ``half(core)`` as F16, the bytes
    the standalone FP32-to-F16 cast would produce from the gated output.
    ``state_rows_ptr`` receives the state after every token
    (``[tokens][num_v_heads][128][128]`` FP32, the recurrent state's layout);
    ``prefixes_only`` omits the last snapshot. The final state always goes
    to ``recurrent_state_ptr``. ``replay_records_ptr`` instead selects the
    ReplaySSM producer: the committed state is left untouched and compact
    FP32 records are written for replay at commit.

    Same operands and outputs as :func:`qwen4_exp_gdn_prefill_tiled16_f32`.
    The recurrence decays the state first and applies the key and query
    scales to the two dot products, so it is not bit-identical to the
    column-warp owners; it differs by FP32 summation order.
    """

    if tokens <= 0:
        raise ValueError("row-split GDN prefill requires at least one token")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("row-split GDN prefill requires 128x128 heads")
    if state_rows_ptr and replay_records_ptr:
        raise ValueError(
            "state_rows_ptr and replay_records_ptr are mutually exclusive"
        )
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    runtime = runtime or get_hip_runtime()
    pointers = [
        conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr,
        a_ptr, norm_weight_ptr, recurrent_state_ptr, core_ptr,
    ]
    dimensions = [tokens, num_k_heads, num_v_heads, head_k_dim, head_v_dim]
    symbol = "hipengine_qwen4_exp_gdn_prefill_rowsplit_f32"
    if replay_records_ptr:
        pointers += [core_f16_ptr or None, replay_records_ptr]
        symbol = "hipengine_qwen4_exp_gdn_prefill_rowsplit_replay_f32"
    elif state_rows_ptr:
        pointers += [core_f16_ptr or None, state_rows_ptr]
        dimensions.append(tokens - int(bool(prefixes_only)))
        symbol = "hipengine_qwen4_exp_gdn_prefill_rowsplit_state_rows_f32"
    elif core_f16_ptr:
        pointers.append(core_f16_ptr)
        symbol += "_f16"
    fn = signed_kernel_fn(
        library,
        symbol,
        (ctypes.c_void_p,) * len(pointers) + (ctypes.c_int64,) * len(dimensions)
        + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    error = fn(*pointers, *dimensions, stream)
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


# The row-split wrapper can publish half(core); a caller checks this attribute
# rather than the variant name before passing ``core_f16_ptr``.
qwen4_exp_gdn_prefill_rowsplit_f32.publishes_f16_image = True
# Any row count from 1 up; the tile-16 owners need at least 16 rows.
qwen4_exp_gdn_prefill_rowsplit_f32.supports_any_rows = True
# It can also write the state after every token (``state_rows_ptr``).
qwen4_exp_gdn_prefill_rowsplit_f32.supports_state_rows = True
# It can also leave the committed state read-only and write ReplaySSM records
# (``replay_records_ptr``).
qwen4_exp_gdn_prefill_rowsplit_f32.supports_replay_records = True


def qwen4_exp_gdn_prefill_tiled16_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    core_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run exact token-tile-16 Qwen4Exp GDN prefill at 32 or 48 V heads."""

    if tokens < 16:
        raise ValueError("tile-16 GDN prefill requires at least 16 tokens")
    if num_k_heads != 16 or num_v_heads not in (32, 48):
        raise ValueError("tile-16 GDN prefill requires 16K and 32V or 48V heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("tile-16 GDN prefill requires 128x128 heads")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_tiled16_f32",
        _PREFILL_ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        core_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_prefill_wy_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    core_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the chunked triangular/Woodbury-Young GDN prefill (GD-4).

    Same ABI and the same Q/K normalization as the production tile-16 route;
    only the recurrence algebra differs.  FP32 operands.  Built and measured as
    GD-4's decision experiment: correct, but slower than every route that
    matters.  See
    ``benchmarks/results/2026-10-01-qwen4exp-gd4-wy-kernel-built/``.
    """

    if num_k_heads != 16 or num_v_heads not in (32, 48):
        raise ValueError("chunked GDN prefill requires 16K and 32V or 48V heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("chunked GDN prefill requires 128x128 heads")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_wy_f32",
        _PREFILL_ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        core_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_prefill_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    output_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    _register_state: bool = False,
    _wave_norm: bool = False,
    _narrow_index: bool = False,
    _prescale: bool = False,
) -> None:
    """Run exact serial-order FP32-state Qwen4Exp recurrence for token rows."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim <= 0 or head_v_dim <= 0:
        raise ValueError("head dimensions must be positive")
    if _register_state and (head_k_dim != 128 or head_v_dim != 128):
        raise ValueError("register-state GDN requires Dk=Dv=128")
    if _narrow_index:
        limit = 2**31 - 1
        qkv_width = (2 * num_k_heads + num_v_heads) * 128
        if num_v_heads > limit // (128 * 128) or tokens > limit // qkv_width:
            raise ValueError("narrow-index GDN element offsets exceed int32")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        ("hipengine_qwen4_exp_gdn_prescale_prefill_f32" if _prescale else
         "hipengine_qwen4_exp_gdn_wave_norm_narrow_prefill_f32" if _narrow_index else
         "hipengine_qwen4_exp_gdn_wave_norm_prefill_f32" if _wave_norm else
         "hipengine_qwen4_exp_gdn_register_prefill_f32" if _register_state
         else "hipengine_qwen4_exp_gdn_prefill_f32"),
        _PREFILL_ARGS,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        output_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_prefill_w32_f32(
    conv_ptr: int,
    output_gate_ptr: int,
    alpha_ptr: int,
    beta_logits_ptr: int,
    dt_bias_ptr: int,
    a_ptr: int,
    norm_weight_ptr: int,
    recurrent_state_ptr: int,
    core_ptr: int,
    tokens: int,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Run the 32-warp/block (PF-5 M6) FP32-state GDN recurrence."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if num_k_heads <= 0 or num_v_heads <= 0 or num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by positive num_k_heads")
    if head_k_dim != 128 or head_v_dim != 128:
        raise ValueError("32-warp GDN prefill requires 128x128 heads")
    library = library or build_qwen4_exp_gdn(load=True)
    runtime = runtime or get_hip_runtime()
    args = (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,)
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gdn_prefill_w32_f32",
        args,
        ctypes.c_int,
    )
    error = fn(
        conv_ptr,
        output_gate_ptr,
        alpha_ptr,
        beta_logits_ptr,
        dt_bias_ptr,
        a_ptr,
        norm_weight_ptr,
        recurrent_state_ptr,
        core_ptr,
        tokens,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        stream,
    )
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


def qwen4_exp_gdn_register_prefill_f32(*args, **kwargs):
    qwen4_exp_gdn_prefill_f32(*args, **kwargs, _register_state=True)

def qwen4_exp_gdn_wave_norm_prefill_f32(*args, **kwargs):
    qwen4_exp_gdn_prefill_f32(*args, **kwargs, _register_state=True, _wave_norm=True)


def qwen4_exp_gdn_wave_norm_narrow_prefill_f32(*args, **kwargs):
    """Run the diagnostic D128 wave-norm route with 32-bit indexing."""

    qwen4_exp_gdn_prefill_f32(
        *args, **kwargs, _register_state=True, _wave_norm=True, _narrow_index=True
    )


def qwen4_exp_gdn_prescale_prefill_f32(*args, **kwargs):
    """Reuse normalized Q/K across value columns on the 16/32/128 route."""
    qwen4_exp_gdn_prefill_f32(
        *args, **kwargs, _register_state=True, _wave_norm=True,
        _narrow_index=True, _prescale=True,
    )


def qwen4_exp_gdn_restore_row(
    matrix_ptr: int, conv_ptr: int, matrix_rows_ptr: int, conv_rows_ptr: int,
    matrix_bytes: int, conv_bytes: int, rows: int, row: int, layers: int,
    *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Restore one verified matrix and convolution snapshot per layer."""
    pointers = (matrix_ptr, conv_ptr, matrix_rows_ptr, conv_rows_ptr)
    if not 0 <= row < rows or not 1 <= layers <= 65535:
        raise ValueError('invalid verified state row or layer count')
    if any(n <= 0 or n % 16 for n in (*pointers, matrix_bytes, conv_bytes)):
        raise ValueError('state buffers and layer strides must be 16-byte aligned')
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    fn = signed_kernel_fn(
        library, 'hipengine_qwen4_exp_gdn_restore_row',
        (ctypes.c_void_p,) * 4 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    error = fn(*pointers, matrix_bytes, conv_bytes, rows, row, layers, stream)
    if int(error) != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


def qwen4_exp_gdn_restore_conv_row(
    conv_ptr: int, conv_rows_ptr: int, conv_bytes: int, rows: int, row: int,
    layers: int, *, stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Restore one verified convolution snapshot per layer."""
    if not 0 <= row < rows or not 1 <= layers <= 65535:
        raise ValueError('invalid verified conv row or layer count')
    if not conv_ptr or not conv_rows_ptr:
        raise ValueError('conv buffers must be non-null')
    if conv_ptr % 16 or conv_rows_ptr % 16 or conv_bytes <= 0 or conv_bytes % 16:
        raise ValueError('conv buffers and layer stride must be 16-byte aligned')
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    fn = signed_kernel_fn(
        library, 'hipengine_qwen4_exp_gdn_restore_conv_row',
        (ctypes.c_void_p,) * 2 + (ctypes.c_int64,) * 4 + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    error = fn(conv_ptr, conv_rows_ptr, conv_bytes, rows, row, layers, stream)
    if int(error) != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


def qwen4_exp_gdn_replay_rowsplit_f32(
    recurrent_state_ptr: int, replay_records_ptr: int, layers: int,
    tokens: int, accepted: int, num_k_heads: int, num_v_heads: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Replay accepted compact FP32 records into every GDN layer's state."""
    if not 1 <= layers <= 65535:
        raise ValueError('replay layers must be in 1..65535')
    if tokens <= 0 or not 0 <= accepted <= tokens:
        raise ValueError('replay accepted tokens must be in 0..tokens')
    if num_k_heads <= 0 or num_k_heads > 64 or num_v_heads <= 0 or num_v_heads > 256:
        raise ValueError('replay head counts exceed kernel bounds')
    if num_v_heads % 4:
        raise ValueError('replay value heads must be a multiple of 4')
    if not recurrent_state_ptr or not replay_records_ptr:
        raise ValueError('replay buffers must be non-null')
    if recurrent_state_ptr % 16 or replay_records_ptr % 16:
        raise ValueError('replay buffers must be 16-byte aligned')
    library = library or build_qwen4_exp_gdn_dpp(multi_column=True)
    fn = signed_kernel_fn(
        library, 'hipengine_qwen4_exp_gdn_replay_rowsplit_f32',
        (ctypes.c_void_p,) * 2 + (ctypes.c_int64,) * 5 + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    error = fn(
        recurrent_state_ptr, replay_records_ptr, layers, tokens, accepted,
        num_k_heads, num_v_heads, stream,
    )
    if int(error) != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


# One job of qwen4_exp_gdn_commit_chains_f32: addresses of the live convolution history and of the
# convolution inputs of a request in a layer, then the rows it keeps.
QWEN4_EXP_GDN_COMMIT_JOB = 3


def _launch_chains(symbol: str, pointers: tuple, sizes: tuple, stream, library, runtime) -> None:
    if not all(pointers) or any(pointer % 16 for pointer in pointers):
        raise ValueError(f"GDN chain operands must be non-null and 16-byte aligned, got {[hex(p) for p in pointers]}")
    fn = signed_kernel_fn(
        library or build_qwen4_exp_gdn_dpp(multi_column=True), symbol,
        (ctypes.c_void_p,) * len(pointers) + (ctypes.c_int64,) * len(sizes) + (ctypes.c_void_p,), ctypes.c_int)
    error = fn(*pointers, *sizes, stream)
    if int(error) != HIP_SUCCESS:
        (runtime or get_hip_runtime()).check(int(error))


def qwen4_exp_gdn_rowsplit_chains_f32(
    conv_ptr: int, output_gate_ptr: int, alpha_ptr: int, beta_logits_ptr: int, dt_bias_ptr: int, a_ptr: int,
    norm_weight_ptr: int, recurrent_state_ptr: int, core_ptr: int, ring_ptr: int, chains_ptr: int,
    chains: int, rows: int, num_k_heads: int, num_v_heads: int, places: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """:func:`qwen4_exp_gdn_prefill_rowsplit_f32` for several requests in one launch, which notes its updates.

    ``chains`` is ``int32[chains, 4]``: a request's first row, its rows, its state slot, and the word that
    says where its updates are in the layer's ring of ``places`` places per slot (GdnUpdates in the source).
    """
    _launch_chains(
        "hipengine_qwen4_exp_gdn_rowsplit_chains_f32",
        (conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr, a_ptr, norm_weight_ptr,
         recurrent_state_ptr, core_ptr, ring_ptr, chains_ptr),
        (chains, rows, num_k_heads, num_v_heads, places), stream, library, runtime)


def qwen4_exp_gdn_decode_updates_f32(
    conv_ptr: int, output_gate_ptr: int, alpha_ptr: int, beta_logits_ptr: int, dt_bias_ptr: int, a_ptr: int,
    norm_weight_ptr: int, recurrent_state_ptr: int, output_ptr: int, state_indices_ptr: int, ring_ptr: int,
    words_ptr: int, *, rows: int, state_slots: int, num_k_heads: int, num_v_heads: int, places: int,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """:func:`qwen4_exp_gdn_decode_rowsplit_indexed_f32`, which notes its updates instead of writing the states.

    ``words`` is ``int64[rows]`` and says for each row where its slot's updates are in the ring.
    """
    _launch_chains(
        "hipengine_qwen4_exp_gdn_decode_updates_f32",
        (conv_ptr, output_gate_ptr, alpha_ptr, beta_logits_ptr, dt_bias_ptr, a_ptr, norm_weight_ptr,
         recurrent_state_ptr, output_ptr, state_indices_ptr, ring_ptr, words_ptr),
        (rows, state_slots, num_k_heads, num_v_heads, places), stream, library, runtime)


def qwen4_exp_gdn_settle_updates_f32(
    states_ptr: int, rings_ptr: int, jobs_ptr: int, jobs: int, layers: int, num_k_heads: int, num_v_heads: int,
    places: int, *, stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Write the states of some slots with all their updates, in every layer.

    ``states`` and ``rings`` hold one address per layer, ``jobs`` is ``int64[jobs, 2]``: a slot and its word.
    """
    _launch_chains("hipengine_qwen4_exp_gdn_settle", (states_ptr, rings_ptr, jobs_ptr),
                   (jobs, layers, num_k_heads, num_v_heads, places), stream, library, runtime)


def qwen4_exp_gdn_commit_chains_f32(
    jobs_ptr: int, jobs: int, channels: int, kernel_size: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Take the kept rows of every request into its convolution histories."""
    _launch_chains("hipengine_qwen4_exp_gdn_commit_conv_jobs_f32", (jobs_ptr,),
                   (jobs, channels, kernel_size), stream, library, runtime)


def register_qwen4_exp_gdn_kernels(*, replace: bool = True) -> None:
    for variant, launch in (
        ("recurrence", qwen4_exp_gdn_rowsplit_chains_f32), ("commit", qwen4_exp_gdn_commit_chains_f32),
    ):
        register(KernelKey("hip_gfx1100", "gdn_chains", "f32_state", variant), launch, replace=replace)
    for variant, launch in (("decode", qwen4_exp_gdn_decode_updates_f32), ("settle", qwen4_exp_gdn_settle_updates_f32)):
        register(KernelKey("hip_gfx1100", "gdn_updates", "f32_state", variant), launch, replace=replace)
    register(
        KernelKey('hip_gfx1100', 'gdn_state_layout', 'f32_state', 'restore_row'),
        qwen4_exp_gdn_restore_row, replace=replace,
    )
    register(
        KernelKey('hip_gfx1100', 'gdn_state_layout', 'f32_state', 'restore_conv_row'),
        qwen4_exp_gdn_restore_conv_row, replace=replace,
    )
    register(
        KernelKey('hip_gfx1100', 'gdn_state_layout', 'f32_state', 'replay_rowsplit'),
        qwen4_exp_gdn_replay_rowsplit_f32, replace=replace,
    )
    registrations = {
        "qwen4exp_sigmoid_strict": qwen4_exp_gdn_decode_f32,
        "qwen4exp_sigmoid_strict_prefill": qwen4_exp_gdn_prefill_f32,
        "qwen4exp_sigmoid_register_prefill": qwen4_exp_gdn_register_prefill_f32,
        "qwen4exp_sigmoid_wave_norm_prefill": qwen4_exp_gdn_wave_norm_prefill_f32,
        "qwen4exp_sigmoid_wave_norm_narrow_prefill": qwen4_exp_gdn_wave_norm_narrow_prefill_f32,
        "qwen4exp_sigmoid_peer_prefill": qwen4_exp_gdn_peer_prefill_f32,
        "qwen4exp_gdn_columnwarps_prefill": qwen4_exp_gdn_prefill_columnwarps_f32,
        "qwen4exp_gdn_tiled16_prefill": qwen4_exp_gdn_prefill_tiled16_f32,
        "qwen4exp_gdn_w32_prefill": qwen4_exp_gdn_prefill_w32_f32,
        # Multi-row independent-request decode. Row r advances exactly its own
        # state slot; the single-row owners above stay the strict fallback and
        # the per-row arithmetic oracle.
        "qwen4exp_gdn_indexed_decode": qwen4_exp_gdn_decode_rowsplit_indexed_f32,
    }
    for variant, function in registrations.items():
        register(
            KernelKey(
                "hip_gfx1100",
                "gdn_recurrence_norm_gate",
                "f32_state",
                variant,
            ),
            function,
            replace=replace,
        )
    register(
        KernelKey("hip_gfx1100", "gdn_state_layout", "f32_state", "strict_to_transposed"),
        qwen4_exp_gdn_state_strict_to_transposed_f32,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "gdn_state_layout", "f32_state", "transpose_inplace"),
        qwen4_exp_gdn_state_transpose_inplace_f32,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "gdn_recurrence_norm_gate", "f32_state_transposed", "wave_value_t1"),
        qwen4_exp_gdn_decode_transposed_f32,
        replace=replace,
    )
    register(
        KernelKey("hip_gfx1100", "gdn_state_layout", "f32_state", "transposed_to_strict"),
        qwen4_exp_gdn_state_transposed_to_strict_f32,
        replace=replace,
    )


register_qwen4_exp_gdn_kernels()


__all__ = [
    "qwen4_exp_gdn_restore_row",
    "qwen4_exp_gdn_restore_conv_row",
    "qwen4_exp_gdn_replay_rowsplit_f32",
    "qwen4_exp_gdn_prefill_columnwarps_f32",
    "qwen4_exp_gdn_prefill_tiled16_f32",
    "qwen4_exp_gdn_prefill_w32_f32",
    "build_qwen4_exp_gdn",
    "plan_qwen4_exp_gdn_build",
    "qwen4_exp_gdn_decode_f32",
    "qwen4_exp_gdn_state_strict_to_transposed_f32",
    "qwen4_exp_gdn_state_transposed_to_strict_f32",
    "qwen4_exp_gdn_state_transpose_inplace_f32",
    "qwen4_exp_gdn_decode_transposed_f32",
    "qwen4_exp_gdn_peer_prefill_f32",
    "qwen4_exp_gdn_prefill_f32",
    "qwen4_exp_gdn_register_prefill_f32",
    "qwen4_exp_gdn_wave_norm_prefill_f32",
    "qwen4_exp_gdn_wave_norm_narrow_prefill_f32",
    "qwen4_exp_gdn_prefill_prepare_f32",
    "qwen4_exp_gdn_prefill_sigmoid_gate_f32",
    "register_qwen4_exp_gdn_kernels",
]
