"""Raw-pointer wrappers for strict Qwen4Exp gated-residual HIP primitives."""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("qwen4_exp_gr.hip")
_OUTPUT_NAME = "qwen4_exp_gr.so"
_THREADS = 256
_ARGS_REPEAT = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_GROUPED_NORM = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_GROUPED_NORM_PUBLISH = _ARGS_GROUPED_NORM[:3] + (ctypes.c_void_p,) + _ARGS_GROUPED_NORM[3:]
_ARGS_NORM_SCALE_INJECT = (
    (ctypes.c_void_p,) * 6 + (ctypes.c_int64,) * 3 + (ctypes.c_float, ctypes.c_void_p)
)
_ARGS_MEAN = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_WRITE = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_SCALED_SILU = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_void_p,
)
_ARGS_SILU_MUL = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_SIGMOID = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_void_p,
)
_ARGS_SIGMOID_NORM = (
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_int64,
    ctypes.c_int64,
    ctypes.c_float,
    ctypes.c_void_p,
)


def plan_qwen4_exp_gr_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family="qwen4_exp_gr",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_qwen4_exp_gr(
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
        family="qwen4_exp_gr",
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


def qwen4_exp_repeat_bf16_branches(
    input_ptr: int,
    output_ptr: int,
    branches: int,
    hidden: int,
    *,
    rows: int = 1,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if rows <= 0 or branches <= 0 or hidden <= 0:
        raise ValueError("rows, branches, and hidden must be positive")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_repeat_bf16_branches",
        _ARGS_REPEAT,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(input_ptr, output_ptr, rows, branches, hidden, stream))


def qwen4_exp_grouped_rmsnorm_bf16_f32(
    residual_ptr: int,
    weight_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Normalize each BF16 residual branch with direct F32 folded gamma."""

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_grouped_rmsnorm_bf16_f32",
        _ARGS_GROUPED_NORM,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            residual_ptr,
            weight_ptr,
            output_ptr,
            rows,
            branches,
            hidden,
            float(eps),
            stream,
        ),
    )


def _check_norm_publication(residual_ptr, weight_ptr, output_ptr, output_f16_ptr,
                            rows, branches, hidden) -> None:
    _check_shape(rows, branches, hidden)
    count = int(rows) * int(branches) * int(hidden)
    if int(rows) * int(branches) > (1 << 32) - 1 or count > ((1 << 63) - 1) // 4:
        raise ValueError("norm publication dimensions exceed launch/address bounds")
    ranges = [(int(p), int(p) + n) for p, n in (
        (residual_ptr, count * 2), (weight_ptr, int(branches) * int(hidden) * 4),
        (output_ptr, count * 4), (output_f16_ptr, count * 2),
    )]
    if any(p <= 0 or end > (1 << 64) - 1 for p, end in ranges):
        raise ValueError("norm publication requires valid bounded pointers")
    for i, (begin, end) in enumerate(ranges):
        if any(begin < other_end and other_begin < end
               for other_begin, other_end in ranges[i + 1:]):
            raise ValueError("norm publication buffers must not overlap")


def qwen4_exp_grouped_rmsnorm_bf16_f32_f16(
    residual_ptr: int, weight_ptr: int, output_ptr: int, output_f16_ptr: int,
    rows: int, branches: int, hidden: int, eps: float = 1e-6, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Publish parent F32 norm and its staging-equivalent IEEE F16 copy.

    All buffers are caller owned, disjoint, contiguous and dimension-bounded.
    The caller supplies capacity and keeps both publications alive until their
    same-stream consumers finish. No pointer cache or hidden allocation exists.
    """
    _check_norm_publication(residual_ptr, weight_ptr, output_ptr, output_f16_ptr,
                            rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_exp_grouped_rmsnorm_bf16_f32_f16",
                          _ARGS_GROUPED_NORM_PUBLISH, ctypes.c_int)
    _check_launch(runtime, fn(residual_ptr, weight_ptr, output_ptr, output_f16_ptr,
                              rows, branches, hidden, float(eps), stream))


def qwen4_exp_grouped_rmsnorm_bf16_f16_scale(
    residual_ptr: int, weight_ptr: int, output_f16_ptr: int, inv_rms_ptr: int,
    rows: int, branches: int, hidden: int, eps: float = 1e-6, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Grouped RMS norm publishing the F16 plane and ``inv_rms[rows, branches]``.

    The F16 values and the scale are those of the F32-publishing kernels; a
    consumer recomputes an FP32 normalized value as
    ``bf16(residual) * inv_rms * weight``.
    """

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(library, "hipengine_qwen4_exp_grouped_rmsnorm_bf16_f16_scale",
                          _ARGS_GROUPED_NORM_PUBLISH, ctypes.c_int)
    _check_launch(runtime, fn(residual_ptr, weight_ptr, output_f16_ptr, inv_rms_ptr,
                              rows, branches, hidden, float(eps), stream))


def qwen4_exp_grouped_rmsnorm_bf16_f16_scale_inject(
    residual_ptr: int, weight_ptr: int, inject_weight_ptr: int,
    output_f16_ptr: int, inv_rms_ptr: int, inject_ptr: int,
    rows: int, branches: int, hidden: int, eps: float = 1e-6, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Grouped norm (F16 plane, ``inv_rms``) and inject logits in one launch.

    Bit-identical to :func:`qwen4_exp_grouped_rmsnorm_bf16_f16_scale` followed
    by :func:`qwen4_exp_gr_inject_bf16_f32`; the residual is read once.
    ``inject_weight_ptr`` 0 writes zero logits.
    """

    _check_shape(rows, branches, hidden)
    if branches != 4 or hidden % 8 or (4 * hidden) % 2048:
        raise ValueError("norm+inject needs four branches and 4 * hidden % 2048 == 0")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_grouped_rmsnorm_bf16_f16_scale_inject",
        _ARGS_NORM_SCALE_INJECT, ctypes.c_int,
    )
    _check_launch(runtime, fn(
        residual_ptr, weight_ptr, inject_weight_ptr or None, output_f16_ptr,
        inv_rms_ptr, inject_ptr, rows, branches, hidden, float(eps), stream,
    ))


def qwen4_exp_gr_write_norm_inject(
    residual_ptr: int, block_output_ptr: int, inject_logits_ptr: int,
    output_ptr: int, weight_ptr: int, inject_weight_ptr: int,
    output_f16_ptr: int, inv_rms_ptr: int, inject_ptr: int,
    rows: int, branches: int, hidden: int, eps: float = 1e-6, *,
    block_bf16: bool = False,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Residual write, grouped norm and inject logits in one launch.

    Bit-identical to :func:`qwen4_exp_gr_write_bf16_f32` (or the BF16 block
    output write with ``block_bf16``) followed by
    :func:`qwen4_exp_grouped_rmsnorm_bf16_f16_scale_inject` on ``output_ptr``;
    the new residual row is kept on chip for the second pass.
    """

    _check_shape(rows, branches, hidden)
    if branches != 4 or hidden % 8 or (4 * hidden) % 2048 or 8 * hidden > 48 * 1024:
        raise ValueError("write+norm needs four branches, 4 * hidden % 2048 == 0 "
                         "and a row that fits in 48 KiB")
    if not inject_weight_ptr:
        raise ValueError("write+norm needs the inject projection")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gr_write_norm_inject_bf16" if block_bf16
        else "hipengine_qwen4_exp_gr_write_norm_inject_f32",
        (ctypes.c_void_p,) * 9 + (ctypes.c_int64,) * 3 + (ctypes.c_float, ctypes.c_void_p),
        ctypes.c_int,
    )
    _check_launch(runtime, fn(
        residual_ptr, block_output_ptr, inject_logits_ptr, output_ptr, weight_ptr,
        inject_weight_ptr, output_f16_ptr, inv_rms_ptr, inject_ptr, rows, branches,
        hidden, float(eps), stream,
    ))


def qwen4_exp_gr_inject_bf16_f32(
    residual_ptr: int, norm_weight_ptr: int, inv_rms_ptr: int,
    inject_weight_ptr: int, out_ptr: int, rows: int, branches: int, hidden: int, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Inject logits ``[rows, 4]`` from the BF16 residual and the norm scale.

    Bit-identical to the scalar FP32 GEMV over the FP32 normalized plane when
    ``4 * hidden`` is a multiple of 2048.
    """

    _check_shape(rows, branches, hidden)
    if branches != 4 or hidden % 8 or (4 * hidden) % 2048:
        raise ValueError("inject needs four branches and 4 * hidden % 2048 == 0")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library, "hipengine_qwen4_exp_gr_inject_bf16_f32",
        (ctypes.c_void_p,) * 5 + (ctypes.c_int64,) * 3 + (ctypes.c_void_p,),
        ctypes.c_int,
    )
    _check_launch(runtime, fn(residual_ptr, norm_weight_ptr, inv_rms_ptr,
                              inject_weight_ptr, out_ptr, rows, branches, hidden, stream))


def qwen4_exp_grouped_rmsnorm_bf16_f32_f16_unfused(
    residual_ptr: int, weight_ptr: int, output_ptr: int, output_f16_ptr: int,
    rows: int, branches: int, hidden: int, eps: float = 1e-6, *,
    stream: int = 0, library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Registered strict parent norm followed by the existing staging cast."""
    _check_norm_publication(residual_ptr, weight_ptr, output_ptr, output_f16_ptr,
                            rows, branches, hidden)
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f32_to_f16
    qwen4_exp_grouped_rmsnorm_bf16_f32(
        residual_ptr, weight_ptr, output_ptr, rows, branches, hidden, eps,
        stream=stream, library=library, runtime=runtime)
    # The cast has its own source-scoped library, not the norm library.
    f32_to_f16(output_ptr, output_f16_ptr, rows * branches * hidden,
               stream=stream, runtime=runtime)


def qwen4_exp_grouped_rmsnorm_f32(
    input_ptr: int,
    weight_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_grouped_rmsnorm_f32",
        _ARGS_GROUPED_NORM,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(input_ptr, weight_ptr, output_ptr, rows, branches, hidden, float(eps), stream),
    )


def qwen4_exp_gated_mean_f32(
    normalized_ptr: int,
    gate_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Collapse gated F32 residual branches by their arithmetic mean."""

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gated_mean_f32",
        _ARGS_MEAN,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(normalized_ptr, gate_ptr, output_ptr, rows, branches, hidden, stream),
    )


def qwen4_exp_gated_mean_sigmoid_unfused_f32(
    normalized_ptr: int,
    gate_logits_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Strict unfused sigmoid + gated-mean fallback with the fused ABI."""

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    qwen4_exp_sigmoid_f32(
        gate_logits_ptr,
        gate_logits_ptr,
        rows * branches * hidden,
        stream=stream,
        library=library,
        runtime=runtime,
    )
    qwen4_exp_gated_mean_f32(
        normalized_ptr,
        gate_logits_ptr,
        output_ptr,
        rows,
        branches,
        hidden,
        stream=stream,
        library=library,
        runtime=runtime,
    )


def qwen4_exp_gated_mean_sigmoid_f32(
    normalized_ptr: int,
    gate_logits_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    store_gate: bool = True,
) -> None:
    """Collapse normalized branches with sigmoid-transformed gate logits.

    ``store_gate=False`` leaves the logits buffer untouched for a caller that
    does not read the gate afterwards; the output is bit-identical.
    """

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gated_mean_sigmoid_f32"
        if store_gate
        else "hipengine_qwen4_exp_gated_mean_sigmoid_no_gate_f32",
        _ARGS_MEAN,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            normalized_ptr,
            gate_logits_ptr,
            output_ptr,
            rows,
            branches,
            hidden,
            stream,
        ),
    )


GR_WRITE_NORM_DECODE = 'write_norm_f32_c1_b4_h2048'


def qwen4_exp_gr_write_norm_decode(
    source_ptr: int, block_ptr: int, logits_ptr: int, residual_ptr: int,
    weight_ptr: int, normalized_ptr: int, eps: float, *, rows: int = 1,
    block_bf16: bool = False, stream: int = 0,
    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None,
) -> None:
    """Write 1–4 four-branch BF16 residuals and their FP32 norms, hidden 2048."""
    if not 1 <= rows <= 4:
        raise ValueError('GR write + norm requires 1..4 rows')
    library = library or build_qwen4_exp_gr(load=True)
    fn = signed_kernel_fn(
        library, 'hipengine_qwen4_exp_gr_write_norm_decode',
        (ctypes.c_void_p,) * 6 + (ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p),
        ctypes.c_int,
    )
    _check_launch(runtime or get_hip_runtime(), fn(
        source_ptr, block_ptr, logits_ptr, residual_ptr, weight_ptr,
        normalized_ptr, eps, rows, int(block_bf16), stream,
    ))


def qwen4_exp_gr_write_bf16_f32(
    residual_ptr: int,
    block_output_ptr: int,
    inject_logits_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Write F32 block output into every BF16 residual branch."""

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gr_write_bf16_f32",
        _ARGS_WRITE,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            residual_ptr,
            block_output_ptr,
            inject_logits_ptr,
            output_ptr,
            rows,
            branches,
            hidden,
            stream,
        ),
    )



def qwen4_exp_gr_write_bf16_bf16(
    residual_ptr: int,
    block_output_ptr: int,
    inject_logits_ptr: int,
    output_ptr: int,
    rows: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Write a BF16 block output into every BF16 residual branch.

    Bit-identical to widening the block output to F32 first and calling
    :func:`qwen4_exp_gr_write_bf16_f32`.
    """

    _check_shape(rows, branches, hidden)
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_gr_write_bf16_bf16",
        _ARGS_WRITE,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            residual_ptr,
            block_output_ptr,
            inject_logits_ptr,
            output_ptr,
            rows,
            branches,
            hidden,
            stream,
        ),
    )

def qwen4_exp_scaled_silu_f32(
    input_ptr: int,
    output_ptr: int,
    elements: int,
    scale: float,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if elements <= 0:
        raise ValueError("elements must be positive")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_scaled_silu_f32",
        _ARGS_SCALED_SILU,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(input_ptr, output_ptr, elements, float(scale), stream))


def qwen4_exp_silu_mul_f32(
    gate_ptr: int,
    up_ptr: int,
    output_ptr: int,
    elements: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if elements <= 0:
        raise ValueError("elements must be positive")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_silu_mul_f32",
        _ARGS_SILU_MUL,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(gate_ptr, up_ptr, output_ptr, elements, stream))


def qwen4_exp_sigmoid_f32(
    input_ptr: int,
    output_ptr: int,
    elements: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    if elements <= 0:
        raise ValueError("elements must be positive")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_sigmoid_f32",
        _ARGS_SIGMOID,
        ctypes.c_int,
    )
    _check_launch(runtime, fn(input_ptr, output_ptr, elements, stream))


def qwen4_exp_sigmoid_gated_rmsnorm_f32(
    input_ptr: int,
    weight_ptr: int,
    gate_ptr: int,
    output_ptr: int,
    heads: int,
    head_dim: int,
    eps: float = 1e-6,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Apply per-head F32 RMSNorm and Qwen4Exp sigmoid output gating."""

    if heads <= 0 or head_dim <= 0:
        raise ValueError("heads and head_dim must be positive")
    library = library or build_qwen4_exp_gr(load=True)
    runtime = runtime or get_hip_runtime()
    fn = signed_kernel_fn(
        library,
        "hipengine_qwen4_exp_sigmoid_gated_rmsnorm_f32",
        _ARGS_SIGMOID_NORM,
        ctypes.c_int,
    )
    _check_launch(
        runtime,
        fn(
            input_ptr,
            weight_ptr,
            gate_ptr,
            output_ptr,
            heads,
            head_dim,
            float(eps),
            stream,
        ),
    )


def register_qwen4_exp_gr_kernels(*, replace: bool = True) -> None:
    registrations = {
        KernelKey(
            "hip_gfx1100",
            "repeat_branches",
            "bf16",
            "strict",
        ): qwen4_exp_repeat_bf16_branches,
        KernelKey(
            "hip_gfx1100",
            "gr_grouped_rmsnorm",
            "bf16_f32",
            "strict",
        ): qwen4_exp_grouped_rmsnorm_bf16_f32,
        KernelKey(
            "hip_gfx1100", "gr_grouped_rmsnorm", "bf16_f32", "f32_f16_publish",
        ): qwen4_exp_grouped_rmsnorm_bf16_f32_f16,
        KernelKey(
            "hip_gfx1100", "gr_grouped_rmsnorm", "bf16_f32", "f32_f16_publish_unfused",
        ): qwen4_exp_grouped_rmsnorm_bf16_f32_f16_unfused,
        KernelKey(
            "hip_gfx1100",
            "gr_grouped_rmsnorm",
            "f32",
            "strict",
        ): qwen4_exp_grouped_rmsnorm_f32,
        KernelKey(
            "hip_gfx1100",
            "gr_gated_mean",
            "f32",
            "strict",
        ): qwen4_exp_gated_mean_f32,
        KernelKey(
            "hip_gfx1100",
            "gr_gated_mean_sigmoid",
            "f32",
            "strict",
        ): qwen4_exp_gated_mean_sigmoid_f32,
        KernelKey(
            "hip_gfx1100",
            "gr_gated_mean_sigmoid",
            "f32",
            "strict_unfused",
        ): qwen4_exp_gated_mean_sigmoid_unfused_f32,
        KernelKey(
            "hip_gfx1100",
            "gr_write",
            "bf16_f32",
            "strict",
        ): qwen4_exp_gr_write_bf16_f32,
        KernelKey(
            'hip_gfx1100', 'gr_write+gr_grouped_rmsnorm', 'bf16_f32', GR_WRITE_NORM_DECODE,
        ): qwen4_exp_gr_write_norm_decode,
        KernelKey(
            "hip_gfx1100",
            "scaled_silu",
            "f32",
            "strict",
        ): qwen4_exp_scaled_silu_f32,
        KernelKey(
            "hip_gfx1100",
            "silu_mul",
            "f32",
            "strict",
        ): qwen4_exp_silu_mul_f32,
        KernelKey(
            "hip_gfx1100",
            "sigmoid",
            "f32",
            "strict",
        ): qwen4_exp_sigmoid_f32,
        KernelKey(
            "hip_gfx1100",
            "gdn_sigmoid_gated_rmsnorm",
            "f32",
            "strict",
        ): qwen4_exp_sigmoid_gated_rmsnorm_f32,
    }
    for key, function in registrations.items():
        register(key, function, replace=replace)


def _check_shape(rows: int, branches: int, hidden: int) -> None:
    if rows <= 0 or branches <= 0 or hidden <= 0:
        raise ValueError("rows, branches, and hidden must be positive")


def _check_launch(runtime: HipRuntime, error: int) -> None:
    if int(error) != HIP_SUCCESS:
        runtime.check(int(error))


register_qwen4_exp_gr_kernels()


__all__ = [
    "GR_WRITE_NORM_DECODE",
    "qwen4_exp_gr_write_norm_decode",
    "qwen4_exp_gr_write_norm_inject",
    "build_qwen4_exp_gr",
    "plan_qwen4_exp_gr_build",
    "qwen4_exp_gated_mean_f32",
    "qwen4_exp_gated_mean_sigmoid_f32",
    "qwen4_exp_gated_mean_sigmoid_unfused_f32",
    "qwen4_exp_repeat_bf16_branches",
    "qwen4_exp_gr_write_bf16_bf16",
    "qwen4_exp_gr_write_bf16_f32",
    "qwen4_exp_grouped_rmsnorm_bf16_f32",
    "qwen4_exp_grouped_rmsnorm_bf16_f32_f16",
    "qwen4_exp_grouped_rmsnorm_bf16_f32_f16_unfused",
    "qwen4_exp_grouped_rmsnorm_f32",
    "qwen4_exp_scaled_silu_f32",
    "qwen4_exp_silu_mul_f32",
    "qwen4_exp_sigmoid_f32",
    "qwen4_exp_sigmoid_gated_rmsnorm_f32",
    "register_qwen4_exp_gr_kernels",
]
