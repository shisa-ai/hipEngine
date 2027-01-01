"""Raw-pointer wrapper for the wide-row GGUF Q8_0 prefill GEMM.

This module owns the C ABI export defined in ``gguf_q8_0_dense_wide.hip``. The
kernel is a 128-column x 256-row WMMA GEMM that stages a dequantized weight tile
and a converted activation tile in LDS, so each weight byte is read from global
memory once per 256 rows instead of once per 4-32 rows. See the header of the
``.hip`` file for the port provenance and the tiling.

The ``dense_split64x128`` variant is a diagnostic F32-input/output
precision-recovering sibling. Both operands are represented as F16 high plus
2048-scaled F16 residual. High-high dots average positive/negative WMMA
results and use compensated F32 summation; TwoSum corrections share the
scaled cross accumulator. Both cross products start from zero WMMA
accumulators and are added in ordinary F32. The low-low term is omitted. A block
with operands outside the F16-high range runs the in-kernel strict F32
fallback. Its failed model composition has no runtime selector or generator
binding; direct operation and private-buffer diagnostics retain the leaf.

The ``f32`` variants convert the activation during LDS staging and are the
profile-qualified production default for the certified lane (layers 13-47 of
``gguf_ud_q4_k_xl`` on ``hip_gfx1151``, gated in ``docs/EXECUTION-PROFILES.md``
rather than by strict bit parity). The ``f16in`` variants take an activation
already converted by :func:`f32_to_f16`, for a caller that hoists that conversion
out of the K loop. Runtime profile selection is owned by the model plan, not
by registering one of these callable leaves. The ``padded`` measurement
siblings compute zero-padded row fragments inside the WMMA K loop, but keep
all load/store bounds and the same valid-row accumulation. Full tiles use the
tail-free owner except on gfx1100, where the bounded owner measured faster at
every shape and is always launched; no runtime selector or profile chooses the
siblings.

The ``dense_wide64x128_residual_f32_f32_out`` variant stages a high and an
unscaled residual F16 part of every operand. The high-by-high product
accumulates on its own and the two products with a residual on another, added
once at the end: against the dequantized reference its error is 7e-6 to 1e-5 of
the RMS where the single-product tile's is 2.9e-4, at 1.2 to 2.2 times its time.
Inkling GGUF ``production`` selects it for the Q8_0 projections of prompt blocks.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from hipengine.core.build import BuildArtifact, ProfileName, build_hip, plan_hip_build
from hipengine.core.hip import HIP_SUCCESS, HipRuntime, get_hip_runtime
from hipengine.kernels import launch_census
from hipengine.kernels.registry import KernelKey, register

_SOURCE = Path(__file__).with_name("gguf_q8_0_dense_wide.hip")
_OUTPUT_NAME = "gguf_q8_0_dense_wide.so"
_FAMILY = "gguf_q8_0_dense_wide"

# The kernel stages K in 64-element tiles, so in_features must be a multiple of
# 64 (Q8_0 alone only requires 32). Q8_0 model shapes satisfy this.
K_TILE = 64


def plan_gguf_q8_0_dense_wide_build(
    *,
    cache_root: str | Path | None = None,
    compiler_version: str | None = None,
    profile: ProfileName = "decode",
) -> BuildArtifact:
    return plan_hip_build(
        sources=[_SOURCE],
        family=_FAMILY,
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
    )


def build_gguf_q8_0_dense_wide(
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
        family=_FAMILY,
        profile=profile,
        cache_root=cache_root,
        compiler_version=compiler_version,
        output_name=_OUTPUT_NAME,
        dry_run=dry_run,
        load=load,
        require_cached=require_cached,
    )


# Short prefill chunks run a build of the same source without ``-mcumode``.
# The arithmetic is unchanged; only wave placement differs. Same-process A/B
# on gfx1151 (Qwen3.8-Flash-Next UD-Q4_K_XL prefill): 512 tokens 978.9 ->
# 1017.2 tok/s and 1024 tokens 1242.3 -> 1255.0 with the rule at <= 1024
# rows; at 4096 rows the CU-mode build is faster (1542.6 against 1504.2).
_WGP_BUILD_MIN_ROWS = 257
_WGP_BUILD_MAX_ROWS = 1024


# Two-kernel stream-K sibling for underfilled 128x128 grids. The C wrapper
# accepts fewer than 40 tiles so each of the 40 persistent partial CTAs touches
# at most two tiles (slots 2*cta and 2*cta+1). The caller supplies the slot
# storage; the launch is split into a partial kernel and a fixed-order reduce
# kernel, so no inter-CTA spin wait or epoch flag state is needed.
DENSE_WIDE_STREAMK_TILE = 128
DENSE_WIDE_STREAMK_CTAS = 40
DENSE_WIDE_STREAMK_SLOT_BYTES = DENSE_WIDE_STREAMK_TILE * DENSE_WIDE_STREAMK_TILE * 4
DENSE_WIDE_STREAMK_SYMBOL = (
    "hipengine_gguf_q8_0_dense_wide128x128_streamk_f16in_f32_f32_out"
)


def dense_wide_streamk_slots_needed(rows: int, in_features: int, out_features: int) -> int:
    """Return the slot bytes needed for the stream-K route, or 0 if ineligible.

    Eligibility is geometry-only: prefill row counts in [9, 1024], a flat
    tile grid below the 40-CTA part, at least two K-tiles, and a valid K step.
    The same plan is mirrored by the runner's scratch reservation.
    """
    if rows < 9 or rows > _WGP_BUILD_MAX_ROWS:
        return 0
    if in_features <= 0 or in_features % K_TILE != 0 or out_features <= 0:
        return 0
    # The reduce launch and fixed-order slot reads only pay for themselves on
    # long-K, narrow-output grids. Measured on gfx1151: K >= 4096 wins on every
    # tested underfilled shape (1.15-2.64x); K <= 3072 is neutral or slower on
    # multi-wave grids (K 2560 N512 rows512 0.96x, K 2048 N320 rows512 0.96x,
    # K 640 N320 rows300 0.81x). Keep the policy geometry-only and conservative.
    if in_features < 4096:
        return 0
    tiles_m = (out_features + DENSE_WIDE_STREAMK_TILE - 1) // DENSE_WIDE_STREAMK_TILE
    tiles_n = (rows + DENSE_WIDE_STREAMK_TILE - 1) // DENSE_WIDE_STREAMK_TILE
    total_tiles = tiles_m * tiles_n
    nks = in_features // K_TILE
    if total_tiles > 32 or nks < 2:
        return 0
    grid = min(DENSE_WIDE_STREAMK_CTAS, total_tiles * nks)
    return 2 * grid * DENSE_WIDE_STREAMK_SLOT_BYTES


def _launch(
    symbol: str,
    x_ptr: int,
    qweight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    out_features: int,
    *,
    threads: int = 256,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
    build_profile: ProfileName = "decode",
    streamk_allowed: bool = False,
    streamk_ptr: int = 0,
    streamk_nbytes: int = 0,
) -> None:
    if rows <= 0:
        raise ValueError("rows must be positive")
    if in_features <= 0 or in_features % K_TILE != 0:
        raise ValueError(f"in_features must be a positive multiple of {K_TILE}")
    if out_features <= 0:
        raise ValueError("out_features must be positive")
    if (streamk_ptr or streamk_nbytes) and not streamk_allowed:
        raise ValueError("stream-K workspace is only accepted by the 128x128 F16 variant")

    slots_needed = (
        dense_wide_streamk_slots_needed(rows, in_features, out_features)
        if streamk_allowed and (streamk_ptr or streamk_nbytes)
        else 0
    )
    if slots_needed:
        if (int(streamk_ptr) <= 0 or int(streamk_ptr) % 16
                or int(streamk_nbytes) < slots_needed):
            raise ValueError("invalid stream-K slot workspace")

    if (
        library is None
        and build_profile == "decode"
        and _WGP_BUILD_MIN_ROWS <= rows <= _WGP_BUILD_MAX_ROWS
    ):
        build_profile = "prefill"
    library = library or build_gguf_q8_0_dense_wide(load=True, profile=build_profile)
    runtime = runtime or get_hip_runtime()
    launch_symbol = DENSE_WIDE_STREAMK_SYMBOL if slots_needed else symbol
    # The launch census is the instrument a route-execution claim is checked
    # with, so this family has to record: a census that cannot see the kernel
    # cannot distinguish "did not run" from "not counted".
    launch_census.record_launch("gguf_q8_0", launch_symbol, rows, in_features, out_features)
    fn = getattr(library, launch_symbol)
    fn.restype = ctypes.c_int
    if slots_needed:
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        err = fn(
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(qweight_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_int64(rows),
            ctypes.c_int64(in_features),
            ctypes.c_int64(out_features),
            ctypes.c_int64(threads),
            ctypes.c_void_p(streamk_ptr),
            ctypes.c_void_p(stream),
        )
    else:
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        err = fn(
            ctypes.c_void_p(x_ptr),
            ctypes.c_void_p(qweight_ptr),
            ctypes.c_void_p(out_ptr),
            ctypes.c_int64(rows),
            ctypes.c_int64(in_features),
            ctypes.c_int64(out_features),
            ctypes.c_int64(threads),
            ctypes.c_void_p(stream),
        )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


_CAST_SYMBOL = "hipengine_gguf_q8_0_f32_to_f16"


def f32_to_f16(
    x_ptr: int,
    out_ptr: int,
    n: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Convert ``n`` f32 activation values to f16, in place of the kernel's own
    staging conversion.

    Not recorded in the launch census: the census covers dense GGUF *linears*,
    and a conversion pass is not one. A route that consumes this reports its own
    launch count and timing. The output must hold ``n`` f16 values in a
    16-byte-aligned buffer, which is what the ``*_f16in_*`` variants require.
    """

    if n <= 0:
        raise ValueError("n must be positive")
    library = library or build_gguf_q8_0_dense_wide(load=True)
    runtime = runtime or get_hip_runtime()
    fn = getattr(library, _CAST_SYMBOL)
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr),
        ctypes.c_void_p(out_ptr),
        ctypes.c_int64(n),
        ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def f32_to_f16_rows(x_ptr: int, out_ptr: int, rows: int, width: int, stride: int, *, stream: int = 0,
                    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None) -> None:
    """:func:`f32_to_f16` for rows of ``width`` values that the output starts ``stride`` halves apart."""

    _convert_rows("f32_to_f16_rows", x_ptr, out_ptr, rows, width, stride, stream, library, runtime)


def f16_rows_to_f32(x_ptr: int, out_ptr: int, rows: int, width: int, stride: int, *, stream: int = 0,
                    library: ctypes.CDLL | None = None, runtime: HipRuntime | None = None) -> None:
    """FP32 rows without padding of the FP16 rows that :func:`f32_to_f16_rows` writes."""

    _convert_rows("f16_rows_to_f32", x_ptr, out_ptr, rows, width, stride, stream, library, runtime)


def _convert_rows(name, x_ptr, out_ptr, rows, width, stride, stream, library, runtime):
    fn = getattr(library or build_gguf_q8_0_dense_wide(load=True), "hipengine_gguf_q8_0_" + name)
    fn.argtypes, fn.restype = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p], ctypes.c_int
    (runtime or get_hip_runtime()).check(int(fn(x_ptr, out_ptr, rows, width, stride, stream)))


def qwen4_exp_gr_up_mean_f16in_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    normalized_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    branches: int,
    hidden: int,
    *,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """Hyper-connection up projection with the sigmoid gated mean folded in.

    ``out[rows, hidden] = mean_b(normalized[rows, b, hidden] *
    sigmoid(x @ W.T)[rows, b, hidden])`` over an F16 activation ``x`` and a
    Q8_0 weight of ``branches * hidden`` rows. Bit-identical to the
    ``dense_wide256_f16in`` projection followed by the gated-mean kernel; the
    gate logits are never written.
    """

    if branches != 4:
        raise ValueError("the fused up projection needs four branches")
    if rows <= 0 or hidden <= 0 or hidden % 32:
        raise ValueError("rows and hidden must be positive, hidden % 32 == 0")
    if in_features <= 0 or in_features % K_TILE:
        raise ValueError(f"in_features must be a positive multiple of {K_TILE}")
    library = library or build_gguf_q8_0_dense_wide(load=True)
    runtime = runtime or get_hip_runtime()
    symbol = "hipengine_qwen4_exp_gr_up_mean_f16in_f32_out"
    launch_census.record_launch(
        "gguf_q8_0", symbol, rows, in_features, branches * hidden
    )
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    err = fn(
        ctypes.c_void_p(x_ptr), ctypes.c_void_p(qweight_ptr),
        ctypes.c_void_p(normalized_ptr), ctypes.c_void_p(out_ptr),
        ctypes.c_int64(rows), ctypes.c_int64(in_features),
        ctypes.c_int64(branches), ctypes.c_int64(hidden), ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def qwen4_exp_gr_up_mean_residual_f16in_f32_out(
    x_ptr: int,
    qweight_ptr: int,
    residual_ptr: int,
    inv_rms_ptr: int,
    norm_weight_ptr: int,
    out_ptr: int,
    rows: int,
    in_features: int,
    branches: int,
    hidden: int,
    *,
    out_f16_ptr: int = 0,
    stream: int = 0,
    library: ctypes.CDLL | None = None,
    runtime: HipRuntime | None = None,
) -> None:
    """:func:`qwen4_exp_gr_up_mean_f16in_f32_out` without the FP32 norm plane.

    ``out_f16_ptr`` additionally receives ``half(out)`` as ``[rows, hidden]``
    F16, the bytes :func:`f32_to_f16` would produce from ``out``.

    The normalized value is recomputed as ``bf16(residual) * inv_rms *
    norm_weight``, the expression the grouped norm stores, so the output bits
    are unchanged and the epilogue reads half the bytes.
    """

    if branches != 4:
        raise ValueError("the fused up projection needs four branches")
    if rows <= 0 or hidden <= 0 or hidden % 32:
        raise ValueError("rows and hidden must be positive, hidden % 32 == 0")
    if in_features <= 0 or in_features % K_TILE:
        raise ValueError(f"in_features must be a positive multiple of {K_TILE}")
    library = library or build_gguf_q8_0_dense_wide(load=True)
    runtime = runtime or get_hip_runtime()
    symbol = (
        "hipengine_qwen4_exp_gr_up_mean_residual_f16in_f32_f16_out"
        if out_f16_ptr
        else "hipengine_qwen4_exp_gr_up_mean_residual_f16in_f32_out"
    )
    launch_census.record_launch(
        "gguf_q8_0", symbol, rows, in_features, branches * hidden
    )
    fn = getattr(library, symbol)
    pointers = [x_ptr, qweight_ptr, residual_ptr, inv_rms_ptr, norm_weight_ptr, out_ptr]
    if out_f16_ptr:
        pointers.append(out_f16_ptr)
    fn.argtypes = (
        [ctypes.c_void_p] * len(pointers) + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    err = fn(
        *(ctypes.c_void_p(p) for p in pointers),
        ctypes.c_int64(rows), ctypes.c_int64(in_features),
        ctypes.c_int64(branches), ctypes.c_int64(hidden), ctypes.c_void_p(stream),
    )
    if int(err) != HIP_SUCCESS:
        runtime.check(int(err))


def _make_wrapper(symbol: str, variant: str, build_profile: ProfileName = "decode",
                  *, streamk_allowed: bool = False):
    def wrapper(*args, **kwargs) -> None:
        _launch(symbol, *args, build_profile=build_profile,
                streamk_allowed=streamk_allowed, **kwargs)

    wrapper.__name__ = f"gguf_q8_0_dense_wide_{variant}"
    wrapper.__qualname__ = wrapper.__name__
    wrapper.__doc__ = (
        f"Launch the wide-row Q8_0 prefill GEMM (C symbol: {symbol}). "
        "Signature: (x_ptr, qweight_ptr, out_ptr, rows, in_features, "
        "out_features, threads=256, stream=0)."
    )
    return wrapper


# The tile family. The name records (columns x rows) per block; see the
# ``.hip`` header for the weight-traffic and register-pressure tradeoff. The
# ``f16in`` variants take a pre-converted f16 activation instead of f32, for a
# caller that hoists the conversion out of the K loop with :func:`f32_to_f16`.
_VARIANTS = {
    "dense_split64x128_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_split64x128_f32_f32_out"
    ),
    "dense_wide256_f32_f32_out": "hipengine_gguf_q8_0_dense_wide256_f32_f32_out",
    "dense_wide64x256_f32_f32_out": "hipengine_gguf_q8_0_dense_wide64x256_f32_f32_out",
    "dense_wide128x128_f32_f32_out": "hipengine_gguf_q8_0_dense_wide128x128_f32_f32_out",
    "dense_wide64x128_f32_f32_out": "hipengine_gguf_q8_0_dense_wide64x128_f32_f32_out",
    "dense_wide256_f16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide256_f16in_f32_f32_out"
    ),
    "dense_wide64x128_residual_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide64x128_residual_f32_f32_out"
    ),
    # The residual form with one of its two residual products: the weight
    # residual by the activation high. 2.1e-4 of the RMS against 2.9e-4 for the
    # single product and 7.1e-6 for both, at 0.68 of the three-product time.
    "dense_wide64x128_residual_w_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide64x128_residual_w_f32_f32_out"
    ),
    # The other single-product form: the weight high by the activation
    # residual. Diagnostic only; no profile selects it.
    "dense_wide64x128_residual_x_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide64x128_residual_x_f32_f32_out"
    ),
    "dense_wide256_bf16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide256_bf16in_f32_f32_out"
    ),
    "dense_wide256_padded_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide256_padded_f32_f32_out"
    ),
    "dense_wide256_padded_f16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide256_padded_f16in_f32_f32_out"
    ),
    "dense_wide128x128_f16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide128x128_f16in_f32_f32_out"
    ),
    "dense_wide320x64_f16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide320x64_f16in_f32_f32_out"
    ),
    "dense_wide160x128_f16in_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide160x128_f16in_f32_f32_out"
    ),
    # DP-3 probe. Not a production route: it issues three WMMA products per
    # accumulator on identical operands, so its *result* is not a split-operand
    # result - only its timing is meaningful. Registered so the microbenchmark
    # can reach it through the same wrapper path as the real variants.
    "dense_wide256_split3_f32_f32_out": (
        "hipengine_gguf_q8_0_dense_wide256_split3_f32_f32_out"
    ),
}

_WRAPPERS = {
    variant: _make_wrapper(
        symbol, variant,
        streamk_allowed=(variant == "dense_wide128x128_f16in_f32_f32_out"))
    for variant, symbol in _VARIANTS.items()
}


def _packed_wrapper(tile: int, profile: ProfileName = 'decode'):
    def packed(x_ptr, qweight_ptr, out_ptr, rows, in_features, out_features, *,
               scratch_ptr, scratch_nbytes, stream=0, library=None, runtime=None,
               threads=256):
        """Pack raw Q8 into caller-owned, same-stream scratch before the GEMM."""
        k, n = in_features, out_features
        if not (0 < rows <= 0x7fffffff and k > 0 and n > 0 and k % 128 == n % 128 == 0):
            raise ValueError("packed Q8 requires positive rows and full 128-column tiles")
        size = k * n // 32 * 34
        if size // 4 > 0x7fffffff or scratch_nbytes < size or scratch_ptr <= 0 or scratch_ptr % 16:
            raise ValueError("invalid packed Q8 scratch capacity or alignment")
        for ptr, count in ((x_ptr, rows * k * 2), (qweight_ptr, size), (out_ptr, rows * n * 4)):
            if ptr <= 0 or (ptr < scratch_ptr + size and scratch_ptr < ptr + count):
                raise ValueError("packed Q8 requires valid operands disjoint from scratch")
        library = library or build_gguf_q8_0_dense_wide(load=True, profile=profile)
        runtime = runtime or get_hip_runtime()
        symbol = 'hipengine_gguf_q8_0_pack_wide'
        pack = getattr(library, symbol)
        pack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        pack.restype = ctypes.c_int
        launch_census.record_launch('gguf_q8_0', symbol, rows, k, n)
        err = pack(qweight_ptr, scratch_ptr, k, n, stream)
        if err != HIP_SUCCESS:
            runtime.check(err)
        _launch('hipengine_gguf_q8_0_dense_wide_packed', x_ptr, scratch_ptr, out_ptr,
                rows, k, n, threads=tile, stream=stream, library=library, runtime=runtime)

    return packed


_WRAPPERS['dense_wide256_f16in_f32_f32_out_packed'] = _packed_wrapper(256)
_WRAPPERS['dense_wide128x128_f16in_f32_f32_out_packed'] = _packed_wrapper(128)

# The 128x128 F16 tile from a build without CU mode. Same kernel source and
# arithmetic as ``dense_wide128x128_f16in_f32_f32_out``; only the wave
# placement differs. Measured on gfx1151 at 4096 rows, K=6144, N=2560: 3.47 ms
# against 4.14 for the CU-mode 128x256 tile and 4.21 for the CU-mode 128x128
# tile. At K=2560 the builds tie, and at K=10240, N=320 CU mode wins (1.44
# against 1.88 ms), so this is a long-K variant, not a default.
LONG_K_F16_VARIANT = "dense_wide128x128_wgp_f16in_f32_f32_out"
_WRAPPERS[LONG_K_F16_VARIANT + '_packed'] = _packed_wrapper(128, 'prefill')
_WRAPPERS[LONG_K_F16_VARIANT] = _make_wrapper(
    _VARIANTS["dense_wide128x128_f16in_f32_f32_out"], LONG_K_F16_VARIANT,
    build_profile="prefill",
)

gguf_q8_0_dense_split64x128_f32_f32_out = _WRAPPERS[
    "dense_split64x128_f32_f32_out"
]
gguf_q8_0_dense_wide256_f32_f32_out = _WRAPPERS["dense_wide256_f32_f32_out"]
gguf_q8_0_dense_wide256_f16in_f32_f32_out = _WRAPPERS[
    "dense_wide256_f16in_f32_f32_out"
]
gguf_q8_0_dense_wide256_bf16in_f32_f32_out = _WRAPPERS[
    "dense_wide256_bf16in_f32_f32_out"
]
gguf_q8_0_dense_wide256_split3_f32_f32_out = _WRAPPERS[
    "dense_wide256_split3_f32_f32_out"
]


def register_gguf_q8_0_dense_wide_kernels(*, replace: bool = True) -> None:
    for variant, wrapper in _WRAPPERS.items():
        register(
            KernelKey("hip_gfx1100", "linear", "gguf_q8_0", variant),
            wrapper,
            replace=replace,
        )


register_gguf_q8_0_dense_wide_kernels()


__all__ = [
    "K_TILE",
    "build_gguf_q8_0_dense_wide",
    "dense_wide_streamk_slots_needed",
    "f32_to_f16",
    "f16_rows_to_f32",
    "f32_to_f16_rows",
    "gguf_q8_0_dense_split64x128_f32_f32_out",
    "gguf_q8_0_dense_wide256_bf16in_f32_f32_out",
    "gguf_q8_0_dense_wide256_f16in_f32_f32_out",
    "gguf_q8_0_dense_wide256_f32_f32_out",
    "plan_gguf_q8_0_dense_wide_build",
    "qwen4_exp_gr_up_mean_f16in_f32_out",
    "qwen4_exp_gr_up_mean_residual_f16in_f32_out",
    "register_gguf_q8_0_dense_wide_kernels",
]
