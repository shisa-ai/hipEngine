"""Hy4 attention score and value products on gfx1151."""
from __future__ import annotations

import ctypes
from functools import lru_cache
from pathlib import Path

from hipengine.core.build import build_hip
from hipengine.core.ctypes_cache import signed_kernel_fn
from hipengine.core.hip import get_hip_runtime

from hipengine.core.rocblas import (
    ROCBLAS_DATATYPE_F32_R, ROCBLAS_GEMM_ALGO_SOLUTION_INDEX,
    ROCBLAS_OPERATION_NONE, ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_DATATYPE_F16_R,
    ROCBLAS_GEMM_ALGO_STANDARD, RocblasError,
)


# These signed solution indices belong to the installed rocBLAS build, not to
# the model. Other versions and layouts use the ordinary FP32 strided GEMM.
_SOLUTIONS = {32: -628, 64: -629}
_BUILD = '5.6.0.8d1ae90e'
_CHECK_SOLUTION_INDEX = 0x8


def full_scores(blas, query, keys, scores, tokens, heads, dim, seq, rectangles, scratch, runtime, *, view=None):
    """FP32 reference with token-major queries and head-major score output."""
    for start, count, prefix in rectangles:
        blas.sgemm_strided_batched(
            keys, query + start * heads * dim * 4, scores + start * seq * 4,
            m=prefix, n=count, k=dim, lda=dim, ldb=heads * dim, ldc=seq,
            stride_a=0, stride_b=dim, stride_c=tokens * seq,
            batch=heads, trans_a=True, trans_b=False,
        )


@lru_cache(maxsize=1)
def _cast_library():
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import build_gguf_q8_0_dense_wide
    return build_gguf_q8_0_dense_wide()


def half_scores(blas, query, keys, scores, tokens, heads, dim, seq, rectangles, scratch, runtime, *, view=None):
    """Cast only the score operands. Accumulators, output and persistent KV stay FP32."""
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f32_to_f16

    qh = scratch
    kh = qh + 2 * tokens * heads * dim
    library = _cast_library()
    f32_to_f16(query, qh, tokens * heads * dim, library=library, runtime=runtime)
    f32_to_f16(keys, kh, seq * dim, library=library, runtime=runtime)
    blas.set_stream(0)
    one, zero = ctypes.c_float(1), ctypes.c_float(0)
    f16, f32 = ROCBLAS_DATATYPE_F16_R, ROCBLAS_DATATYPE_F32_R
    for start, count, prefix in rectangles:
        out = scores + start * seq * 4
        status = blas.library.rocblas_gemm_strided_batched_ex(
            blas.handle, ROCBLAS_OPERATION_TRANSPOSE, ROCBLAS_OPERATION_NONE,
            prefix, count, dim, ctypes.byref(one), kh, f16, dim, 0,
            qh + start * heads * dim * 2, f16, heads * dim, dim, ctypes.byref(zero),
            out, f32, seq, tokens * seq, out, f32, seq, tokens * seq,
            heads, f32, ROCBLAS_GEMM_ALGO_STANDARD, 0, 0)
        if status:
            raise RocblasError(status, 'Hy4 FP16 score product failed')


def value_scratch_bytes(tokens, heads, kv_rank, seq):
    """FP16 panels, each position axis padded independently to a 16-wide tile."""
    return 2 * (tokens * heads + kv_rank) * ((seq + 15) // 16 * 16)


@lru_cache(maxsize=1)
def _attention_library():
    return build_hip(sources=[Path(__file__).with_suffix('.hip')], family='hy4_value', target_arch='gfx1151')


@lru_cache(maxsize=1)
def _sparse_kernel():
    return signed_kernel_fn(_attention_library(), 'hipengine_hy4_sparse_wmma',
                            (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 4 + (ctypes.c_void_p,), ctypes.c_int)


def sparse_products(x, keys, out, active, tokens, pos, stride, *, value=False, runtime=None):
    """32 heads, 576-wide keys, 512 latent values and 511 selected groups plus the causal tail."""
    status = _sparse_kernel()(x, keys, out, active, tokens, pos, stride, int(value), 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


@lru_cache(maxsize=1)
def _score_kernel():
    return signed_kernel_fn(_attention_library(), 'hipengine_hy4_score_wmma',
                            (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 7 + (ctypes.c_void_p,), ctypes.c_int)


def wmma_scores(blas, query, keys, scores, tokens, heads, dim, seq, rectangles, scratch, runtime, *,
                view=None):
    """Scores of every visible key. Tiles hidden by view = (pos0, window, ring_rows) are left unwritten.

    Without a view every key is visible.
    """
    if dim % 16 or max(tokens * heads * max(dim, seq), dim * seq) >= 2**31:
        return half_scores(blas, query, keys, scores, tokens, heads, dim, seq, rectangles, scratch, runtime)
    status = _score_kernel()(query, keys, scores, scratch, tokens, heads, dim, seq, *(view or (seq, 0, 0)), 0)
    if status:
        (runtime or get_hip_runtime()).check(status)


@lru_cache(maxsize=1)
def _value_kernel():
    return signed_kernel_fn(_attention_library(), 'hipengine_hy4_value_wmma',
                            (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 8 + (ctypes.c_void_p,), ctypes.c_int)


def half_values(blas, keys, scores, values, tokens, heads, head_dim, kv_rank, seq, *, scratch=None,
                view=None):
    """Multiply normalized FP16 probabilities and latents, accumulating in FP32."""
    if (not scratch or min(tokens, heads, kv_rank, seq) < 1 or kv_rank % 128 or kv_rank > head_dim
            or heads > 65535 or tokens > 65535
            or max(tokens * heads * max(kv_rank, seq + 15), head_dim * seq) >= 2**31):
        return False
    status = _value_kernel()(keys, scores, values, scratch, tokens, heads, head_dim, kv_rank, seq, *(view or (seq, 0, 0)), 0)
    if status:
        get_hip_runtime().check(status)
    return True


def full_strided_value(blas, keys, scores, values, tokens, heads, head_dim, kv_rank, seq, *, scratch=None,
                view=None):
    """Return True only after submitting the value GEMM. No copy or transpose."""
    if (tokens, seq, head_dim, kv_rank) != (512, 512, 576, 512) or heads not in _SOLUTIONS:
        return False
    if blas.version_string() != _BUILD:
        return False
    blas.set_stream(0)
    one, zero = ctypes.c_float(1), ctypes.c_float(0)
    f32, nn = ROCBLAS_DATATYPE_F32_R, ROCBLAS_OPERATION_NONE
    ldc = heads * kv_rank  # token-major output, interleaved heads
    args = (blas.handle, nn, nn, kv_rank, tokens, seq, ctypes.byref(one),
            keys, f32, head_dim, 0, scores, f32, seq, tokens * seq, ctypes.byref(zero),
            values, f32, ldc, kv_rank, values, f32, ldc, kv_rank, heads, f32,
            ROCBLAS_GEMM_ALGO_SOLUTION_INDEX, _SOLUTIONS[heads])
    gemm = blas.library.rocblas_gemm_strided_batched_ex
    # On a fresh handle this build can accept CHECK_SOLUTION_INDEX but fail
    # the launch until get_solutions has initialized its solution catalogue.
    query = getattr(blas.library, 'rocblas_gemm_strided_batched_ex_get_solutions', None)
    if query is None:
        return False
    if query.argtypes is None:
        int_ptr = ctypes.POINTER(ctypes.c_int)
        query.argtypes = [*gemm.argtypes[:-2], ctypes.c_uint32, int_ptr, int_ptr]
        query.restype = ctypes.c_int
    count = ctypes.c_int()
    query_args = (*args[:-1], 0)
    status = query(*query_args, None, ctypes.byref(count))
    if status in (2, 11):
        return False
    if status:
        raise RocblasError(status, 'enumerate Hy4 FP32 value solutions')
    if count.value <= 0:
        return False
    indices = (ctypes.c_int * count.value)()
    status = query(*query_args, indices, ctypes.byref(count))
    if status:
        raise RocblasError(status, 'list Hy4 FP32 value solutions')
    if _SOLUTIONS[heads] not in indices[:count.value]:
        return False
    status = gemm(*args, _CHECK_SOLUTION_INDEX)
    if status in (2, 11):  # not implemented or invalid solution for these operands
        return False
    if status:
        raise RocblasError(status, 'check Hy4 FP32 value solution')
    status = gemm(*args, 0)
    if status:
        raise RocblasError(status, 'launch Hy4 FP32 value solution')
    return True
