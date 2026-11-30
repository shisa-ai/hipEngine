"""FP32 value product for a full Hy4 prefill block on gfx1151."""
from __future__ import annotations

import ctypes

from hipengine.core.rocblas import (
    ROCBLAS_DATATYPE_F32_R, ROCBLAS_GEMM_ALGO_SOLUTION_INDEX,
    ROCBLAS_OPERATION_NONE, RocblasError,
)


# These signed solution indices belong to the installed rocBLAS build, not to
# the model. Other versions and layouts use the ordinary FP32 strided GEMM.
_SOLUTIONS = {32: -628, 64: -629}
_BUILD = '5.6.0.8d1ae90e'
_CHECK_SOLUTION_INDEX = 0x8


def full_strided_value(blas, keys, scores, values, tokens, heads, head_dim, kv_rank, seq):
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
