"""Operator-gate checks for the shipped per-shape rocBLAS tuning table."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.core.rocblas import (
    ROCBLAS_DATATYPE_F16_R,
    ROCBLAS_DATATYPE_F32_R,
    Rocblas,
)
from hipengine.core.rocblas_tuning import (
    clear_table_cache,
    load_tuning_table,
    lookup_tuned_solution,
)


def _available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        ctypes.CDLL("librocblas.so")
    except OSError:
        return False
    return True


def _rel_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    return float(
        np.linalg.norm(difference)
        / max(float(np.linalg.norm(reference.astype(np.float64))), 1e-12)
    )


@pytest.mark.skipif(not _available(), reason="HIP/rocBLAS is not available")
def test_shipped_tuning_entries_are_executable_and_operator_exact() -> None:
    clear_table_cache()
    runtime = get_hip_runtime()
    blas = Rocblas.load()
    try:
        # Match the production EVIE/Surya contract: tuned solutions must also
        # launch when the caller supplies a null, zero-sized workspace.
        blas.set_workspace(0, 0)
        identity = blas.tuning_identity()
        if identity is None:
            pytest.skip("could not resolve current gfx/CU/rocBLAS identity")
        table = load_tuning_table()
        entries = table.get(identity)
        if not entries:
            pytest.skip("no shipped tuning entries for this host")
        rng = np.random.default_rng(20261220)
        checked = 0
        reference_checked = 0
        for key in sorted(entries):
            op, rows, in_features, out_features, compute, output = key
            assert op == "gemm_ex_rowmajor_nt_fp16"
            solution_index = lookup_tuned_solution(
                blas,
                op=op,
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                compute_datatype=compute,
                output_datatype=output,
            )
            assert solution_index is not None, f"table entry not enumerated for {key}"
            solutions = blas.gemm_ex_rowmajor_nt_fp16_solutions(
                rows=rows,
                in_features=in_features,
                out_features=out_features,
                compute_datatype=compute,
                output_datatype=output,
            )
            assert solution_index in solutions

            x_host = rng.normal(0.0, 0.2, (rows, in_features)).astype(np.float16)
            weight_host = rng.normal(0.0, 0.2, (out_features, in_features)).astype(
                np.float16
            )
            out_dtype = np.float32 if output == ROCBLAS_DATATYPE_F32_R else np.float16
            out_nbytes = rows * out_features * np.dtype(out_dtype).itemsize
            buffers = []
            try:
                x = malloc(x_host.nbytes, runtime=runtime)
                weight = malloc(weight_host.nbytes, runtime=runtime)
                tuned_out = malloc(out_nbytes, runtime=runtime)
                standard_out = malloc(out_nbytes, runtime=runtime)
                buffers.extend((x, weight, tuned_out, standard_out))
                copy_host_to_device(x, host_array_ptr(x_host), x_host.nbytes, runtime=runtime)
                copy_host_to_device(
                    weight,
                    host_array_ptr(weight_host),
                    weight_host.nbytes,
                    runtime=runtime,
                )
                blas._gemm_ex_rowmajor_nt_fp16(
                    x.ptr,
                    weight.ptr,
                    tuned_out.ptr,
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                    output_datatype=output,
                    compute_datatype=compute,
                    stream=0,
                    use_tuned=True,
                )
                blas._gemm_ex_rowmajor_nt_fp16(
                    x.ptr,
                    weight.ptr,
                    standard_out.ptr,
                    rows=rows,
                    in_features=in_features,
                    out_features=out_features,
                    output_datatype=output,
                    compute_datatype=compute,
                    stream=0,
                    use_tuned=False,
                )
                runtime.device_synchronize()
                tuned_values = np.empty(rows * out_features, dtype=out_dtype)
                standard_values = np.empty(rows * out_features, dtype=out_dtype)
                copy_device_to_host(
                    host_array_ptr(tuned_values),
                    tuned_out,
                    tuned_values.nbytes,
                    runtime=runtime,
                )
                copy_device_to_host(
                    host_array_ptr(standard_values),
                    standard_out,
                    standard_values.nbytes,
                    runtime=runtime,
                )
                assert np.all(np.isfinite(tuned_values))
                assert np.all(np.isfinite(standard_values))
                assert _rel_l2(tuned_values, standard_values) <= 2.0e-3
                if (
                    reference_checked < 4
                    and rows * in_features * out_features <= 20_000_000
                    and compute == ROCBLAS_DATATYPE_F32_R
                ):
                    reference = (
                        x_host.astype(np.float64) @ weight_host.astype(np.float64).T
                    ).astype(out_dtype)
                    assert _rel_l2(tuned_values.reshape(rows, out_features), reference) <= 2.0e-3
                    reference_checked += 1
                checked += 1
            finally:
                for buffer in reversed(buffers):
                    free(buffer, runtime=runtime)
        assert checked == len(entries)
        assert reference_checked > 0
    finally:
        blas.close()
