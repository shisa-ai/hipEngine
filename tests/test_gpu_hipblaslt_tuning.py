"""Operator-gate checks for the shipped per-shape hipBLASLt tuning table."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.hipblaslt import HipblasLt
from hipengine.core.hipblaslt_tuning import clear_table_cache, load_tuning_table
from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)


def _available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        ctypes.CDLL("libhipblaslt.so")
    except OSError:
        return False
    return True


def _rel_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    difference = candidate.astype(np.float64) - reference.astype(np.float64)
    return float(
        np.linalg.norm(difference)
        / max(float(np.linalg.norm(reference.astype(np.float64))), 1e-12)
    )


@pytest.mark.skipif(not _available(), reason="HIP/hipBLASLt is not available")
def test_shipped_tuning_entries_are_executable_and_operator_exact() -> None:
    clear_table_cache()
    runtime = get_hip_runtime()
    owner = HipblasLt()
    try:
        identity = owner.tuning_identity()
        if identity is None:
            pytest.skip("could not resolve current gfx/CU/hipBLASLt identity")
        table = load_tuning_table()
        entries = table.get(identity)
        if not entries:
            pytest.skip("no shipped tuning entries for this host")
        rng = np.random.default_rng(20261220)
        checked = 0
        reference_checked = 0
        for key in sorted(entries):
            weight_layout, rows, in_features, out_features, ab_type, cd_type, workspace_nbytes = key
            problem = owner.problem(
                rows,
                in_features,
                out_features,
                workspace_nbytes,
                ab_type=ab_type,
                cd_type=cd_type,
                weight_layout=weight_layout,
            )
            buffers = []
            try:
                tuned = problem.tuned_algorithm()
                assert tuned is not None, f"table entry not found for {key}"
                assert int(tuned.workspace_size) <= int(workspace_nbytes)
                fast = problem.fast_algorithm()
                assert bytes(fast.algo.data) == bytes(tuned.algo.data)
                assert int(fast.workspace_size) == int(tuned.workspace_size)
                default = problem.algorithm(4)

                x_host = rng.normal(0.0, 0.2, (rows, in_features)).astype(np.float16)
                weight_shape = (
                    (out_features, in_features)
                    if weight_layout == "tn"
                    else (in_features, out_features)
                )
                weight_host = rng.normal(0.0, 0.2, weight_shape).astype(np.float16)
                x = malloc(x_host.nbytes, runtime=runtime)
                weight = malloc(weight_host.nbytes, runtime=runtime)
                tuned_out = malloc(rows * out_features * 4, runtime=runtime)
                default_out = malloc(rows * out_features * 4, runtime=runtime)
                buffers.extend((x, weight, tuned_out, default_out))
                copy_host_to_device(x, host_array_ptr(x_host), x_host.nbytes, runtime=runtime)
                copy_host_to_device(
                    weight,
                    host_array_ptr(weight_host),
                    weight_host.nbytes,
                    runtime=runtime,
                )
                workspace_ptr = 0
                workspace = None
                if workspace_nbytes:
                    workspace = malloc(workspace_nbytes, runtime=runtime)
                    buffers.append(workspace)
                    workspace_ptr = int(workspace.ptr)
                problem.launch(
                    tuned, x.ptr, weight.ptr, tuned_out.ptr, workspace_ptr, stream=0
                )
                problem.launch(
                    default, x.ptr, weight.ptr, default_out.ptr, workspace_ptr, stream=0
                )
                runtime.device_synchronize()
                tuned_values = np.empty(rows * out_features, dtype=np.float32)
                default_values = np.empty(rows * out_features, dtype=np.float32)
                copy_device_to_host(
                    host_array_ptr(tuned_values),
                    tuned_out,
                    tuned_values.nbytes,
                    runtime=runtime,
                )
                copy_device_to_host(
                    host_array_ptr(default_values),
                    default_out,
                    default_values.nbytes,
                    runtime=runtime,
                )
                assert np.all(np.isfinite(tuned_values))
                assert np.all(np.isfinite(default_values))
                assert _rel_l2(tuned_values, default_values) <= 2.0e-3
                if reference_checked < 4 and rows * in_features * out_features <= 20_000_000:
                    reference_weight = (
                        weight_host.astype(np.float64).T
                        if weight_layout == "tn"
                        else weight_host.astype(np.float64)
                    )
                    reference = (
                        x_host.astype(np.float64) @ reference_weight
                    ).astype(np.float32)
                    assert _rel_l2(tuned_values.reshape(rows, out_features), reference) <= 2.0e-3
                    reference_checked += 1
                checked += 1
            finally:
                problem.close()
                for buffer in reversed(buffers):
                    free(buffer, runtime=runtime)
        assert checked == len(entries)
        assert reference_checked > 0
    finally:
        owner.close()
