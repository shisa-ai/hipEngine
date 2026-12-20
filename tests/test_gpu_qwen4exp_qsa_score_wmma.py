"""FP16-WMMA prefill QSA block scorer operator checks.

The WMMA scorer stages each 16-block key tile once per 32-query tile and
accumulates FP16 operands in FP32. It changes arithmetic relative to the exact
FP32 rows scorer, so these gates check the operator error against the CPU
reference, the causal visible-block contract and sentinel preservation, and
top-k block-set agreement. The exact FP32 kernel remains the parity owner.
"""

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
from hipengine.kernels.cpu_reference.qwen4_exp import qsa_index_scores
from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
    build_qwen4_exp_qsa,
    qwen4_exp_qsa_score_rows_f32,
    qwen4_exp_qsa_score_rows_wmma_f16_f32,
)

HEADS = 4
INDEX_DIM = 128
SENTINEL = np.float32(-321.0)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(
    not _hip_available(), reason="HIP runtime is not available"
)


def _upload(array, runtime, buffers):
    host = np.ascontiguousarray(array)
    device = malloc(max(host.nbytes, 4), runtime=runtime)
    buffers.append(device)
    copy_host_to_device(device, host_array_ptr(host), runtime=runtime)
    return device


def _scores(queries, keys, *, rows=None, blocks=None, first_position=-1, ratio=4,
            wmma=True):
    runtime = get_hip_runtime()
    library = build_qwen4_exp_qsa(load=True)
    query_count = queries.shape[0] if rows is None else rows
    block_count = keys.shape[0] if blocks is None else blocks
    out = np.full((query_count, block_count), SENTINEL, dtype=np.float32)
    buffers = []
    try:
        q = _upload(queries, runtime, buffers)
        k = _upload(keys, runtime, buffers)
        s = _upload(out, runtime, buffers)
        fn = (
            qwen4_exp_qsa_score_rows_wmma_f16_f32
            if wmma else qwen4_exp_qsa_score_rows_f32
        )
        fn(
            q.ptr, k.ptr, s.ptr, query_count, block_count,
            first_position, ratio, library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), s, runtime=runtime)
    finally:
        for device in reversed(buffers):
            free(device, runtime=runtime)
    return out


def _operands(rng, rows, blocks, *, scale=0.2):
    queries = rng.normal(0.0, scale, size=(rows, HEADS, INDEX_DIM)).astype(np.float32)
    keys = rng.normal(0.0, scale, size=(blocks, INDEX_DIM)).astype(np.float32)
    return queries, keys


@pytest.mark.parametrize(
    "rows,blocks",
    [(1, 1), (3, 16), (16, 33), (32, 16), (33, 257), (70, 72)],
)
def test_wmma_scores_match_cpu_reference(rows, blocks):
    rng = np.random.default_rng(rows * 4099 + blocks)
    queries, keys = _operands(rng, rows, blocks)
    actual = _scores(queries, keys)
    expected = qsa_index_scores(queries, keys)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=2e-4)
    relative_l2 = np.linalg.norm(actual - expected) / max(
        np.linalg.norm(expected), 1e-9
    )
    assert relative_l2 < 2e-3


def test_wmma_scores_match_cpu_reference_at_larger_operand_scale():
    rng = np.random.default_rng(17)
    queries, keys = _operands(rng, 48, 96, scale=1.0)
    actual = _scores(queries, keys)
    expected = qsa_index_scores(queries, keys)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=3e-3)
    relative_l2 = np.linalg.norm(actual - expected) / max(
        np.linalg.norm(expected), 1e-9
    )
    assert relative_l2 < 2e-3


@pytest.mark.parametrize(
    "first_position,rows",
    [(63, 1), (64, 2), (2051, 15), (2051, 17), (6000, 33), (8190, 70)],
)
def test_wmma_causal_scores_match_exact_on_visible_blocks(first_position, rows):
    ratio = 4
    blocks = (first_position + rows) // ratio
    rng = np.random.default_rng(first_position + rows)
    queries, keys = _operands(rng, rows, blocks)
    exact = _scores(
        queries, keys, first_position=first_position, ratio=ratio, wmma=False
    )
    actual = _scores(
        queries, keys, first_position=first_position, ratio=ratio, wmma=True
    )
    assert np.isfinite(actual).all()
    for row in range(rows):
        visible = (first_position + row + 1) // ratio
        if visible:
            np.testing.assert_allclose(
                actual[row, :visible], exact[row, :visible],
                rtol=1e-2, atol=2e-4,
            )
        assert np.all(actual[row, visible:] == SENTINEL)


def test_wmma_preserves_relu_and_zero_edges():
    rng = np.random.default_rng(77)
    queries, keys = _operands(rng, 32, 48, scale=2.0)
    queries[0] = -np.abs(queries[0])
    keys[0] = np.abs(keys[0])
    queries[1] = 0.0
    queries[2, 1:] = 0.0
    queries[3, :, 1:] = 0.0
    keys[5] = 0.0
    keys[6] = -0.0
    actual = _scores(queries, keys)
    assert np.isfinite(actual).all()
    assert actual[0, 0] == 0.0
    assert np.all(actual[1] == 0.0)
    assert np.all(actual[:, 5] == 0.0)


def test_wmma_topk_block_set_agrees_with_exact_scorer():
    rng = np.random.default_rng(20261220)
    rows, blocks, budget = 32, 4096, 2048
    queries, keys = _operands(rng, rows, blocks)
    exact = _scores(queries, keys, wmma=False)
    actual = _scores(queries, keys, wmma=True)
    exact_top = np.argsort(-exact, axis=1)[:, :budget]
    actual_top = np.argsort(-actual, axis=1)[:, :budget]
    overlap = np.array([
        np.intersect1d(exact_top[row], actual_top[row]).size
        for row in range(rows)
    ])
    assert overlap.min() >= budget - 8
    assert overlap.mean() >= budget - 2


def test_wmma_kernel_is_registered_under_its_own_variant():
    from hipengine.kernels.hip_gfx1100.attention.qwen4_exp_qsa import (
        register_qwen4_exp_qsa_kernels,
    )
    from hipengine.kernels.registry import resolve

    register_qwen4_exp_qsa_kernels()
    assert (
        resolve(
            backend="hip_gfx1100",
            layer="qsa_index_score",
            quant="f32",
            variant="wmma_f16_rows",
        )
        is qwen4_exp_qsa_score_rows_wmma_f16_f32
    )
