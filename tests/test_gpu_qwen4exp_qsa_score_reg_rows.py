"""Register-resident QSA block scorer for 1-4 query windows is parent-exact.

Four index heads of 128 dimensions with one to four queries run the
register-resident eight-block-per-warp kernel. It changes query/key staging,
launch geometry and head reduction only; each score keeps the parent's
sequential per-head dot order and head-tree sum, so outputs are bit-identical
to the pair-per-workgroup parent and match the CPU reference.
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
    qwen4_exp_qsa_score_f32,
    qwen4_exp_qsa_score_h4_d128_reg_f32,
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


def _scores(queries, keys, *, mode):
    runtime = get_hip_runtime()
    library = build_qwen4_exp_qsa(load=True)
    query_count, blocks = queries.shape[0], keys.shape[0]
    out = np.full(query_count * blocks + 64, SENTINEL, dtype=np.float32)
    buffers = []
    try:
        devs = []
        for arr in (queries, keys, out):
            host = np.ascontiguousarray(arr)
            dev = malloc(host.nbytes, runtime=runtime)
            buffers.append(dev)
            copy_host_to_device(dev, host_array_ptr(host), runtime=runtime)
            devs.append(dev)
        if mode == "reg":
            qwen4_exp_qsa_score_h4_d128_reg_f32(
                devs[0].ptr, devs[1].ptr, devs[2].ptr,
                query_count, blocks, library=library, runtime=runtime,
            )
        else:
            qwen4_exp_qsa_score_f32(
                devs[0].ptr, devs[1].ptr, devs[2].ptr,
                query_count, blocks, HEADS, INDEX_DIM,
                library=library, runtime=runtime, parent=(mode == "parent"),
            )
        runtime.device_synchronize()
        copy_device_to_host(host_array_ptr(out), devs[2], runtime=runtime)
    finally:
        for dev in reversed(buffers):
            free(dev, runtime=runtime)
    assert np.all(out[query_count * blocks:] == SENTINEL)
    return out[: query_count * blocks].reshape(query_count, blocks)


def _operands(rng, query_count, blocks, *, scale=0.2, shift=0.0):
    queries = rng.normal(shift, scale, size=(query_count, HEADS, INDEX_DIM))
    keys = rng.normal(0.0, scale, size=(blocks, INDEX_DIM))
    return queries.astype(np.float32), keys.astype(np.float32)


@pytest.mark.parametrize("query_count", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "blocks", [1, 2, 7, 8, 9, 31, 32, 33, 1024, 16384]
)
def test_register_resident_score_is_bit_identical_to_parent(query_count, blocks):
    rng = np.random.default_rng(query_count * 4099 + blocks)
    queries, keys = _operands(rng, query_count, blocks)
    reg = _scores(queries, keys, mode="reg")
    routed = _scores(queries, keys, mode="dispatch")
    parent = _scores(queries, keys, mode="parent")
    assert np.isfinite(parent).all()
    np.testing.assert_array_equal(reg.view(np.uint32), parent.view(np.uint32))
    np.testing.assert_array_equal(routed.view(np.uint32), parent.view(np.uint32))


def test_register_resident_score_matches_parent_on_relu_and_zero_edges():
    rng = np.random.default_rng(77)
    queries, keys = _operands(rng, 4, 40, scale=3.0)
    queries[0] = -np.abs(queries[0])
    keys[0] = np.abs(keys[0])
    queries[1] = 0.0
    queries[2, 1:] = 0.0
    queries[3, :, 1:] = 0.0
    keys[5] = 0.0
    keys[6] = -0.0
    reg = _scores(queries, keys, mode="reg")
    parent = _scores(queries, keys, mode="parent")
    np.testing.assert_array_equal(reg.view(np.uint32), parent.view(np.uint32))
    assert reg[0, 0] == 0.0
    assert np.all(reg[1] == 0.0)
    assert np.all(reg[:, 5] == 0.0)


def test_register_resident_score_matches_cpu_reference():
    rng = np.random.default_rng(5)
    queries, keys = _operands(rng, 4, 72)
    reg = _scores(queries, keys, mode="reg")
    expected = qsa_index_scores(queries, keys)
    np.testing.assert_allclose(reg, expected, rtol=2e-5, atol=2e-5)


def test_five_to_fifteen_queries_match_parent():
    rng = np.random.default_rng(9)
    for query_count, blocks in ((5, 1), (5, 50), (5, 1024), (7, 33), (8, 50), (9, 31), (13, 4100), (15, 50)):
        queries, keys = _operands(rng, query_count, blocks)
        np.testing.assert_array_equal(
            _scores(queries, keys, mode="dispatch").view(np.uint32),
            _scores(queries, keys, mode="parent").view(np.uint32),
        )


def test_register_resident_wrapper_rejects_out_of_range_rows():
    runtime = get_hip_runtime()
    with pytest.raises(ValueError):
        qwen4_exp_qsa_score_h4_d128_reg_f32(1, 1, 1, 0, 4, runtime=runtime)
    with pytest.raises(ValueError):
        qwen4_exp_qsa_score_h4_d128_reg_f32(1, 1, 1, 5, 4, runtime=runtime)
    with pytest.raises(ValueError):
        qwen4_exp_qsa_score_h4_d128_reg_f32(1, 1, 1, 1, 0, runtime=runtime)
