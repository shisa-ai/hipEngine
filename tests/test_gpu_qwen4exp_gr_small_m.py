from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc,
)
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    qwen4_exp_gr_down_inject_wmma_small_m,
    qwen4_exp_gr_down_pack8_decode,
    qwen4_exp_gr_up_mean_pack8_decode,
    qwen4_exp_gr_up_mean_wmma_small_m,
)
from tests.test_gpu_gguf_k_gemv import make_q8_0_weight


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


def _rel_l2(actual, expected):
    return float(np.linalg.norm(actual - expected) / (np.linalg.norm(expected) + 1e-12))


def _run(rows, hidden, low_rank, inject):
    runtime = get_hip_runtime()
    rng = np.random.default_rng(rows * 31 + hidden + low_rank + int(inject))
    width = 4 * hidden
    x = rng.normal(0, 0.15, (rows, width)).astype(np.float32)
    inject_weight = rng.normal(0, 0.02, (4, width)).astype(np.float32)
    down = make_q8_0_weight(low_rank, width)
    up = make_q8_0_weight(width, low_rank)
    buffers = {}
    for name, value in (
        ("x", x), ("inject", inject_weight), ("down", down), ("up", up),
    ):
        buffers[name] = malloc(value.nbytes, runtime=runtime)
        copy_host_to_device(buffers[name], host_array_ptr(value), runtime=runtime)
    outs = {}
    for name, nbytes in (
        ("low_w", rows * low_rank * 4),
        ("inj_w", rows * 4 * 4),
        ("gate_w", rows * width * 4),
        ("mix_w", rows * hidden * 4),
        ("low_p", rows * low_rank * 4),
        ("inj_p", rows * 4 * 4),
        ("mix_p", rows * hidden * 4),
        ("partial", 8 * rows * low_rank * 4),
    ):
        outs[name] = malloc(nbytes, runtime=runtime)
    try:
        def down_wmma():
            qwen4_exp_gr_down_inject_wmma_small_m(
                buffers["x"].ptr, buffers["down"].ptr,
                buffers["inject"].ptr if inject else 0,
                outs["low_w"].ptr, outs["inj_w"].ptr, outs["partial"].ptr,
                rows, width, low_rank, 8, 0.25, runtime=runtime,
            )

        def up_wmma():
            qwen4_exp_gr_up_mean_wmma_small_m(
                outs["low_w"].ptr, buffers["up"].ptr, buffers["x"].ptr,
                outs["gate_w"].ptr, outs["mix_w"].ptr,
                rows, 4, hidden, low_rank, runtime=runtime,
            )

        def down_pack8():
            qwen4_exp_gr_down_pack8_decode(
                buffers["x"].ptr, buffers["down"].ptr,
                buffers["inject"].ptr if inject else 0,
                outs["low_p"].ptr, outs["inj_p"].ptr,
                rows, width, low_rank, 0.25, runtime=runtime,
            )

        def up_pack8():
            qwen4_exp_gr_up_mean_pack8_decode(
                outs["low_p"].ptr, buffers["up"].ptr, buffers["x"].ptr,
                outs["mix_p"].ptr, rows, 4, hidden, low_rank, runtime=runtime,
            )

        down_wmma(); up_wmma(); down_pack8(); up_pack8()
        runtime.device_synchronize()

        def read(name, count):
            array = np.empty(count, dtype=np.float32)
            copy_device_to_host(
                host_array_ptr(array), outs[name], array.nbytes, runtime=runtime,
            )
            return array

        actual = (
            read("low_w", rows * low_rank),
            read("inj_w", rows * 4),
            read("mix_w", rows * hidden),
        )
        expected = (
            read("low_p", rows * low_rank),
            read("inj_p", rows * 4),
            read("mix_p", rows * hidden),
        )
        # Repeat to prove the split-K partial reduction is deterministic.
        down_wmma(); up_wmma(); runtime.device_synchronize()
        repeated = (
            read("low_w", rows * low_rank),
            read("inj_w", rows * 4),
            read("mix_w", rows * hidden),
        )
        for left, right in zip(actual, repeated, strict=True):
            np.testing.assert_array_equal(left, right)
        assert np.isfinite(actual[0]).all() and np.isfinite(actual[2]).all()
        assert _rel_l2(actual[0], expected[0]) < 5e-4
        assert _rel_l2(actual[2], expected[2]) < 2e-3
        assert float(np.max(np.abs(actual[0] - expected[0]))) < 1e-2
        assert float(np.max(np.abs(actual[2] - expected[2]))) < 1e-2
        if inject:
            assert _rel_l2(actual[1], expected[1]) < 1e-6
        else:
            np.testing.assert_array_equal(actual[1], np.zeros(rows * 4, np.float32))
    finally:
        for buffer in (*buffers.values(), *outs.values()):
            free(buffer, runtime=runtime)


@pytest.mark.parametrize("hidden,low_rank", [(2048, 256), (2560, 320)])
@pytest.mark.parametrize("rows", [2, 3, 4, 5, 8, 9, 13, 16])
@pytest.mark.parametrize("inject", [True, False])
def test_small_m_wmma_gr_matches_pack8_chain(rows, hidden, low_rank, inject):
    _run(rows, hidden, low_rank, inject)


def test_gr_scratch_owns_small_m_partial_buffer():
    from hipengine.runtime.qwen4_exp_runner import (
        GR_SMALL_M_MAX_ROWS, GR_SMALL_M_SPLIT_K, Qwen4ExpGRScratch,
    )

    runtime = get_hip_runtime()
    scratch = Qwen4ExpGRScratch.allocate(
        rows=8, branches=4, hidden=2048, low_rank=256, runtime=runtime,
    )
    try:
        assert scratch.wmma_partial is not None
        assert scratch.wmma_partial.nbytes >= (
            GR_SMALL_M_MAX_ROWS * GR_SMALL_M_SPLIT_K * 256 * 4
        )
    finally:
        scratch.close()
