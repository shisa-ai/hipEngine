"""Row-split qwen35 GGUF GDN prefill recurrence correctness.

The row-split kernel keeps the prepared-chain arithmetic but assigns four lanes
to each value column and stages a four-token Q/K/V window in LDS.  It is
therefore expected to agree with the exact direct LDS32 recurrence to FP32
round-off, including at segment boundaries, while remaining deterministic.
"""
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
from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
    build_qwen35_linear_attn_gdn,
    qwen35_gdn_prefill_recurrent_decode_order_exact_lds32_direct_nonvolatile_f32,
    qwen35_gdn_prefill_recurrent_decode_order_exact_segments_lds32_direct_nonvolatile_f32,
    qwen35_gdn_prefill_recurrent_rowsplit_f32,
    qwen35_gdn_prefill_recurrent_rowsplit_segments_f32,
)
from hipengine.kernels.registry import resolve


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


def _buffers(arrays, runtime):
    buffers = [malloc(a.nbytes, runtime=runtime) for a in arrays]
    for buf, host in zip(buffers, arrays, strict=True):
        copy_host_to_device(buf, host_array_ptr(np.ascontiguousarray(host)), runtime=runtime)
    return buffers


def _copy_out(buffer, shape, runtime):
    out = np.empty(shape, dtype=np.float32)
    copy_device_to_host(host_array_ptr(out), buffer, runtime=runtime)
    return out


@pytest.mark.parametrize("rows", [1, 3, 64, 255, 256, 257])
def test_rowsplit_single_matches_exact_nonvolatile(rows: int) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(1700 + rows)
    k_heads, v_heads, dim = 16, 32, 128
    qkv_width = 2 * k_heads * dim + v_heads * dim
    conv = rng.normal(0.0, 0.2, (rows, qkv_width)).astype(np.float32)
    beta = rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32)
    decay = np.exp(rng.normal(-0.01, 0.01, (rows, v_heads))).astype(np.float32)
    q_scale = rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32)
    k_scale = rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32)
    state0 = rng.normal(0.0, 0.1, (1, v_heads, dim, dim)).astype(np.float32)
    arrays = [conv, beta, decay, q_scale, k_scale, state0]
    buffers = _buffers(arrays, runtime)
    out = malloc(rows * v_heads * dim * 4, runtime=runtime)
    try:
        def run(fn):
            copy_host_to_device(
                buffers[5], host_array_ptr(state0), runtime=runtime
            )
            fn(
                buffers[0].ptr, buffers[1].ptr, buffers[2].ptr,
                buffers[3].ptr, buffers[4].ptr, buffers[5].ptr, out.ptr,
                rows, k_heads, v_heads, dim, dim,
                library=library, runtime=runtime,
            )
            runtime.device_synchronize()
            return (
                _copy_out(out, (rows, v_heads, dim), runtime),
                _copy_out(buffers[5], state0.shape, runtime),
            )

        exact_out, exact_state = run(
            qwen35_gdn_prefill_recurrent_decode_order_exact_lds32_direct_nonvolatile_f32
        )
        split_out, split_state = run(qwen35_gdn_prefill_recurrent_rowsplit_f32)
        repeat_out, repeat_state = run(qwen35_gdn_prefill_recurrent_rowsplit_f32)
        assert np.isfinite(split_out).all() and np.isfinite(split_state).all()
        np.testing.assert_array_equal(repeat_out, split_out)
        np.testing.assert_array_equal(repeat_state, split_state)
        np.testing.assert_allclose(split_out, exact_out, rtol=0.0, atol=2e-6)
        np.testing.assert_allclose(split_state, exact_state, rtol=0.0, atol=2e-6)
    finally:
        free(out, runtime=runtime)
        for buf in buffers:
            free(buf, runtime=runtime)


@pytest.mark.parametrize("lengths", [(64, 192), (1, 255, 1), (300, 213)])
def test_rowsplit_segments_match_exact_nonvolatile(lengths: tuple[int, ...]) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(1900 + len(lengths) * 31 + sum(lengths))
    k_heads, v_heads, dim = 16, 32, 128
    rows = sum(lengths)
    qkv_width = 2 * k_heads * dim + v_heads * dim
    conv = rng.normal(0.0, 0.2, (rows, qkv_width)).astype(np.float32)
    beta = rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32)
    decay = np.exp(rng.normal(-0.01, 0.01, (rows, v_heads))).astype(np.float32)
    q_scale = rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32)
    k_scale = rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32)
    segments = len(lengths)
    state0 = rng.normal(0.0, 0.1, (segments, v_heads, dim, dim)).astype(np.float32)
    cu = np.zeros((segments + 1,), dtype=np.int32)
    cu[1:] = np.cumsum(lengths)
    state_indices = np.arange(segments, dtype=np.int64)
    arrays = [conv, beta, decay, q_scale, k_scale, state0, cu, state_indices]
    buffers = _buffers(arrays, runtime)
    out = malloc(rows * v_heads * dim * 4, runtime=runtime)
    try:
        def run(fn):
            copy_host_to_device(buffers[5], host_array_ptr(state0), runtime=runtime)
            fn(
                buffers[0].ptr, buffers[1].ptr, buffers[2].ptr,
                buffers[3].ptr, buffers[4].ptr, buffers[5].ptr, out.ptr,
                buffers[6].ptr, buffers[7].ptr,
                rows, segments, k_heads, v_heads, dim, dim,
                library=library, runtime=runtime,
            )
            runtime.device_synchronize()
            return (
                _copy_out(out, (rows, v_heads, dim), runtime),
                _copy_out(buffers[5], state0.shape, runtime),
            )

        exact_out, exact_state = run(
            qwen35_gdn_prefill_recurrent_decode_order_exact_segments_lds32_direct_nonvolatile_f32
        )
        split_out, split_state = run(
            qwen35_gdn_prefill_recurrent_rowsplit_segments_f32
        )
        assert np.isfinite(split_out).all() and np.isfinite(split_state).all()
        np.testing.assert_allclose(split_out, exact_out, rtol=0.0, atol=2e-6)
        np.testing.assert_allclose(split_state, exact_state, rtol=0.0, atol=2e-6)
    finally:
        free(out, runtime=runtime)
        for buf in buffers:
            free(buf, runtime=runtime)


def test_rowsplit_registry_variants_resolve() -> None:
    assert resolve(
        backend="hip_gfx1100", layer="gdn_prefill_recurrent",
        quant="gguf_qwen35", variant="f32_rowsplit",
    ) is qwen35_gdn_prefill_recurrent_rowsplit_f32
    assert resolve(
        backend="hip_gfx1100", layer="gdn_prefill_recurrent",
        quant="gguf_qwen35", variant="f32_rowsplit_segments",
    ) is qwen35_gdn_prefill_recurrent_rowsplit_segments_f32
