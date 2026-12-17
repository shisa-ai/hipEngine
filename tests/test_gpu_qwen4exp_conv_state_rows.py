"""Per-token conv states of the Qwen4Exp exact conv prefill.

Contract: with ``state_rows_ptr`` the conv output and final state are
unchanged, and ``state_rows[t]`` equals the final state a prefill of the
first ``t + 1`` tokens leaves, bit for bit (what a speculative verifier
commits on a partial accept).
"""
import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import (
    copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc,
)
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.linear_attn.conv import (
    qwen4_exp_linear_attn_conv_prefill_exact_f32,
)


def _hip_available():
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


def _run(hidden, state0, weight, rows, *, capture=False, offset=0):
    runtime = get_hip_runtime()
    channels = hidden.shape[1]
    bufs = {
        "hidden": malloc(hidden[:rows].nbytes, runtime=runtime),
        "state": malloc(state0.nbytes, runtime=runtime),
        "weight": malloc(weight.nbytes, runtime=runtime),
        "out": malloc(rows * channels * 4, runtime=runtime),
        "rows": malloc(max(rows, 1) * state0.nbytes + offset, runtime=runtime),
    }
    try:
        copy_host_to_device(bufs["hidden"], host_array_ptr(np.ascontiguousarray(hidden[:rows])),
                            runtime=runtime)
        copy_host_to_device(bufs["state"], host_array_ptr(state0), runtime=runtime)
        copy_host_to_device(bufs["weight"], host_array_ptr(weight), runtime=runtime)
        qwen4_exp_linear_attn_conv_prefill_exact_f32(
            bufs["hidden"].ptr, bufs["state"].ptr, bufs["weight"].ptr, bufs["out"].ptr,
            rows, channels, 4, state_rows_ptr=bufs["rows"].ptr + offset if capture else 0)
        runtime.device_synchronize()
        out = np.empty((rows, channels), np.float32)
        final = np.empty_like(state0)
        per_row = np.empty((rows,) + state0.shape, np.float32)
        copy_device_to_host(host_array_ptr(out), bufs["out"], runtime=runtime)
        copy_device_to_host(host_array_ptr(final), bufs["state"], runtime=runtime)
        if capture:
            runtime.memcpy(host_array_ptr(per_row), bufs["rows"].ptr + offset,
                           per_row.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return out, final, per_row
    finally:
        for buf in bufs.values():
            free(buf, runtime=runtime)


@pytest.mark.parametrize('rows,channels', [
    (1, 10240), (2, 10240), (3, 8192), (4, 10240), (5, 67), (6, 10240),
    (7, 513), (8, 8192), (9, 8192), (17, 67),
])
def test_conv_state_rows_are_each_prefix_final_state(rows, channels):
    rng = np.random.default_rng(rows)
    hidden = rng.normal(0, 1, (rows, channels)).astype(np.float32)
    state0 = rng.normal(0, 1, (channels, 4)).astype(np.float32)
    weight = rng.normal(0, 0.5, (channels, 4)).astype(np.float32)
    plain_out, plain_final, _ = _run(hidden, state0, weight, rows)
    out, final, per_row = _run(hidden, state0, weight, rows, capture=True)
    assert np.array_equal(out.view(np.uint32), plain_out.view(np.uint32))
    assert np.array_equal(final.view(np.uint32), plain_final.view(np.uint32))
    for t in range(rows):
        _, prefix_final, _ = _run(hidden, state0, weight, t + 1)
        assert np.array_equal(per_row[t].view(np.uint32), prefix_final.view(np.uint32)), t
    if rows == 3:
        unaligned = _run(hidden, state0, weight, rows, capture=True, offset=4)
        for aligned, fallback in zip((out, final, per_row), unaligned, strict=True):
            assert aligned.tobytes() == fallback.tobytes()
    windows = np.concatenate((state0[:, 1:].T, hidden)).astype(np.float64)
    taps = np.lib.stride_tricks.sliding_window_view(windows, 4, axis=0)
    acc = (taps * weight).sum(axis=-1)
    ref = acc / (1 + np.exp(-acc))
    assert np.linalg.norm(out - ref) <= 1e-5 * np.linalg.norm(ref)


@pytest.mark.parametrize('rows', [2, 3, 4, 8])
def test_verifier_conv_and_snapshots_use_one_launch(rows):
    rt = get_hip_runtime()
    channels = 8192
    buf = malloc(5 * rows * channels * 4 * 4, runtime=rt)
    try:
        ptrs = [buf.ptr + i * rows * channels * 4 * 4 for i in range(5)]
        stream = rt.stream_create(nonblocking=True)
        try:
            rt.stream_begin_capture(stream)
            try:
                qwen4_exp_linear_attn_conv_prefill_exact_f32(
                    *ptrs[:4], rows, channels, 4, state_rows_ptr=ptrs[4], stream=stream)
            finally:
                graph = rt.stream_end_capture(stream)
            try:
                assert len(rt.graph_nodes(graph)) == 1
            finally:
                rt.graph_destroy(graph)
        finally:
            rt.stream_destroy(stream)
    finally:
        free(buf, runtime=rt)
