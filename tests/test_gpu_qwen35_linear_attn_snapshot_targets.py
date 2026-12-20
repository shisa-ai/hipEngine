"""In-kernel snapshot targets for Qwen3.5 conv/GDN prefill kernels.

Every snapshot-capable route writes the boundary state into the caller's
snapshot buffer while producing the same output and final live state as the
non-snapshot route.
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
from hipengine.kernels.hip_gfx1100.linear_attn.conv import (
    qwen35_linear_attn_conv_prefill_f32,
    qwen35_linear_attn_conv_prefill_f32_tile32x128,
)
from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
    build_qwen35_linear_attn_gdn,
    qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_f32,
    qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_fp16state,
    qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_f32,
    qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_fp16state,
    qwen35_gdn_prefill_recurrent_normalized_cluster8_f32,
    qwen35_gdn_prefill_recurrent_normalized_segments_cluster8_f32,
    qwen35_gdn_prefill_recurrent_rowsplit_f32,
    qwen35_gdn_prefill_recurrent_rowsplit_segments_f32,
)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime unavailable")


@pytest.fixture(scope="module", autouse=True)
def _build_for_detected_target(hip_test_target_arch):
    from hipengine.kernels.backends import hip_target_arch_environment

    with hip_target_arch_environment(hip_test_target_arch):
        yield


class _Bufs:
    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.buffers = []

    def upload(self, array: np.ndarray):
        host = np.ascontiguousarray(array)
        buf = malloc(host.nbytes, runtime=self.runtime)
        self.buffers.append(buf)
        copy_host_to_device(buf, host_array_ptr(host), runtime=self.runtime)
        return buf

    def empty(self, shape: tuple[int, ...], dtype) -> tuple[object, np.ndarray]:
        host = np.zeros(shape, dtype=dtype)
        buf = malloc(host.nbytes, runtime=self.runtime)
        self.buffers.append(buf)
        return buf, host

    def download(self, buf, shape: tuple[int, ...], dtype) -> np.ndarray:
        host = np.empty(shape, dtype=dtype)
        copy_device_to_host(host_array_ptr(host), buf, host.nbytes, runtime=self.runtime)
        return host

    def close(self) -> None:
        for buf in reversed(self.buffers):
            free(buf, runtime=self.runtime)


@pytest.mark.parametrize(
    "launch",
    [qwen35_linear_attn_conv_prefill_f32, qwen35_linear_attn_conv_prefill_f32_tile32x128],
)
def test_conv_prefill_snapshot_matches_final_state_and_output(launch) -> None:
    runtime = get_hip_runtime()
    rng = np.random.default_rng(4811)
    tokens, channels, kernel_size = 37, 257, 4
    hidden = rng.normal(0.0, 0.5, (tokens, channels)).astype(np.float32)
    state = rng.normal(0.0, 0.25, (channels, kernel_size)).astype(np.float32)
    weight = rng.normal(0.0, 0.2, (channels, kernel_size)).astype(np.float32)
    bufs = _Bufs(runtime)
    try:
        hidden_dev = bufs.upload(hidden)
        weight_dev = bufs.upload(weight)
        state_dev = bufs.upload(state)
        out_dev, _ = bufs.empty((tokens, channels), np.float32)
        launch(hidden_dev.ptr, state_dev.ptr, weight_dev.ptr, out_dev.ptr,
               tokens, channels, kernel_size, runtime=runtime)
        runtime.device_synchronize()
        baseline_out = bufs.download(out_dev, (tokens, channels), np.float32)
        baseline_state = bufs.download(state_dev, state.shape, np.float32)

        copy_host_to_device(state_dev, host_array_ptr(state), runtime=runtime)
        snapshot_dev, snapshot_host = bufs.empty(state.shape, np.float32)
        launch(hidden_dev.ptr, state_dev.ptr, weight_dev.ptr, out_dev.ptr,
               tokens, channels, kernel_size,
               snapshot_ptr=snapshot_dev.ptr, snapshot_row=tokens - 1,
               runtime=runtime)
        runtime.device_synchronize()
        snap_out = bufs.download(out_dev, (tokens, channels), np.float32)
        snap_state = bufs.download(state_dev, state.shape, np.float32)
        snapshot = bufs.download(snapshot_dev, state.shape, np.float32)
    finally:
        bufs.close()
    np.testing.assert_array_equal(snap_out, baseline_out)
    np.testing.assert_array_equal(snap_state, baseline_state)
    np.testing.assert_array_equal(snapshot, baseline_state)
    assert not np.array_equal(snapshot_host, snapshot)


def _compact_arrays(rng, *, tokens: int, k_heads: int, v_heads: int,
                    k_dim: int = 128, v_dim: int = 128, slots: int = 1):
    return (
        rng.normal(0.0, 0.3, (tokens, k_heads, k_dim)).astype(np.float32),
        rng.normal(0.0, 0.3, (tokens, k_heads, k_dim)).astype(np.float32),
        rng.normal(0.0, 0.3, (tokens, v_heads, v_dim)).astype(np.float32),
        rng.uniform(0.1, 1.0, (tokens, v_heads)).astype(np.float32),
        rng.uniform(0.5, 0.99, (tokens, v_heads)).astype(np.float32),
        rng.normal(0.0, 0.05, (slots, v_heads, k_dim, v_dim)).astype(np.float32),
    )


def _cluster_arrays(rng, *, tokens: int, v_heads: int,
                    k_dim: int = 128, v_dim: int = 128, slots: int = 1):
    return (
        rng.normal(0.0, 0.3, (tokens, v_heads, k_dim)).astype(np.float32),
        rng.normal(0.0, 0.3, (tokens, v_heads, k_dim)).astype(np.float32),
        rng.normal(0.0, 0.3, (tokens, v_heads, v_dim)).astype(np.float32),
        rng.uniform(0.1, 1.0, (tokens, v_heads)).astype(np.float32),
        rng.uniform(0.5, 0.99, (tokens, v_heads)).astype(np.float32),
        rng.normal(0.0, 0.05, (slots, v_heads, k_dim, v_dim)).astype(np.float32),
    )


def _run_gdn_single(
    *,
    library,
    runtime,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    beta: np.ndarray,
    decay: np.ndarray,
    state: np.ndarray,
    launch,
    compact: bool,
    state_dtype=np.float32,
    snapshot_token: int,
):
    tokens, num_v_heads, head_v_dim = v.shape
    bufs = _Bufs(runtime)
    try:
        q_dev = bufs.upload(q)
        k_dev = bufs.upload(k)
        v_dev = bufs.upload(v)
        beta_dev = bufs.upload(beta)
        decay_dev = bufs.upload(decay)
        state_h = np.asarray(state, dtype=state_dtype)
        state_dev = bufs.upload(state_h)
        out_dev, _ = bufs.empty(v.shape, np.float32)

        def run(snapshot: bool):
            copy_host_to_device(state_dev, host_array_ptr(state_h), runtime=runtime)
            kwargs = {}
            if snapshot:
                snapshot_dev, _ = bufs.empty(state_h.shape[1:], state_dtype)
                kwargs = {
                    "snapshot_ptr": snapshot_dev.ptr,
                    "snapshot_token": snapshot_token,
                }
            shape_args = (
                (tokens, q.shape[1], num_v_heads, 128, head_v_dim)
                if compact
                else (tokens, num_v_heads, 128, head_v_dim)
            )
            launch(
                q_dev.ptr, k_dev.ptr, v_dev.ptr, beta_dev.ptr, decay_dev.ptr,
                state_dev.ptr, out_dev.ptr, *shape_args,
                library=library, runtime=runtime, **kwargs,
            )
            runtime.device_synchronize()
            result = (
                bufs.download(out_dev, v.shape, np.float32),
                bufs.download(state_dev, state_h.shape, state_dtype),
            )
            if snapshot:
                return (*result, bufs.download(snapshot_dev, state_h.shape[1:], state_dtype))
            return result

        baseline_out, baseline_state = run(False)
        snap_out, snap_state, snapshot = run(True)
    finally:
        bufs.close()
    return baseline_out, baseline_state, snap_out, snap_state, snapshot


@pytest.mark.parametrize(
    ("launch", "state_dtype"),
    [
        (qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_f32, np.float32),
        (qwen35_gdn_prefill_recurrent_compact_normalized_wave32_xor_fp16state, np.float16),
    ],
)
def test_compact_normalized_single_snapshot_matches_final_state(launch, state_dtype) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4921)
    q, k, v, beta, decay, state = _compact_arrays(
        rng, tokens=5, k_heads=2, v_heads=4, v_dim=64
    )
    base_out, base_state, snap_out, snap_state, snapshot = _run_gdn_single(
        library=library, runtime=runtime, q=q, k=k, v=v, beta=beta, decay=decay,
        state=state, launch=launch, compact=True, state_dtype=state_dtype,
        snapshot_token=4,
    )
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[0])


@pytest.mark.parametrize(
    "launch",
    [
        qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_f32,
        qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_fp16state,
    ],
)
def test_compact_normalized_segments_snapshot_matches_first_segment_final_state(launch) -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4937)
    state_dtype = (
        np.float16
        if launch is qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_fp16state
        else np.float32
    )
    q, k, v, beta, decay, state = _compact_arrays(
        rng, tokens=7, k_heads=2, v_heads=4, v_dim=64, slots=2
    )
    cu = np.asarray([0, 3, 7], dtype=np.int32)
    indices = np.asarray([1, 0], dtype=np.int64)
    bufs = _Bufs(runtime)
    try:
        q_dev = bufs.upload(q)
        k_dev = bufs.upload(k)
        v_dev = bufs.upload(v)
        beta_dev = bufs.upload(beta)
        decay_dev = bufs.upload(decay)
        state_h = np.asarray(state, dtype=state_dtype)
        state_dev = bufs.upload(state_h)
        out_dev, _ = bufs.empty(v.shape, np.float32)
        cu_dev = bufs.upload(cu)
        idx_dev = bufs.upload(indices)
        snapshot_dev, _ = bufs.empty(state_h.shape[1:], state_dtype)

        def run(snapshot: bool):
            copy_host_to_device(state_dev, host_array_ptr(state_h), runtime=runtime)
            kwargs = {}
            if snapshot:
                kwargs = {"snapshot_ptr": snapshot_dev.ptr, "snapshot_token": 2}
            launch(
                q_dev.ptr, k_dev.ptr, v_dev.ptr, beta_dev.ptr, decay_dev.ptr,
                state_dev.ptr, out_dev.ptr, cu_dev.ptr, idx_dev.ptr,
                7, 2, 2, 4, 128, 64,
                library=library, runtime=runtime, **kwargs,
            )
            runtime.device_synchronize()
            result = (
                bufs.download(out_dev, v.shape, np.float32),
                bufs.download(state_dev, state_h.shape, state_dtype),
            )
            if snapshot:
                return (*result, bufs.download(snapshot_dev, state_h.shape[1:], state_dtype))
            return result

        base_out, base_state = run(False)
        snap_out, snap_state, snapshot = run(True)
    finally:
        bufs.close()
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[1])


def test_cluster8_single_snapshot_matches_final_state() -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4951)
    q, k, v, beta, decay, state = _cluster_arrays(
        rng, tokens=5, v_heads=2, v_dim=64
    )
    base_out, base_state, snap_out, snap_state, snapshot = _run_gdn_single(
        library=library, runtime=runtime, q=q, k=k, v=v, beta=beta, decay=decay,
        state=state, launch=qwen35_gdn_prefill_recurrent_normalized_cluster8_f32,
        compact=False, snapshot_token=4,
    )
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[0])


def test_cluster8_segments_snapshot_matches_first_segment_final_state() -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4963)
    q, k, v, beta, decay, state = _cluster_arrays(
        rng, tokens=7, v_heads=2, v_dim=64, slots=2
    )
    cu = np.asarray([0, 3, 7], dtype=np.int32)
    indices = np.asarray([1, 0], dtype=np.int64)
    bufs = _Bufs(runtime)
    try:
        q_dev = bufs.upload(q)
        k_dev = bufs.upload(k)
        v_dev = bufs.upload(v)
        beta_dev = bufs.upload(beta)
        decay_dev = bufs.upload(decay)
        state_dev = bufs.upload(state)
        out_dev, _ = bufs.empty(v.shape, np.float32)
        cu_dev = bufs.upload(cu)
        idx_dev = bufs.upload(indices)
        snapshot_dev, _ = bufs.empty(state.shape[1:], np.float32)

        def run(snapshot: bool):
            copy_host_to_device(state_dev, host_array_ptr(state), runtime=runtime)
            kwargs = {}
            if snapshot:
                kwargs = {"snapshot_ptr": snapshot_dev.ptr, "snapshot_token": 2}
            qwen35_gdn_prefill_recurrent_normalized_segments_cluster8_f32(
                q_dev.ptr, k_dev.ptr, v_dev.ptr, beta_dev.ptr, decay_dev.ptr,
                state_dev.ptr, out_dev.ptr, cu_dev.ptr, idx_dev.ptr,
                7, 2, 2, 128, 64,
                library=library, runtime=runtime, **kwargs,
            )
            runtime.device_synchronize()
            result = (
                bufs.download(out_dev, v.shape, np.float32),
                bufs.download(state_dev, state.shape, np.float32),
            )
            if snapshot:
                return (*result, bufs.download(snapshot_dev, state.shape[1:], np.float32))
            return result

        base_out, base_state = run(False)
        snap_out, snap_state, snapshot = run(True)
    finally:
        bufs.close()
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[1])


def _rowsplit_arrays(rng, *, rows: int, k_heads: int, v_heads: int,
                     dim: int, slots: int = 1):
    qkv_width = 2 * k_heads * dim + v_heads * dim
    return (
        rng.normal(0.0, 0.2, (rows, qkv_width)).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, v_heads)).astype(np.float32),
        np.exp(rng.normal(-0.01, 0.01, (rows, v_heads))).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32),
        rng.normal(0.0, 0.2, (rows, k_heads)).astype(np.float32),
        rng.normal(0.0, 0.1, (slots, v_heads, dim, dim)).astype(np.float32),
    )


def test_rowsplit_single_snapshot_matches_final_state() -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4973)
    conv, beta, decay, q_scale, k_scale, state = _rowsplit_arrays(
        rng, rows=17, k_heads=16, v_heads=32, dim=128
    )
    bufs = _Bufs(runtime)
    try:
        conv_dev = bufs.upload(conv)
        beta_dev = bufs.upload(beta)
        decay_dev = bufs.upload(decay)
        q_dev = bufs.upload(q_scale)
        k_dev = bufs.upload(k_scale)
        state_dev = bufs.upload(state)
        out_dev, _ = bufs.empty((17, 32, 128), np.float32)
        snapshot_dev, _ = bufs.empty(state.shape[1:], np.float32)

        def run(snapshot: bool):
            copy_host_to_device(state_dev, host_array_ptr(state), runtime=runtime)
            kwargs = {}
            if snapshot:
                kwargs = {"snapshot_ptr": snapshot_dev.ptr, "snapshot_token": 16}
            qwen35_gdn_prefill_recurrent_rowsplit_f32(
                conv_dev.ptr, beta_dev.ptr, decay_dev.ptr, q_dev.ptr, k_dev.ptr,
                state_dev.ptr, out_dev.ptr, 17, 16, 32, 128, 128,
                library=library, runtime=runtime, **kwargs,
            )
            runtime.device_synchronize()
            result = (
                bufs.download(out_dev, (17, 32, 128), np.float32),
                bufs.download(state_dev, state.shape, np.float32),
            )
            if snapshot:
                return (*result, bufs.download(snapshot_dev, state.shape[1:], np.float32))
            return result

        base_out, base_state = run(False)
        snap_out, snap_state, snapshot = run(True)
    finally:
        bufs.close()
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[0])


def test_rowsplit_segments_snapshot_matches_first_segment_final_state() -> None:
    runtime = get_hip_runtime()
    library = build_qwen35_linear_attn_gdn(load=True)
    rng = np.random.default_rng(4987)
    lengths = (5, 6)
    rows = sum(lengths)
    conv, beta, decay, q_scale, k_scale, state = _rowsplit_arrays(
        rng, rows=rows, k_heads=16, v_heads=32, dim=128, slots=2
    )
    cu = np.asarray([0, 5, 11], dtype=np.int32)
    indices = np.asarray([1, 0], dtype=np.int64)
    bufs = _Bufs(runtime)
    try:
        conv_dev = bufs.upload(conv)
        beta_dev = bufs.upload(beta)
        decay_dev = bufs.upload(decay)
        q_dev = bufs.upload(q_scale)
        k_dev = bufs.upload(k_scale)
        state_dev = bufs.upload(state)
        out_dev, _ = bufs.empty((rows, 32, 128), np.float32)
        cu_dev = bufs.upload(cu)
        idx_dev = bufs.upload(indices)
        snapshot_dev, _ = bufs.empty(state.shape[1:], np.float32)

        def run(snapshot: bool):
            copy_host_to_device(state_dev, host_array_ptr(state), runtime=runtime)
            kwargs = {}
            if snapshot:
                kwargs = {"snapshot_ptr": snapshot_dev.ptr, "snapshot_token": 4}
            qwen35_gdn_prefill_recurrent_rowsplit_segments_f32(
                conv_dev.ptr, beta_dev.ptr, decay_dev.ptr, q_dev.ptr, k_dev.ptr,
                state_dev.ptr, out_dev.ptr, cu_dev.ptr, idx_dev.ptr,
                rows, 2, 16, 32, 128, 128,
                library=library, runtime=runtime, **kwargs,
            )
            runtime.device_synchronize()
            result = (
                bufs.download(out_dev, (rows, 32, 128), np.float32),
                bufs.download(state_dev, state.shape, np.float32),
            )
            if snapshot:
                return (*result, bufs.download(snapshot_dev, state.shape[1:], np.float32))
            return result

        base_out, base_state = run(False)
        snap_out, snap_state, snapshot = run(True)
    finally:
        bufs.close()
    np.testing.assert_array_equal(snap_out, base_out)
    np.testing.assert_array_equal(snap_state, base_state)
    np.testing.assert_array_equal(snapshot, base_state[1])
