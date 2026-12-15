"""Wave count is a launch geometry, not an arithmetic choice.

The GDN compact prefill recurrence runs one wave per value column and both of
its reductions are warp-local ``__shfl_xor`` trees, so blocks carrying 1, 2, 4,
or 8 waves must produce bit-identical output and state. The wave count is
screened for speed (8 waves is fastest on every shape measured), and this test
holds the equality that makes that screen safe.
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
from hipengine.kernels.hip_gfx1100.linear_attn import (
    build_qwen35_linear_attn_gdn,
    qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_f32,
    qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_waves_f32,
)

WAVE_COUNTS = (1, 2, 4, 8)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


class _Buffers:
    def __init__(self) -> None:
        self._buffers = []

    def from_host(self, array: np.ndarray):
        contiguous = np.ascontiguousarray(array)
        buffer = malloc(contiguous.nbytes)
        self._buffers.append(buffer)
        copy_host_to_device(buffer, host_array_ptr(contiguous), contiguous.nbytes)
        return buffer

    def empty(self, nbytes: int):
        buffer = malloc(int(nbytes))
        self._buffers.append(buffer)
        return buffer

    def close(self) -> None:
        for buffer in reversed(self._buffers):
            free(buffer)
        self._buffers.clear()


def _run(waves: int | None) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261124)
    num_k_heads, num_v_heads = 16, 48
    head_k_dim, head_v_dim = 128, 128
    cu_seqlens = np.asarray([0, 13, 24], dtype=np.int32)
    state_indices = np.asarray([1, 0], dtype=np.int64)
    segments = len(state_indices)
    total_tokens = int(cu_seqlens[-1])
    num_slots = 2
    query = rng.normal(0.0, 0.3, size=(total_tokens * num_k_heads, head_k_dim)).astype(np.float32)
    key = rng.normal(0.0, 0.3, size=(total_tokens * num_k_heads, head_k_dim)).astype(np.float32)
    value = rng.normal(0.0, 0.3, size=(total_tokens * num_v_heads, head_v_dim)).astype(np.float32)
    beta = rng.uniform(0.1, 1.0, size=(total_tokens * num_v_heads,)).astype(np.float32)
    decay = rng.uniform(0.5, 0.99, size=(total_tokens * num_v_heads,)).astype(np.float32)
    state = rng.normal(
        0.0, 0.1, size=(num_slots, num_v_heads, head_k_dim, head_v_dim)
    ).astype(np.float32)
    out_elem = total_tokens * num_v_heads * head_v_dim
    library = build_qwen35_linear_attn_gdn(load=True)
    runtime = get_hip_runtime()
    bufs = _Buffers()
    try:
        query_dev = bufs.from_host(query)
        key_dev = bufs.from_host(key)
        value_dev = bufs.from_host(value)
        beta_dev = bufs.from_host(beta)
        decay_dev = bufs.from_host(decay)
        state_dev = bufs.from_host(state)
        out_dev = bufs.empty(out_elem * np.dtype(np.float32).itemsize)
        cu_dev = bufs.from_host(cu_seqlens)
        indices_dev = bufs.from_host(state_indices)
        common = (
            query_dev.ptr, key_dev.ptr, value_dev.ptr, beta_dev.ptr, decay_dev.ptr,
            state_dev.ptr, out_dev.ptr, cu_dev.ptr, indices_dev.ptr,
            total_tokens, segments, num_k_heads, num_v_heads, head_k_dim, head_v_dim,
        )
        if waves is None:
            qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_f32(
                *common, library=library, runtime=runtime
            )
        else:
            qwen35_gdn_prefill_recurrent_compact_normalized_segments_wave32_xor_waves_f32(
                *common, waves, library=library, runtime=runtime
            )
        runtime.device_synchronize()
        dev_out = np.empty((out_elem,), dtype=np.float32)
        copy_device_to_host(host_array_ptr(dev_out), out_dev, dev_out.nbytes)
        dev_state = np.empty(state.size, dtype=np.float32)
        copy_device_to_host(host_array_ptr(dev_state), state_dev, dev_state.nbytes)
    finally:
        bufs.close()
    return dev_out, dev_state


def test_wave_count_preserves_output_and_state_bits() -> None:
    if not _hip_available():
        pytest.skip("ROCm/HIP not available")
    reference_out, reference_state = _run(None)
    assert np.isfinite(reference_out).all() and np.isfinite(reference_state).all()
    assert np.abs(reference_out).max() > 0.0
    for waves in WAVE_COUNTS:
        out, state = _run(waves)
        np.testing.assert_array_equal(out, reference_out, err_msg=f"waves={waves}")
        np.testing.assert_array_equal(state, reference_state, err_msg=f"waves={waves}")


def test_wave_count_rejects_unsupported_value() -> None:
    if not _hip_available():
        pytest.skip("ROCm/HIP not available")
    with pytest.raises(ValueError, match="waves_per_block"):
        _run(3)
