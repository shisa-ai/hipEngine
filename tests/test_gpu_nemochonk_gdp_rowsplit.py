"""GPU tests for the NemoChonk row-split GDP prefill recurrence."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _bf16_bits(values: np.ndarray) -> np.ndarray:
    from hipengine.loading.materialize import float_array_to_bf16_bits

    return np.ascontiguousarray(float_array_to_bf16_bits(np.asarray(values, dtype=np.float32)))


def _bf16_float(bits: np.ndarray) -> np.ndarray:
    from hipengine.quant.gguf import bf16_to_float32

    return bf16_to_float32(np.asarray(bits))


def _reference(
    convolved_bits: np.ndarray,
    decay_bits: np.ndarray,
    beta_bits: np.ndarray,
    a_log: np.ndarray,
    dt_bias: np.ndarray,
    state0: np.ndarray,
    *,
    v_heads: int,
    qk_dim: int,
    v_dim: int,
    householder: int,
    decay_stride: int,
    beta_stride: int,
    snapshot_tokens: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    convolved = _bf16_float(convolved_bits).astype(np.float32)
    decay_logits = _bf16_float(decay_bits).astype(np.float32)
    beta_logits = _bf16_float(beta_bits).astype(np.float32)
    tokens = convolved.shape[0]
    conv_dim = v_heads * qk_dim + v_heads * householder * (qk_dim + v_dim)
    q_base = 0
    k_base = v_heads * qk_dim
    v_base = v_heads * qk_dim + v_heads * householder * qk_dim
    out_dim = v_heads * v_dim
    state = state0.astype(np.float32).copy()
    out = np.empty((tokens, out_dim), dtype=np.float32)
    snaps = (
        np.empty((snapshot_tokens, v_heads, v_dim, qk_dim), dtype=np.float32)
        if snapshot_tokens > 0
        else None
    )
    qk_scale = np.float32(qk_dim ** -0.5)
    log_decay_base = -np.exp(a_log.astype(np.float32))
    for t in range(tokens):
        decay = np.exp(
            log_decay_base
            * np.where(
                decay_logits[t, :v_heads] + dt_bias > 20.0,
                decay_logits[t, :v_heads] + dt_bias,
                np.log1p(np.exp(np.minimum(decay_logits[t, :v_heads] + dt_bias, 20.0))),
            )
        )
        beta = 1.0 / (1.0 + np.exp(-beta_logits[t, : v_heads * householder]))
        beta = beta.reshape(v_heads, householder)
        for head in range(v_heads):
            q_raw = convolved[
                t, q_base + head * qk_dim : q_base + (head + 1) * qk_dim
            ]
            q_scale = (
                np.float32(1.0)
                / np.sqrt(np.sum(q_raw * q_raw, dtype=np.float32) + np.float32(1e-6))
                * qk_scale
            )
            q_norm = q_raw * q_scale
            s = state[head] * decay[head]
            for h in range(householder):
                k_raw = convolved[
                    t,
                    k_base + (head * householder + h) * qk_dim :
                    k_base + (head * householder + h + 1) * qk_dim,
                ]
                k_scale = np.float32(1.0) / np.sqrt(
                    np.sum(k_raw * k_raw, dtype=np.float32) + np.float32(1e-6)
                )
                k_norm = k_raw * k_scale
                memory = s @ k_norm
                value = convolved[
                    t,
                    v_base + (head * householder + h) * v_dim :
                    v_base + (head * householder + h + 1) * v_dim,
                ]
                delta = (value - memory) * beta[head, h]
                s = s + delta[:, None] * k_norm[None, :]
            core = s @ q_norm
            out[t, head * v_dim : (head + 1) * v_dim] = core
            state[head] = s
            if snaps is not None and t < snapshot_tokens:
                snaps[t, head] = s
    return out, state, snaps


@pytest.mark.parametrize(
    ("tokens", "householder", "qk_dim", "v_dim", "snapshot_tokens"),
    [
        (1, 3, 128, 64, 0),
        (5, 3, 128, 64, 3),
        (37, 3, 128, 64, 5),
        (17, 1, 128, 64, 2),
        (17, 6, 128, 64, 0),
        (33, 3, 96, 64, 0),
    ],
)
def test_gdp_prefill_rowsplit_matches_reference(
    tokens: int,
    householder: int,
    qk_dim: int,
    v_dim: int,
    snapshot_tokens: int,
) -> None:
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.loading.nemochonk import round_bf16

    rng = np.random.default_rng(20261218)
    v_heads = 2
    conv_dim = v_heads * qk_dim + v_heads * householder * (qk_dim + v_dim)
    decay_stride = v_heads
    beta_stride = v_heads * householder
    convolved_bits = _bf16_bits(rng.normal(0, 0.5, size=(tokens, conv_dim)))
    decay_bits = _bf16_bits(rng.normal(0, 0.5, size=(tokens, decay_stride)))
    beta_bits = _bf16_bits(rng.normal(0, 0.5, size=(tokens, beta_stride)))
    a_log = (rng.normal(-0.5, 0.2, size=v_heads)).astype(np.float32)
    dt_bias = (rng.normal(0, 0.2, size=v_heads)).astype(np.float32)
    state0 = rng.normal(0, 0.1, size=(v_heads, v_dim, qk_dim)).astype(np.float32)

    expected_out, expected_state, expected_snaps = _reference(
        convolved_bits,
        decay_bits,
        beta_bits,
        a_log,
        dt_bias,
        state0,
        v_heads=v_heads,
        qk_dim=qk_dim,
        v_dim=v_dim,
        householder=householder,
        decay_stride=decay_stride,
        beta_stride=beta_stride,
        snapshot_tokens=snapshot_tokens,
    )

    runtime = get_hip_runtime()
    glue = NemochonkGlue("gfx1151", runtime=runtime)
    buffers = []

    def upload(array: np.ndarray) -> int:
        buf = runtime.malloc(array.nbytes)
        buffers.append(buf)
        runtime.memcpy(buf, array.ctypes.data, array.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return buf

    out_bits = np.empty((tokens, v_heads * v_dim), dtype=np.uint16)
    state_host = state0.copy()
    snaps_host = (
        np.empty((snapshot_tokens, v_heads, v_dim, qk_dim), dtype=np.float32)
        if snapshot_tokens > 0
        else None
    )
    try:
        conv_ptr = upload(convolved_bits)
        decay_ptr = upload(decay_bits)
        beta_ptr = upload(beta_bits)
        a_ptr = upload(a_log)
        dt_ptr = upload(dt_bias)
        state_ptr = upload(state_host)
        out_ptr = runtime.malloc(out_bits.nbytes)
        buffers.append(out_ptr)
        snap_ptr = 0
        if snaps_host is not None:
            snap_ptr = runtime.malloc(snaps_host.nbytes)
            buffers.append(snap_ptr)
        glue.gdp_recurrence_prefill(
            conv_ptr,
            decay_ptr,
            beta_ptr,
            a_ptr,
            dt_ptr,
            state_ptr,
            out_ptr,
            tokens,
            v_heads,
            qk_dim,
            v_dim,
            householder,
            decay_stride,
            beta_stride,
            snap_ptr,
            snapshot_tokens,
        )
        runtime.stream_synchronize(0)
        runtime.memcpy(
            out_bits.ctypes.data, out_ptr, out_bits.nbytes, HipMemcpyKind.DEVICE_TO_HOST
        )
        runtime.memcpy(
            state_host.ctypes.data,
            state_ptr,
            state_host.nbytes,
            HipMemcpyKind.DEVICE_TO_HOST,
        )
        if snaps_host is not None:
            runtime.memcpy(
                snaps_host.ctypes.data,
                snap_ptr,
                snaps_host.nbytes,
                HipMemcpyKind.DEVICE_TO_HOST,
            )
    finally:
        for ptr in buffers:
            runtime.free(ptr)

    actual_out = _bf16_float(out_bits).astype(np.float32)
    out_scale = max(float(np.abs(expected_out).max()), 1e-6)
    assert np.isfinite(actual_out).all()
    assert float(np.abs(actual_out - round_bf16(expected_out)).max()) <= 2.0e-3 * out_scale
    state_scale = max(float(np.abs(expected_state).max()), 1e-6)
    assert float(np.abs(state_host - expected_state).max()) <= 5.0e-4 * state_scale
    if snaps_host is not None:
        snap_scale = max(float(np.abs(expected_snaps).max()), 1e-6)
        assert float(np.abs(snaps_host - expected_snaps).max()) <= 5.0e-4 * snap_scale
