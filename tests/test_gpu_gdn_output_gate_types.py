from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import (
    copy_device_to_host,
    copy_host_to_device,
    free,
    host_array_ptr,
    malloc,
)
from hipengine.kernels.cpu_reference.gdn_gate import gdn_gated_rmsnorm


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def _upload(array: np.ndarray, runtime, allocations):
    host = np.ascontiguousarray(array)
    device = malloc(host.nbytes, runtime=runtime)
    allocations.append(device)
    copy_host_to_device(device, host_array_ptr(host), runtime=runtime)
    return device


def _alloc(shape, dtype, runtime, allocations):
    device = malloc(int(np.prod(shape)) * np.dtype(dtype).itemsize, runtime=runtime)
    allocations.append(device)
    return device


def _download(device, shape, dtype, runtime):
    host = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(host), device, runtime=runtime)
    return host


def _bf16_round(values: np.ndarray) -> np.ndarray:
    f32 = np.asarray(values, dtype=np.float32, order="C")
    u32 = f32.view(np.uint32).copy()
    lsb = (u32 >> 16) & 1
    rounded = ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)
    return (rounded.astype(np.uint32) << 16).view(np.float32).reshape(f32.shape)


def _bf16_u16(values: np.ndarray) -> np.ndarray:
    f32 = np.asarray(values, dtype=np.float32, order="C")
    u32 = f32.view(np.uint32).copy()
    lsb = (u32 >> 16) & 1
    return ((u32 + 0x7FFF + lsb) >> 16).astype(np.uint16)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_qwen35_gdn_output_gate_both_activations_match_cpu_reference() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1100.linear_attn.gdn import (
        build_qwen35_linear_attn_gdn,
        qwen35_gdn_prefill_rmsnorm_gate_bf16,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(20261221)
    tokens, v_heads, head_dim = 5, 4, 16
    recurrent = rng.normal(0.0, 0.7, size=(tokens, v_heads, head_dim)).astype(np.float32)
    gate = rng.normal(0.0, 1.2, size=(tokens, v_heads, head_dim)).astype(np.float32)
    norm = rng.normal(1.0, 0.1, size=(head_dim,)).astype(np.float32)
    gate_u16 = _bf16_u16(gate)
    gate_f32 = (gate_u16.astype(np.uint32) << 16).view(np.float32).reshape(gate.shape)
    libraries = {
        "silu": build_qwen35_linear_attn_gdn(load=True, output_gate_type="silu"),
        "sigmoid": build_qwen35_linear_attn_gdn(load=True, output_gate_type="sigmoid"),
    }
    outputs = {}
    allocations = []
    try:
        d_recurrent = _upload(recurrent, runtime, allocations)
        d_gate = _upload(gate_u16, runtime, allocations)
        d_norm = _upload(norm, runtime, allocations)
        for kind, library in libraries.items():
            d_out = _alloc((tokens, v_heads, head_dim), np.uint16, runtime, allocations)
            qwen35_gdn_prefill_rmsnorm_gate_bf16(
                d_recurrent.ptr,
                d_gate.ptr,
                d_norm.ptr,
                d_out.ptr,
                1e-6,
                tokens,
                v_heads,
                head_dim,
                library=library,
                runtime=runtime,
            )
            runtime.device_synchronize()
            u16 = _download(d_out, (tokens, v_heads, head_dim), np.uint16, runtime)
            outputs[kind] = (u16.astype(np.uint32) << 16).view(np.float32).reshape(gate.shape)
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)

    for kind, actual in outputs.items():
        expected = _bf16_round(
            gdn_gated_rmsnorm(
                recurrent,
                norm,
                gate_f32,
                output_gate_type=kind,
                eps=1e-6,
            )
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-2, atol=2e-2)
    assert not np.allclose(outputs["silu"], outputs["sigmoid"])


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_qwen4_exp_gdn_output_gate_both_activations_match_cpu_reference() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1100.linear_attn.qwen4_exp_gdn import (
        build_qwen4_exp_gdn,
        qwen4_exp_gdn_prefill_sigmoid_gate_f32,
    )

    runtime = get_hip_runtime()
    rng = np.random.default_rng(20261222)
    tokens, v_heads, head_dim = 4, 6, 32
    core = rng.normal(0.0, 0.7, size=(tokens, v_heads, head_dim)).astype(np.float32)
    gate = rng.normal(0.0, 1.2, size=(tokens, v_heads, head_dim)).astype(np.float32)
    norm = rng.normal(1.0, 0.1, size=(head_dim,)).astype(np.float32)
    libraries = {
        "sigmoid": build_qwen4_exp_gdn(load=True, output_gate_type="sigmoid"),
        "silu": build_qwen4_exp_gdn(load=True, output_gate_type="silu"),
    }
    outputs = {}
    allocations = []
    try:
        d_gate = _upload(gate, runtime, allocations)
        d_norm = _upload(norm, runtime, allocations)
        for kind, library in libraries.items():
            d_core = _upload(core, runtime, allocations)
            qwen4_exp_gdn_prefill_sigmoid_gate_f32(
                d_core.ptr,
                d_gate.ptr,
                d_norm.ptr,
                tokens,
                v_heads,
                head_dim,
                library=library,
                runtime=runtime,
            )
            runtime.device_synchronize()
            outputs[kind] = _download(
                d_core, (tokens, v_heads, head_dim), np.float32, runtime
            )
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)

    for kind, actual in outputs.items():
        expected = gdn_gated_rmsnorm(
            core, norm, gate, output_gate_type=kind, eps=1e-6
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    assert not np.allclose(outputs["silu"], outputs["sigmoid"])


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("output_gate_type", ["sigmoid", "silu"])
def test_qwen4_exp_token_mixer_honors_configured_gate_type(
    output_gate_type: str,
) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.cpu_reference import gdn_prefill_recurrent_segments
    from hipengine.runtime.qwen4_exp_runner import (
        Qwen4ExpGDNScratch,
        run_qwen4_exp_gdn_token_mixer,
    )
    from tests.test_gpu_qwen4_exp_runner_gr import _dense_f32_weight

    runtime = get_hip_runtime()
    rng = np.random.default_rng(20261223)
    hidden, k_heads, v_heads, head_dim, kernel_size = 8, 2, 4, 4, 4
    qkv_width = 2 * k_heads * head_dim + v_heads * head_dim
    core_width = v_heads * head_dim
    mixed = rng.normal(0.0, 0.1, size=(1, hidden)).astype(np.float32)
    arrays = {
        "attn_qkv": rng.normal(0.0, 0.15, size=(qkv_width, hidden)).astype(np.float32),
        "attn_gate": rng.normal(0.0, 0.15, size=(core_width, hidden)).astype(np.float32),
        "ssm_alpha": rng.normal(0.0, 0.15, size=(v_heads, hidden)).astype(np.float32),
        "ssm_beta": rng.normal(0.0, 0.15, size=(v_heads, hidden)).astype(np.float32),
        "ssm_out": rng.normal(0.0, 0.15, size=(hidden, core_width)).astype(np.float32),
    }
    conv_weight = rng.normal(0.0, 0.1, size=(qkv_width, kernel_size)).astype(np.float32)
    dt_bias = rng.normal(-1.0, 0.1, size=v_heads).astype(np.float32)
    a = -np.exp(rng.normal(-0.5, 0.1, size=v_heads)).astype(np.float32)
    norm = rng.normal(1.0, 0.05, size=head_dim).astype(np.float32)
    conv_state = rng.normal(0.0, 0.05, size=(qkv_width, kernel_size)).astype(np.float32)
    matrix_state = rng.normal(
        0.0, 0.01, size=(v_heads, head_dim, head_dim)
    ).astype(np.float32)

    qkv = mixed @ arrays["attn_qkv"].T
    gate = (mixed @ arrays["attn_gate"].T).reshape(v_heads, head_dim)
    alpha = (mixed @ arrays["ssm_alpha"].T).reshape(v_heads)
    beta_logits = (mixed @ arrays["ssm_beta"].T).reshape(v_heads)
    shifted = np.concatenate((conv_state[:, 1:], qkv.T), axis=1)
    conv_raw = np.sum(shifted * conv_weight, axis=1, dtype=np.float32)
    conv = conv_raw / (1.0 + np.exp(-conv_raw))
    q_raw = conv[: k_heads * head_dim].reshape(k_heads, head_dim)
    k_raw = conv[k_heads * head_dim : 2 * k_heads * head_dim].reshape(k_heads, head_dim)
    value = conv[2 * k_heads * head_dim :].reshape(v_heads, head_dim)
    mapping = np.arange(v_heads) % k_heads
    query = q_raw[mapping]
    key = k_raw[mapping]
    query /= np.sqrt(np.sum(query * query, axis=-1, keepdims=True) + np.float32(1e-6))
    query /= np.sqrt(np.float32(head_dim))
    key /= np.sqrt(np.sum(key * key, axis=-1, keepdims=True) + np.float32(1e-6))
    beta = 1.0 / (1.0 + np.exp(-beta_logits))
    decay = np.exp(a * np.log1p(np.exp(alpha + dt_bias)))
    core, next_matrix = gdn_prefill_recurrent_segments(
        query[None], key[None], value[None], beta[None], decay[None],
        matrix_state[None], [0, 1], [0],
    )
    gated = gdn_gated_rmsnorm(
        core, norm, gate[None], output_gate_type=output_gate_type
    )[0].reshape(1, core_width)
    expected = gated @ arrays["ssm_out"].T

    allocations = []
    scratch = None
    try:
        d_mixed = _upload(mixed, runtime, allocations)
        weights = {
            name: _dense_f32_weight(name, array, runtime, allocations)
            for name, array in arrays.items()
        }
        d_conv_weight = _upload(conv_weight, runtime, allocations)
        d_dt = _upload(dt_bias, runtime, allocations)
        d_a = _upload(a, runtime, allocations)
        d_norm = _upload(norm, runtime, allocations)
        d_conv_state = _upload(conv_state, runtime, allocations)
        d_matrix = _upload(matrix_state, runtime, allocations)
        scratch = Qwen4ExpGDNScratch.allocate(
            rows=1,
            qkv_width=qkv_width,
            core_width=core_width,
            scalar_width=v_heads,
            hidden=hidden,
            runtime=runtime,
        )
        output = run_qwen4_exp_gdn_token_mixer(
            d_mixed.ptr,
            weights,
            conv_weight_ptr=d_conv_weight.ptr,
            dt_bias_ptr=d_dt.ptr,
            a_ptr=d_a.ptr,
            norm_weight_ptr=d_norm.ptr,
            conv_state_ptr=d_conv_state.ptr,
            recurrent_state_ptr=d_matrix.ptr,
            scratch=scratch,
            rows=1,
            hidden=hidden,
            num_k_heads=k_heads,
            num_v_heads=v_heads,
            head_dim=head_dim,
            conv_kernel=kernel_size,
            runtime=runtime,
            output_gate_type=output_gate_type,
        )
        runtime.device_synchronize()
        actual = _download(output, expected.shape, np.float32, runtime)
    finally:
        if scratch is not None:
            scratch.close()
        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)
    np.testing.assert_allclose(actual, expected, rtol=8e-5, atol=8e-5)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_evie_gdn_output_gate_both_activations_match_cpu_reference() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.kernels.hip_gfx1100.evie.evie_ops import build_evie_ops

    runtime = get_hip_runtime()
    rng = np.random.default_rng(20261224)
    rows, head_dim = 6, 32
    x = rng.normal(0.0, 0.7, size=(rows, head_dim)).astype(np.float32)
    z = rng.normal(0.0, 1.2, size=(rows, head_dim)).astype(np.float32)
    w = rng.normal(1.0, 0.1, size=(head_dim,)).astype(np.float32)
    outputs = {}
    allocations = []
    try:
        d_x = _upload(x, runtime, allocations)
        d_z = _upload(z, runtime, allocations)
        d_w = _upload(w, runtime, allocations)
        for kind in ("silu", "sigmoid"):
            library = build_evie_ops(load=True, output_gate_type=kind)
            d_out = _alloc((rows, head_dim), np.float32, runtime, allocations)
            fn = library.hipengine_evie_gdn_rmsnorm_gate_f32
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            fn.restype = ctypes.c_int
            err = fn(
                ctypes.c_void_p(d_x.ptr),
                ctypes.c_void_p(d_z.ptr),
                ctypes.c_void_p(d_w.ptr),
                ctypes.c_void_p(d_out.ptr),
                ctypes.c_int64(rows),
                ctypes.c_int64(head_dim),
                ctypes.c_float(1e-6),
                ctypes.c_void_p(0),
            )
            assert err == 0
            runtime.device_synchronize()
            outputs[kind] = _download(d_out, (rows, head_dim), np.float32, runtime)
    finally:
        for allocation in reversed(allocations):
            free(allocation, runtime=runtime)

    for kind, actual in outputs.items():
        expected = gdn_gated_rmsnorm(
            x, w, z, output_gate_type=kind, eps=1e-6
        )
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
    assert not np.allclose(outputs["silu"], outputs["sigmoid"])
