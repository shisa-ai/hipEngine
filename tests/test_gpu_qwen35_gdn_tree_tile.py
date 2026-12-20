"""Operator gate for the parent-indexed GDN tree verifier t-loop kernel."""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import numpy as np
import pytest

from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.linear_attn import gdn
from hipengine.loading.materialize import float_array_to_bf16_bits
from hipengine.quant.gguf import bf16_to_float32


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _silu(x):
    return x * _sigmoid(x)


def _tree_reference(
    conv_out,
    gate,
    a,
    b,
    dt_bias,
    a_log,
    norm_weight,
    base_state,
    parent_ids,
    num_k_heads,
    num_v_heads,
    head_k_dim,
    head_v_dim,
    eps,
    grouped,
):
    """Float64 NumPy mirror of the tree recurrence and RMSNorm-gate finalize."""
    tokens = conv_out.shape[0]
    key_dim = num_k_heads * head_k_dim
    repeat = num_v_heads // num_k_heads
    state = np.zeros((tokens, num_v_heads, head_k_dim, head_v_dim), np.float64)
    acc = np.zeros((tokens, num_v_heads, head_v_dim), np.float64)
    inv_dk = 1.0 / np.sqrt(np.float64(head_k_dim))
    for t in range(tokens):
        parent = int(parent_ids[t])
        for vh in range(num_v_heads):
            kh = vh // repeat if grouped else vh % num_k_heads
            q = conv_out[t, kh * head_k_dim : (kh + 1) * head_k_dim].astype(np.float64)
            k = conv_out[
                t,
                key_dim + kh * head_k_dim : key_dim + (kh + 1) * head_k_dim,
            ].astype(np.float64)
            value = conv_out[
                t,
                2 * key_dim + vh * head_v_dim : 2 * key_dim + (vh + 1) * head_v_dim,
            ].astype(np.float64)
            q_scale = (1.0 / np.sqrt(np.sum(q * q) + 1.0e-6)) * inv_dk
            k_scale = 1.0 / np.sqrt(np.sum(k * k) + 1.0e-6)
            beta = _sigmoid(np.float64(b[t, vh]))
            decay = np.exp(
                -np.exp(np.float64(a_log[vh]))
                * _softplus(np.float64(a[t, vh]) + np.float64(dt_bias[vh]))
            )
            qn = q * q_scale
            kn = k * k_scale
            parent_state = base_state[vh] if parent < 0 else state[parent, vh]
            kv_mem = kn @ (parent_state * decay)
            delta = (value - kv_mem) * beta
            new_state = parent_state * decay + np.outer(kn, delta)
            state[t, vh] = new_state
            acc[t, vh] = qn @ new_state
    out = np.zeros((tokens, num_v_heads * head_v_dim), np.float64)
    for t in range(tokens):
        for vh in range(num_v_heads):
            row = acc[t, vh]
            rms = 1.0 / np.sqrt(np.mean(row * row) + eps)
            gate_row = gate[t, vh * head_v_dim : (vh + 1) * head_v_dim].astype(np.float64)
            out[t, vh * head_v_dim : (vh + 1) * head_v_dim] = (
                row * rms * norm_weight.astype(np.float64) * _silu(gate_row)
            )
    return out, state.reshape(tokens, -1), acc.reshape(tokens, -1)


@pytest.fixture(scope="module")
def runtime():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        pytest.skip("HIP runtime unavailable")
    from hipengine.core.hip import get_hip_runtime

    return get_hip_runtime()


@pytest.fixture(scope="module", params=[False, True], ids=["interleaved", "grouped"])
def grouped(request):
    return request.param


@pytest.fixture(scope="module")
def library(runtime, hip_test_target_arch, grouped):
    from hipengine.kernels.backends import hip_target_arch_environment

    version_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    version = Path(version_file).read_text() if version_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        build = (
            gdn.build_qwen35_linear_attn_gdn_grouped_heads
            if grouped
            else gdn.build_qwen35_linear_attn_gdn
        )
        return build(load=True, compiler_version=version)


_CASES = (
    # rows, hk, hv, dk, dv, parents, seed
    (1, 1, 1, 64, 4, (-1,), 10),
    (5, 2, 4, 64, 8, (-1, 0, 0, 1, 3), 11),
    (6, 2, 4, 192, 16, (-1, 0, 1, 1, 3, 4), 12),
    (4, 1, 2, 256, 4, (-1, -1, 0, 2), 13),
    (8, 16, 32, 128, 128, (-1, 0, 1, 2, -1, 4, 4, 6), 14),
    (33, 2, 4, 128, 8, (-1, *range(32)), 15),
    (4096, 1, 1, 64, 4, (-1, *range(4095)), 16),
)


@pytest.mark.parametrize("scalar", ["fp16", "bf16"])
@pytest.mark.parametrize("rows,hk,hv,dk,dv,parent_ids,seed", _CASES)
def test_tree_tloop_matches_float64_reference(
    runtime, library, grouped, scalar, rows, hk, hv, dk, dv, parent_ids, seed
):
    rng = np.random.default_rng(seed + rows + dk + dv)
    conv_stride = 2 * hk * dk + hv * dv
    conv = (rng.standard_normal((rows, conv_stride)) * 0.3).astype(np.float32)
    lowp = [
        (rng.standard_normal(shape) * 0.3).astype(np.float32)
        for shape in ((rows, hv * dv), (rows, hv), (rows, hv))
    ]
    if scalar == "bf16":
        packed = [float_array_to_bf16_bits(array) for array in lowp]
        rounded = [bf16_to_float32(array) for array in packed]
    else:
        packed = [array.astype(np.float16) for array in lowp]
        rounded = packed
    bias = (rng.standard_normal(hv) * 0.1).astype(np.float32)
    alog = (rng.standard_normal(hv) * 0.1).astype(np.float32)
    norm = (1.0 + rng.standard_normal(dv) * 0.1).astype(np.float32)
    base = (rng.standard_normal((hv, dk, dv)) * 0.1).astype(np.float32)
    parents = np.asarray(parent_ids, dtype=np.int64)
    eps = 1.0e-6
    ref_out, ref_state, ref_acc = _tree_reference(
        conv, *rounded, bias, alog, norm, base, parents, hk, hv, dk, dv, eps, grouped
    )
    arrays = [
        conv,
        *packed,
        bias,
        alog,
        norm,
        base,
        np.full((rows, hv * dk * dv), np.nan, np.float32),
        parents,
        np.full((rows, hv * dv), np.nan, np.float32),
        np.full((rows, hv * dv), np.nan, np.float32),
    ]
    buffers = []
    stream = runtime.stream_create()
    try:
        for array in arrays:
            contiguous = np.ascontiguousarray(array)
            buf = malloc(contiguous.nbytes, runtime=runtime)
            buffers.append(buf)
            copy_host_to_device(buf, host_array_ptr(contiguous), contiguous.nbytes, runtime=runtime)
        fn = getattr(gdn, f"qwen35_gdn_tree_recurrent_rmsnorm_gate_lowp_tloop_{scalar}")
        fn(
            *(buf.ptr for buf in buffers),
            eps,
            rows,
            hk,
            hv,
            dk,
            dv,
            stream=stream,
            library=library,
            runtime=runtime,
        )
        runtime.stream_synchronize(stream)
        state = np.empty((rows, hv * dk * dv), np.float32)
        acc = np.empty((rows, hv * dv), np.float32)
        out = np.empty((rows, hv * dv), np.float32)
        for array, buf in zip((state, acc, out), (buffers[-4], buffers[-2], buffers[-1])):
            copy_device_to_host(host_array_ptr(array), buf, array.nbytes, runtime=runtime)
        assert np.isfinite(state).all() and np.isfinite(acc).all() and np.isfinite(out).all()
        for name, actual, expected, bound in (
            ("state", state, ref_state, 1e-5),
            ("acc", acc, ref_acc, 1e-5),
            ("out", out, ref_out, 2e-3),
        ):
            diff = actual.astype(np.float64) - expected
            rel_l2 = float(np.linalg.norm(diff) / max(np.linalg.norm(expected), 1e-30))
            assert rel_l2 <= bound, f"{name} relative L2 {rel_l2:.3e} exceeds {bound:.1e}"
        np.testing.assert_allclose(state, ref_state, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(acc, ref_acc, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(out, ref_out, atol=3e-5, rtol=2e-4)
    finally:
        runtime.stream_synchronize(stream)
        for buf in reversed(buffers):
            free(buf, runtime=runtime)
        runtime.stream_destroy(stream)
