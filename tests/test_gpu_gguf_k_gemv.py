from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.kernels.cpu_reference import gguf_q5_k_gemv, gguf_q6_k_gemv, gguf_q8_0_gemv
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    build_gguf_k_gemv,
    gguf_q5_k_gemv_bf16_bf16_out,
    gguf_q5_k_gemv_bf16_f32_out,
    gguf_q5_k_gemv_f32_f32_out,
    gguf_q5_k_gemv_fp16_f32_out,
    gguf_q6_k_gemv_bf16_bf16_out,
    gguf_q6_k_gemv_bf16_f32_out,
    gguf_q6_k_gemv_f32_f32_out,
    gguf_q6_k_gemv_fp16_f32_out,
    gguf_q8_0_gemv_bf16_bf16_out,
    gguf_q8_0_gemv_bf16_f32_out,
    gguf_q8_0_dual_gemv_f32_f32_out,
    gguf_q8_0_pack8_gemv_f32_f32_out,
    gguf_q8_0_gemv_f32_f32_out,
    gguf_q8_0_gemv_fp16_f32_out,
    gguf_q8_0_gemv_rowbatch32_f32_f32_out,
    gguf_q8_0_gemv_coltile4_rowbatch8_f32_f32_out,
    gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out,
    gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32,
    gguf_q8_0_gemv_coltile8_rowbatch8_f32_f32_out,
    gguf_q8_0_gemv_coltile16_rowbatch2_f32_f32_out,
    gguf_q8_0_gemv_coltile16_rowbatch4_f32_f32_out,
    gguf_q8_0_gemv_coltile32_rowbatch1_f32_f32_out,
    plan_gguf_k_gemv_build,
)
from hipengine.kernels.registry import KernelKey, is_registered, resolve
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

QK_K = 256
Q8_0_BLOCK_BYTES = 34
Q5_K_BLOCK_BYTES = 176
Q6_K_BLOCK_BYTES = 210


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


def make_q8_0_weight(out_features: int, in_features: int) -> np.ndarray:
    if in_features % 32:
        raise ValueError("in_features must be a multiple of 32")
    blocks_per_row = in_features // 32
    data = np.empty((out_features, blocks_per_row * Q8_0_BLOCK_BYTES), dtype=np.uint8)
    for out_idx in range(out_features):
        for block_idx in range(blocks_per_row):
            start = block_idx * Q8_0_BLOCK_BYTES
            data[out_idx, start : start + Q8_0_BLOCK_BYTES] = _make_q8_0_block(
                out_idx, block_idx
            )
    return data


def make_q5_k_weight(out_features: int, in_features: int) -> np.ndarray:
    if in_features % QK_K:
        raise ValueError("in_features must be a multiple of 256")
    blocks_per_row = in_features // QK_K
    data = np.empty((out_features, blocks_per_row * Q5_K_BLOCK_BYTES), dtype=np.uint8)
    for out_idx in range(out_features):
        for block_idx in range(blocks_per_row):
            start = block_idx * Q5_K_BLOCK_BYTES
            data[out_idx, start : start + Q5_K_BLOCK_BYTES] = _make_q5_k_block(
                out_idx, block_idx
            )
    return data


def make_q6_k_weight(out_features: int, in_features: int) -> np.ndarray:
    if in_features % QK_K:
        raise ValueError("in_features must be a multiple of 256")
    blocks_per_row = in_features // QK_K
    data = np.empty((out_features, blocks_per_row * Q6_K_BLOCK_BYTES), dtype=np.uint8)
    for out_idx in range(out_features):
        for block_idx in range(blocks_per_row):
            start = block_idx * Q6_K_BLOCK_BYTES
            data[out_idx, start : start + Q6_K_BLOCK_BYTES] = _make_q6_k_block(
                out_idx, block_idx
            )
    return data


def _make_q8_0_block(out_idx: int, block_idx: int) -> np.ndarray:
    d = np.float16(0.03125 * (1 + (out_idx % 5)))
    q = ((np.arange(32, dtype=np.int32) + out_idx * 7 + block_idx * 3) % 31 - 15).astype(
        np.int8
    )
    return np.concatenate([np.asarray([d], dtype=np.float16).view(np.uint8), q.view(np.uint8)])


def _make_q5_k_block(out_idx: int, block_idx: int) -> np.ndarray:
    d = np.float16(0.015625 * (1 + (out_idx % 5)))
    dmin = np.float16(0.0078125 * (1 + (block_idx % 3)))
    scales = ((np.arange(8, dtype=np.int32) * 3 + out_idx + block_idx) % 63 + 1).astype(
        np.uint8
    )
    mins = ((np.arange(8, dtype=np.int32) * 5 + 2 * out_idx + block_idx) % 17).astype(
        np.uint8
    )
    q = ((np.arange(QK_K, dtype=np.uint16) + out_idx * 7 + block_idx * 11) % 32).astype(
        np.uint8
    )
    q_groups = q.reshape(8, 32)
    qh = np.zeros(32, dtype=np.uint8)
    for subblock in range(8):
        qh |= ((q_groups[subblock] >> np.uint8(4)) & np.uint8(1)) << np.uint8(subblock)
    low = q_groups & np.uint8(0x0F)
    qs = np.empty(128, dtype=np.uint8)
    for pair in range(4):
        qs[pair * 32 : (pair + 1) * 32] = low[2 * pair] | (low[2 * pair + 1] << 4)
    return np.concatenate(
        [
            np.asarray([d], dtype=np.float16).view(np.uint8),
            np.asarray([dmin], dtype=np.float16).view(np.uint8),
            _pack_q4_k_scales(scales, mins),
            qh,
            qs,
        ]
    )


def _make_q6_k_block(out_idx: int, block_idx: int) -> np.ndarray:
    d = np.float16(0.0107421875 * (1 + (out_idx % 3)))
    scales = ((np.arange(16, dtype=np.int32) * 3 + out_idx - block_idx) % 31 - 15).astype(
        np.int8
    )
    q_signed = ((np.arange(QK_K, dtype=np.int32) + out_idx * 5 + block_idx * 9) % 64 - 32)
    q = (q_signed + 32).astype(np.uint8)
    ql = np.zeros(128, dtype=np.uint8)
    qh = np.zeros(64, dtype=np.uint8)
    for k, value in enumerate(q):
        group32 = k >> 5
        lane = k & 31
        base64 = 64 if group32 >= 4 else 0
        ql_group = group32 & 1
        ql_idx = base64 + ql_group * 32 + lane
        if (group32 & 2) == 0:
            ql[ql_idx] |= value & np.uint8(0x0F)
        else:
            ql[ql_idx] |= (value & np.uint8(0x0F)) << np.uint8(4)
        qh_idx = (32 if group32 >= 4 else 0) + lane
        qh[qh_idx] |= ((value >> np.uint8(4)) & np.uint8(0x03)) << np.uint8(
            2 * (group32 & 3)
        )
    return np.concatenate(
        [ql, qh, scales.view(np.uint8), np.asarray([d], dtype=np.float16).view(np.uint8)]
    )


def _pack_q4_k_scales(scales: np.ndarray, mins: np.ndarray) -> np.ndarray:
    scales = np.asarray(scales, dtype=np.uint8)
    mins = np.asarray(mins, dtype=np.uint8)
    out = np.zeros(12, dtype=np.uint8)
    out[:4] = (scales[:4] & 0x3F) | ((scales[4:] & 0x30) << 2)
    out[4:8] = (mins[:4] & 0x3F) | ((mins[4:] & 0x30) << 2)
    out[8:12] = (scales[4:] & 0x0F) | ((mins[4:] & 0x0F) << 4)
    return out


@pytest.mark.parametrize(
    ("name", "qtype", "make_weight", "reference", "in_features"),
    [
        ("Q8_0", GGMLQuantizationType.Q8_0, make_q8_0_weight, gguf_q8_0_gemv, 64),
        ("Q5_K", GGMLQuantizationType.Q5_K, make_q5_k_weight, gguf_q5_k_gemv, 512),
        ("Q6_K", GGMLQuantizationType.Q6_K, make_q6_k_weight, gguf_q6_k_gemv, 512),
    ],
)
def test_cpu_reference_gguf_k_gemv_matches_dequantized_matmul(
    name: str,
    qtype: GGMLQuantizationType,
    make_weight,
    reference,
    in_features: int,
) -> None:
    x = (np.arange(2 * in_features, dtype=np.float32).reshape(2, in_features) % 13 - 6) / 8.0
    qweight = make_weight(out_features=5, in_features=in_features)

    out = reference(x, qweight)
    weight = dequantize_gguf_data(qweight, qtype)
    expected = np.matmul(x, weight.T).astype(np.float32)

    assert out.dtype == np.float32, name
    assert out.shape == (2, 5), name
    np.testing.assert_allclose(out, expected, rtol=0.0, atol=1e-5)


def test_gguf_k_gemv_registry_and_build_plan() -> None:
    expected = {
        "gguf_q8_0": (
            gguf_q8_0_gemv_f32_f32_out,
            gguf_q8_0_gemv_fp16_f32_out,
            gguf_q8_0_gemv_bf16_f32_out,
            gguf_q8_0_gemv_bf16_bf16_out,
            gguf_q8_0_gemv,
        ),
        "gguf_q5_k": (
            gguf_q5_k_gemv_f32_f32_out,
            gguf_q5_k_gemv_fp16_f32_out,
            gguf_q5_k_gemv_bf16_f32_out,
            gguf_q5_k_gemv_bf16_bf16_out,
            gguf_q5_k_gemv,
        ),
        "gguf_q6_k": (
            gguf_q6_k_gemv_f32_f32_out,
            gguf_q6_k_gemv_fp16_f32_out,
            gguf_q6_k_gemv_bf16_f32_out,
            gguf_q6_k_gemv_bf16_bf16_out,
            gguf_q6_k_gemv,
        ),
    }
    for quant, (f32_fn, fp16_fn, bf16_fn, bf16_out_fn, cpu_fn) in expected.items():
        assert resolve(
            backend="hip_gfx1100", layer="linear", quant=quant, variant="gemv_f32_f32_out"
        ) is f32_fn
        assert resolve(
            backend="hip_gfx1100", layer="linear", quant=quant, variant="gemv_fp16_f32_out"
        ) is fp16_fn
        assert resolve(
            backend="hip_gfx1100", layer="linear", quant=quant, variant="gemv_bf16_f32_out"
        ) is bf16_fn
        assert resolve(
            backend="hip_gfx1100", layer="linear", quant=quant, variant="gemv_bf16_bf16_out"
        ) is bf16_out_fn
        assert resolve(
            backend="cpu_reference", layer="linear", quant=quant, variant="gemv_f32_f32_out"
        ) is cpu_fn

    artifact = plan_gguf_k_gemv_build(compiler_version="test-compiler")
    assert artifact.output_path.name == "gguf_k_gemv.so"
    assert "gguf_k_gemv" in str(artifact.output_path)
    assert any(path.name == "gguf_k_gemv.hip" for path in artifact.sources)

    dry_run = build_gguf_k_gemv(dry_run=True, compiler_version="test-compiler")
    assert dry_run.output_path == artifact.output_path


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("in_features,out_features", [(256, 8), (2048, 264)])
def test_q6_k_vocab_pack8_matches_scalar_f32(in_features, out_features):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc,
    )

    key = KernelKey("hip_gfx1100", "linear", "gguf_q6_k", "vocab_pack8_gemv_f32_f32_out")
    assert is_registered(key)
    candidate = resolve(backend=key.backend, layer=key.layer, quant=key.quant, variant=key.variant)
    rng = np.random.default_rng(714)
    x = rng.normal(size=(1, in_features)).astype(np.float32)
    weight = make_q6_k_weight(out_features, in_features)
    host = np.empty((2, out_features), dtype=np.float32)
    rt = get_hip_runtime()
    buffers = []
    try:
        for size in (x.nbytes, weight.nbytes, host[0].nbytes):
            buffers.append(malloc(size, runtime=rt))
        dx, dw, dy = buffers
        copy_host_array_to_device(dx, x, runtime=rt)
        copy_host_array_to_device(dw, weight, runtime=rt)
        for fn, dst in zip((gguf_q6_k_gemv_f32_f32_out, candidate), host, strict=True):
            fn(dx.ptr, dw.ptr, dy.ptr, 1, in_features, out_features, runtime=rt)
            copy_device_to_host(host_array_ptr(dst), dy, runtime=rt)
    finally:
        for b in reversed(buffers):
            free(b, runtime=rt)
    np.testing.assert_array_equal(host[0].view(np.uint32), host[1].view(np.uint32))
    # The CPU reference accumulates in a different order; the GPU parent
    # above is the bitwise oracle, including for near-zero dot products.
    np.testing.assert_allclose(host[1:2], gguf_q6_k_gemv(x, weight), rtol=1e-5, atol=1e-4)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('rows', [1, 2, 3, 4])
def test_q8_gdn_verify_inputs_match_chain_and_float64(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import dense_gemv_out_f32
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q8_0_gemv_rowtile_f32_f32_out, gguf_q8_0_pack8_gemv_f32_f32_out,
        qwen4_exp_gdn_verify_inputs,
    )

    rng = np.random.default_rng(732 + rows)
    k = 2048
    x = rng.normal(0, 0.05, (rows, k)).astype(np.float32)
    widths = (8192, 4096, 32, 32)
    weights = []
    for n in widths[:2]:
        blocks = rng.integers(0, 256, (n, k // 32, 34), dtype=np.uint8)
        blocks[:, :, :2] = rng.uniform(0.001, 0.03, (n, k // 32, 1)).astype(np.float16).view(np.uint8)
        weights.append(blocks.reshape(n, -1))
    weights.extend(rng.normal(size=(n, k)).astype(np.float32) for n in widths[2:])
    rt = get_hip_runtime()
    stream = rt.stream_create()
    buffers = []
    outputs = [np.empty((2, rows, n), dtype=np.float32) for n in widths]
    try:
        for a in (x, *weights):
            buffers.append(malloc(a.nbytes, runtime=rt))
            copy_host_array_to_device(buffers[-1], a, runtime=rt)
        for a in outputs:
            buffers.append(malloc(a[0].nbytes, runtime=rt))
        dx, qkv, gate, alpha, beta, *dst = buffers
        for i, n in enumerate(widths):
            q8 = gguf_q8_0_pack8_gemv_f32_f32_out if rows == 1 else gguf_q8_0_gemv_rowtile_f32_f32_out
            launch = q8 if i < 2 else dense_gemv_out_f32
            launch(dx.ptr, buffers[i + 1].ptr, dst[i].ptr, rows, k, n,
                   threads=128 if i < 2 else 256, stream=stream, runtime=rt)
        rt.stream_synchronize(stream)
        for host, buf in zip(outputs, dst, strict=True):
            copy_device_to_host(host_array_ptr(host[0]), buf, runtime=rt)
            rt.memset(buf.ptr, 0, host[0].nbytes)
        rt.device_synchronize()  # `stream` does not wait for the fills
        qwen4_exp_gdn_verify_inputs(
            dx.ptr, qkv.ptr, gate.ptr, dst[0].ptr, dst[1].ptr, alpha.ptr, beta.ptr,
            dst[2].ptr, dst[3].ptr, rows, stream=stream, runtime=rt)
        rt.stream_synchronize(stream)
        for host, buf in zip(outputs, dst, strict=True):
            copy_device_to_host(host_array_ptr(host[1]), buf, runtime=rt)
    finally:
        rt.stream_destroy(stream)
        for buf in reversed(buffers):
            free(buf, runtime=rt)
    for (original, fused), weight in zip(outputs, weights, strict=True):
        np.testing.assert_array_equal(original.view(np.uint32), fused.view(np.uint32))
        if weight.dtype == np.uint8:
            weight = dequantize_gguf_data(weight, GGMLQuantizationType.Q8_0)
        reference = x.astype(np.float64) @ weight.astype(np.float64).T
        assert np.linalg.norm(fused - reference) <= 1e-5 * np.linalg.norm(reference)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('rows', range(2, 9))
def test_q8_shared_down_combine_matches_chain(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host, copy_host_array_to_device, free, host_array_ptr,
        malloc,
    )
    from hipengine.kernels.hip_gfx1100.fused.paro_combine import (
        weighted_lanes_gated_bf16,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q8_0_gemv_rowtile_f32_f32_out, qwen4_exp_shared_down_combine,
    )

    rng = np.random.default_rng(751 + rows)
    k, n, compact = 512, 2048, rows * 8
    x = rng.normal(0, 0.05, (rows, k)).astype(np.float32)
    blocks = rng.integers(0, 256, (n, k // 32, 34), dtype=np.uint8)
    blocks[:, :, :2] = rng.uniform(
        0.001, 0.03, (n, k // 32, 1)).astype(np.float16).view(np.uint8)
    weight = blocks.reshape(n, -1)
    routed_f32 = rng.normal(0, 0.1, (compact, n)).astype(np.float32)
    # BF16 values via high 16 bits of an F32 bit pattern, finite and small.
    routed = (routed_f32.view(np.uint32) >> 16).astype(np.uint16)
    routing = rng.uniform(0.01, 0.2, compact).astype(np.float32)
    sorted_lanes = rng.permutation(compact).astype(np.int64)
    gate_logits = rng.normal(0, 0.5, rows).astype(np.float32)
    rt = get_hip_runtime()
    stream = rt.stream_create()
    buffers = []
    shared_outs = [np.empty((rows, n), dtype=np.float32) for _ in range(2)]
    outputs = [np.empty((rows, n), dtype=np.uint16) for _ in range(2)]
    try:
        for a in (x, weight, routed, routing, sorted_lanes, gate_logits):
            buffers.append(malloc(a.nbytes, runtime=rt))
            copy_host_array_to_device(buffers[-1], a, runtime=rt)
        dx, dw, drouted, drouting, dlanes, dgate = buffers
        dshared = [malloc(shared_outs[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dshared)
        dout = [malloc(outputs[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dout)
        gguf_q8_0_gemv_rowtile_f32_f32_out(
            dx.ptr, dw.ptr, dshared[0].ptr, rows, k, n, threads=128,
            stream=stream, runtime=rt)
        weighted_lanes_gated_bf16(
            drouted.ptr, drouting.ptr, dlanes.ptr, dshared[0].ptr, dgate.ptr,
            dout[0].ptr, rows, n, stream=stream, runtime=rt)
        qwen4_exp_shared_down_combine(
            dx.ptr, dw.ptr, drouted.ptr, drouting.ptr, dlanes.ptr, dgate.ptr,
            dout[1].ptr, rows, stream=stream, runtime=rt)
        rt.stream_synchronize(stream)
        for host, buf in zip(outputs, dout, strict=True):
            copy_device_to_host(host_array_ptr(host), buf, runtime=rt)
    finally:
        rt.stream_destroy(stream)
        for buf in reversed(buffers):
            free(buf, runtime=rt)
    np.testing.assert_array_equal(outputs[0], outputs[1])


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('rows', [2, 3, 4])
def test_q8_gdn_verify_inputs_conv_matches_chain(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host, copy_host_array_to_device, free, host_array_ptr,
        malloc,
    )
    from hipengine.kernels.hip_gfx1100.linear_attn.conv import (
        qwen4_exp_linear_attn_conv_prefill_exact_f32,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        qwen4_exp_gdn_verify_inputs, qwen4_exp_gdn_verify_inputs_conv,
    )

    rng = np.random.default_rng(741 + rows)
    k, channels = 2048, 8192
    x = rng.normal(0, 0.05, (rows, k)).astype(np.float32)
    weights = []
    for n in (8192, 4096):
        blocks = rng.integers(0, 256, (n, k // 32, 34), dtype=np.uint8)
        blocks[:, :, :2] = rng.uniform(
            0.001, 0.03, (n, k // 32, 1)).astype(np.float16).view(np.uint8)
        weights.append(blocks.reshape(n, -1))
    weights.extend(rng.normal(size=(n, k)).astype(np.float32) for n in (32, 32))
    conv_weight = rng.normal(size=(channels, 4)).astype(np.float32)
    conv_state0 = rng.normal(size=(channels, 4)).astype(np.float32)
    rt = get_hip_runtime()
    stream = rt.stream_create()
    buffers = []
    gate_outs = [np.empty((rows, 4096), dtype=np.float32) for _ in range(2)]
    coeff_outs = [
        [np.empty((rows, 32), dtype=np.float32) for _ in range(2)]
        for _ in range(2)
    ]
    conv_outs = [np.empty((rows, channels), dtype=np.float32) for _ in range(2)]
    state_outs = [
        np.empty((rows, channels, 4), dtype=np.float32) for _ in range(2)
    ]
    state_finals = [
        np.empty((channels, 4), dtype=np.float32) for _ in range(2)
    ]
    try:
        for a in (x, *weights, conv_weight):
            buffers.append(malloc(a.nbytes, runtime=rt))
            copy_host_array_to_device(buffers[-1], a, runtime=rt)
        dx, qkv, gate, alpha, beta, dconv_w = buffers
        qkv_out = malloc(rows * channels * 4, runtime=rt)
        buffers.append(qkv_out)
        dgate = [malloc(gate_outs[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dgate)
        dalpha = [malloc(coeff_outs[0][0].nbytes, runtime=rt) for _ in range(2)]
        dbeta = [malloc(coeff_outs[0][1].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dalpha + dbeta)
        dconv_out = [malloc(conv_outs[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dconv_out)
        dstate_rows = [malloc(state_outs[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dstate_rows)
        dconv_state = [malloc(state_finals[0].nbytes, runtime=rt) for _ in range(2)]
        buffers.extend(dconv_state)
        for buf in dconv_state:
            copy_host_array_to_device(buf, conv_state0, runtime=rt)
        # Chain: verify inputs, then exact verify conv with state snapshots.
        qwen4_exp_gdn_verify_inputs(
            dx.ptr, qkv.ptr, gate.ptr, qkv_out.ptr, dgate[0].ptr,
            alpha.ptr, beta.ptr, dalpha[0].ptr, dbeta[0].ptr, rows,
            stream=stream, runtime=rt,
        )
        rt.stream_synchronize(stream)
        qwen4_exp_linear_attn_conv_prefill_exact_f32(
            qkv_out.ptr, dconv_state[0].ptr, dconv_w.ptr, dconv_out[0].ptr,
            rows, channels, 4, state_rows_ptr=dstate_rows[0].ptr,
            stream=stream, runtime=rt,
        )
        # Fused: one launch produces conv_out and state snapshots.
        qwen4_exp_gdn_verify_inputs_conv(
            dx.ptr, qkv.ptr, gate.ptr, dgate[1].ptr,
            alpha.ptr, beta.ptr, dalpha[1].ptr, dbeta[1].ptr,
            dconv_state[1].ptr, dconv_w.ptr, dconv_out[1].ptr,
            dstate_rows[1].ptr, rows, stream=stream, runtime=rt,
        )
        rt.stream_synchronize(stream)
        for host, buf in zip(gate_outs, dgate, strict=True):
            copy_device_to_host(host_array_ptr(host), buf, runtime=rt)
        for side in range(2):
            for host, buf in zip(coeff_outs[side], (dalpha[side], dbeta[side]),
                                 strict=True):
                copy_device_to_host(host_array_ptr(host), buf, runtime=rt)
            copy_device_to_host(host_array_ptr(conv_outs[side]), dconv_out[side],
                                runtime=rt)
            copy_device_to_host(host_array_ptr(state_outs[side]), dstate_rows[side],
                                runtime=rt)
            copy_device_to_host(host_array_ptr(state_finals[side]), dconv_state[side],
                                runtime=rt)
    finally:
        rt.stream_destroy(stream)
        for buf in reversed(buffers):
            free(buf, runtime=rt)
    for pair in (gate_outs, conv_outs, state_outs, state_finals):
        np.testing.assert_array_equal(pair[0].view(np.uint32),
                                      pair[1].view(np.uint32))
    for side in range(2):
        for pair in coeff_outs[side]:
            assert pair.shape == (rows, 32)
    np.testing.assert_array_equal(
        coeff_outs[0][0].view(np.uint32), coeff_outs[1][0].view(np.uint32))
    np.testing.assert_array_equal(
        coeff_outs[0][1].view(np.uint32), coeff_outs[1][1].view(np.uint32))


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('rows', range(1, 9))
@pytest.mark.parametrize('with_scalar', [False, True])
def test_q8_shared_verify_gate_matches_chain_and_float64(rows, with_scalar):
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import dense_gemv_out_f32
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import qwen4_exp_silu_mul_f32
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q8_0_gemv_rowtile_f32_f32_out, gguf_q8_0_pack8_gemv_f32_f32_out,
        qwen4_exp_shared_verify_gate,
    )

    k, n = 2048, 512
    rng = np.random.default_rng(910 + rows)
    x = rng.normal(0, 0.05, (rows, k)).astype(np.float32)
    gate = make_q8_0_weight(n, k)
    up = gate[::-1].copy()
    host = np.empty((2, rows, n), dtype=np.float32)
    rt = get_hip_runtime()
    stream = rt.stream_create()
    buffers = []
    try:
        for a in (x, gate, up, host[0], host[0], host[0]):
            buffers.append(malloc(a.nbytes, runtime=rt))
        dx, dg, du, g, u, out = buffers
        for buf, a in zip(buffers[:3], (x, gate, up), strict=True):
            copy_host_array_to_device(buf, a, runtime=rt)
        q8 = gguf_q8_0_pack8_gemv_f32_f32_out if rows == 1 else gguf_q8_0_gemv_rowtile_f32_f32_out
        for w, dst in ((dg, g), (du, u)):
            q8(dx.ptr, w.ptr, dst.ptr, rows, k, n, threads=256 if rows == 1 else 128,
               stream=stream, runtime=rt)
        qwen4_exp_silu_mul_f32(g.ptr, u.ptr, out.ptr, rows * n, stream=stream, runtime=rt)
        rt.stream_synchronize(stream)
        copy_device_to_host(host_array_ptr(host[0]), out, runtime=rt)
        kwargs = {}
        if with_scalar:
            scalar = rng.normal(size=k).astype('f4')
            logits = np.empty((2, rows), dtype='f4')
            buffers.append(malloc(scalar.nbytes, runtime=rt))
            buffers.append(malloc(logits[0].nbytes, runtime=rt))
            ds, dl = buffers[-2:]
            copy_host_array_to_device(ds, scalar, runtime=rt)
            dense_gemv_out_f32(dx.ptr, ds.ptr, dl.ptr, rows, k, 1,
                               threads=256, stream=stream, runtime=rt)
            rt.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(logits[0]), dl, runtime=rt)
            rt.memset(dl.ptr, 0, dl.nbytes)
            rt.device_synchronize()  # `stream` does not wait for the fill
            kwargs = dict(scalar_ptr=ds.ptr, logits_ptr=dl.ptr)
        qwen4_exp_shared_verify_gate(dx.ptr, dg.ptr, du.ptr, g.ptr, rows,
                                    stream=stream, runtime=rt, **kwargs)
        if with_scalar:
            rt.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(logits[1]), dl, runtime=rt)
            np.testing.assert_array_equal(logits[0].view('u4'), logits[1].view('u4'))
            np.testing.assert_allclose(logits[1], x.astype('f8') @ scalar, atol=2e-6, rtol=1e-5)
        rt.stream_synchronize(stream)
        copy_device_to_host(host_array_ptr(host[1]), g, runtime=rt)
    finally:
        rt.stream_destroy(stream)
        for buf in reversed(buffers):
            free(buf, runtime=rt)
    np.testing.assert_array_equal(host[0].view(np.uint32), host[1].view(np.uint32))
    logits = x.astype(np.float64) @ dequantize_gguf_data(gate, GGMLQuantizationType.Q8_0).astype(np.float64).T
    reference = logits / (1 + np.exp(-logits)) * logits[:, ::-1]
    assert np.linalg.norm(host[1] - reference) <= 1e-5 * np.linalg.norm(reference)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('rows', range(1, 9))
def test_q6_k_fixed_vocab_matches_pack8_and_cpu(rows):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
        gguf_q6_k_vocab_pack8_gemv_f32_f32_out,
        gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out,
        gguf_q6_k_gemv_rowtile_f32_f32_out,
        gguf_q6_k_vocab_verify_pair_dpp_f32_f32_out,
    )

    k, n = 2048, 264
    rng = np.random.default_rng(217)
    x = rng.normal(size=(rows, k)).astype(np.float32)
    weight = make_q6_k_weight(n, k)
    host = np.empty((2, rows, n), dtype=np.float32)
    rt = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    buffers = []
    stream = rt.stream_create()
    try:
        for size in (x.nbytes, weight.nbytes, host[0].nbytes):
            buffers.append(malloc(size, runtime=rt))
        dx, dw, dy = buffers
        copy_host_array_to_device(dx, x, runtime=rt)
        copy_host_array_to_device(dw, weight, runtime=rt)
        kernels = (
            (gguf_q6_k_vocab_pack8_gemv_f32_f32_out, gguf_q6_k_vocab_pack8_k2048_pair_dpp_f32_f32_out)
            if rows == 1 else
            (gguf_q6_k_gemv_rowtile_f32_f32_out, gguf_q6_k_vocab_verify_pair_dpp_f32_f32_out)
        )
        for fn, dst in zip(kernels, host, strict=True):
            fn(dx.ptr, dw.ptr, dy.ptr, rows, k, n, runtime=rt, library=library, stream=stream)
            rt.stream_synchronize(stream)
            copy_device_to_host(host_array_ptr(dst), dy, runtime=rt)
    finally:
        rt.stream_destroy(stream)
        for b in reversed(buffers):
            free(b, runtime=rt)
    np.testing.assert_array_equal(host[0].view(np.uint32), host[1].view(np.uint32))
    decoded = dequantize_gguf_data(weight, GGMLQuantizationType.Q6_K).astype(np.float64)
    reference = x.astype(np.float64) @ decoded.T
    error = np.abs(host[1] - reference)
    assert np.linalg.norm(error) <= 1e-5 * np.linalg.norm(reference)
    # A value near zero is the rest of large terms, so its rounding error goes by their size.
    terms = np.abs(x).astype(np.float64) @ np.abs(decoded).T
    assert (error <= 2 * np.finfo(np.float32).eps * terms).all()


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("k,n,threads", [
    (2048, 8192, 128), (2048, 4096, 128), (4096, 2048, 128),
    (2048, 512, 256), (512, 2048, 128),
])
def test_q8_fixed_decode_matches_pack8_and_cpu(k, n, threads):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_array_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out

    rng = np.random.default_rng(551)
    x = rng.normal(0, 0.2, (1, k)).astype(np.float32)
    weight = np.empty((n, k // 32, 34), dtype=np.uint8)
    scales = rng.uniform(0.001, 0.02, (n, k // 32)).astype(np.float16)
    weight[:, :, :2] = scales.view(np.uint8).reshape(n, k // 32, 2)
    weight[:, :, 2:] = rng.integers(-128, 128, (n, k // 32, 32), dtype=np.int8).view(np.uint8)
    weight = weight.reshape(n, -1)
    host = np.empty((2, n), dtype=np.float32)
    rt = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    buffers = []
    try:
        for size in (x.nbytes, weight.nbytes, host[0].nbytes):
            buffers.append(malloc(size, runtime=rt))
        dx, dw, dy = buffers
        copy_host_array_to_device(dx, x, runtime=rt)
        copy_host_array_to_device(dw, weight, runtime=rt)
        for fn, dst in zip((gguf_q8_0_pack8_gemv_f32_f32_out, gguf_q8_0_pack8_gemv_fixed_dpp_f32_f32_out), host, strict=True):
            fn(dx.ptr, dw.ptr, dy.ptr, 1, k, n, threads=threads, runtime=rt, library=library)
            copy_device_to_host(host_array_ptr(dst), dy, runtime=rt)
    finally:
        for buf in reversed(buffers):
            free(buf, runtime=rt)
    np.testing.assert_array_equal(host[0].view(np.uint32), host[1].view(np.uint32))
    np.testing.assert_allclose(host[1:2], gguf_q8_0_gemv(x, weight), rtol=1e-5, atol=1e-4)


def test_gguf_k_wrapper_validates_kernel_contract() -> None:
    with pytest.raises(ValueError, match="divisible"):
        gguf_q8_0_gemv_f32_f32_out(1, 2, 3, rows=1, in_features=31, out_features=1)

    with pytest.raises(ValueError, match="divisible"):
        gguf_q5_k_gemv_f32_f32_out(1, 2, 3, rows=1, in_features=255, out_features=1)

    with pytest.raises(ValueError, match="threads"):
        gguf_q6_k_gemv_f32_f32_out(
            1, 2, 3, rows=1, in_features=256, out_features=1, threads=96
        )


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_q8_0_f32_rowbatch32_matches_scalar_prefill_bits() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc

    rows, in_features, out_features = 37, 256, 33
    rng = np.random.default_rng(3808)
    x = np.ascontiguousarray(rng.normal(0.0, 0.2, size=(rows, in_features)).astype(np.float32))
    weight = np.ascontiguousarray(make_q8_0_weight(out_features, in_features))
    runtime = get_hip_runtime(); library = build_gguf_k_gemv(load=True); bufs = []
    try:
        for host in (x, weight):
            device = malloc(host.nbytes, runtime=runtime); copy_host_to_device(device, host_array_ptr(host), runtime=runtime); bufs.append(device)
        baseline = malloc(rows * out_features * 4, runtime=runtime); candidate = malloc(rows * out_features * 4, runtime=runtime); coltiles = [malloc(rows * 32 * 4, runtime=runtime) for _ in range(6)]; bufs.extend((baseline, candidate, *coltiles))
        gguf_q8_0_gemv_f32_f32_out(bufs[0].ptr, bufs[1].ptr, baseline.ptr, rows, in_features, out_features, library=library, runtime=runtime)
        gguf_q8_0_gemv_rowbatch32_f32_f32_out(bufs[0].ptr, bufs[1].ptr, candidate.ptr, rows, in_features, out_features, library=library, runtime=runtime)
        # Constant-32 accumulator tiles cover every factorization of 32.
        for wrapper, output in zip((gguf_q8_0_gemv_coltile4_rowbatch8_f32_f32_out, gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out, gguf_q8_0_gemv_coltile8_rowbatch8_f32_f32_out, gguf_q8_0_gemv_coltile16_rowbatch2_f32_f32_out, gguf_q8_0_gemv_coltile16_rowbatch4_f32_f32_out, gguf_q8_0_gemv_coltile32_rowbatch1_f32_f32_out), coltiles, strict=True):
            wrapper(bufs[0].ptr, bufs[1].ptr, output.ptr, rows, in_features, 32, library=library, runtime=runtime)
        runtime.device_synchronize(); got0=np.empty((rows,out_features),np.float32);got1=np.empty_like(got0);got_tiles=[np.empty((rows,32),np.float32) for _ in coltiles];copy_device_to_host(host_array_ptr(got0),baseline,runtime=runtime);copy_device_to_host(host_array_ptr(got1),candidate,runtime=runtime)
        for got, output in zip(got_tiles, coltiles, strict=True): copy_device_to_host(host_array_ptr(got),output,got.nbytes,runtime=runtime)
    finally:
        for buf in reversed(bufs): free(buf,runtime=runtime)
    np.testing.assert_array_equal(got1, got0)
    for got in got_tiles:
        np.testing.assert_array_equal(got, got0[:, :32])


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_q8_0_gr_up_sigmoid_mean_is_bit_exact_to_primitive_chain() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_to_device,
        free,
        host_array_ptr,
        malloc,
    )
    from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_gr import (
        qwen4_exp_gated_mean_f32,
        qwen4_exp_sigmoid_f32,
    )

    rows, in_features, branches, hidden = 37, 320, 4, 2560
    out_features = branches * hidden
    rng = np.random.default_rng(3822)
    x = np.ascontiguousarray(
        rng.normal(0.0, 0.2, size=(rows, in_features)).astype(np.float32)
    )
    normalized = np.ascontiguousarray(
        rng.normal(0.0, 0.2, size=(rows, branches, hidden)).astype(np.float32)
    )
    weight = np.ascontiguousarray(
        np.tile(make_q8_0_weight(hidden, in_features), (branches, 1))
    )
    runtime = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    buffers = []
    try:
        for host in (x, normalized, weight):
            device = malloc(host.nbytes, runtime=runtime)
            copy_host_to_device(device, host_array_ptr(host), runtime=runtime)
            buffers.append(device)
        for nbytes in (
            rows * out_features * 4,
            rows * hidden * 4,
            rows * out_features * 4,
            rows * hidden * 4,
        ):
            buffers.append(malloc(nbytes, runtime=runtime))
        gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out(
            buffers[0].ptr, buffers[2].ptr, buffers[3].ptr,
            rows, in_features, out_features, library=library, runtime=runtime,
        )
        qwen4_exp_sigmoid_f32(
            buffers[3].ptr,
            buffers[3].ptr,
            rows * out_features,
            runtime=runtime,
        )
        qwen4_exp_gated_mean_f32(
            buffers[1].ptr,
            buffers[3].ptr,
            buffers[4].ptr,
            rows,
            branches,
            hidden,
            runtime=runtime,
        )
        gguf_q8_0_gr_up_sigmoid_mean_coltile2_branch4_rowbatch4_f32(
            buffers[0].ptr,
            buffers[2].ptr,
            buffers[1].ptr,
            buffers[5].ptr,
            buffers[6].ptr,
            rows,
            in_features,
            branches,
            hidden,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()
        outputs = []
        for device, shape in (
            (buffers[3], (rows, out_features)),
            (buffers[4], (rows, hidden)),
            (buffers[5], (rows, out_features)),
            (buffers[6], (rows, hidden)),
        ):
            host = np.empty(shape, dtype=np.float32)
            copy_device_to_host(host_array_ptr(host), device, runtime=runtime)
            outputs.append(host)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)

    np.testing.assert_array_equal(outputs[2].view(np.uint32), outputs[0].view(np.uint32))
    np.testing.assert_array_equal(outputs[3].view(np.uint32), outputs[1].view(np.uint32))


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize('width', [1, 4, 16])
def test_q8_0_pack8_static_convolution(width):
    from contextlib import ExitStack
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import gguf_q8_0_pack8_conv_f32_f32_out

    rt = get_hip_runtime()
    rng = np.random.default_rng(87)
    m, n = 64, 256
    weights = make_q8_0_weight(m, n)
    blocks = weights.reshape(m, -1, 34)
    dense = (blocks[..., :2].view(np.float16).astype(float) * blocks[..., 2:].view(np.int8)).reshape(m, n)
    taps, history = rng.standard_normal((2, m, width), dtype=np.float32)
    x = rng.standard_normal(n, dtype=np.float32)
    scale = (width + 1) ** -0.5
    with ExitStack() as stack:
        def upload(a):
            ptr = rt.malloc(a.nbytes)
            stack.callback(rt.free, ptr)
            rt.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
            return ptr

        result = np.zeros(m, np.float32)
        out, h = upload(result), upload(history)
        gguf_q8_0_pack8_conv_f32_f32_out(upload(x), upload(weights), out, h, upload(taps), n, m, width,
                                         scale, library=build_gguf_k_gemv(load=True), runtime=rt)
        actual = np.empty_like(history)
        rt.memcpy(actual.ctypes.data, h, actual.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        rt.memcpy(result.ctypes.data, out, result.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
    raw = dense @ x
    expected = np.column_stack((raw, history[:, :-1]))
    np.testing.assert_array_equal(actual[:, 1:], history[:, :-1])
    np.testing.assert_allclose(actual[:, 0], raw, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(result, (raw + (expected * taps).sum(axis=1)) * scale, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
def test_q8_0_pack8_f32_matches_scalar_gemv_bits() -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_to_device,
        free,
        host_array_ptr,
        malloc,
    )

    rows, in_features, out_features = 1, 256, 32
    rng = np.random.default_rng(3816)
    x = np.ascontiguousarray(
        rng.normal(0.0, 0.2, size=(rows, in_features)).astype(np.float32)
    )
    weight = np.ascontiguousarray(make_q8_0_weight(out_features, in_features))
    runtime = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    buffers = []
    try:
        for host in (x, weight):
            device = malloc(host.nbytes, runtime=runtime)
            copy_host_to_device(device, host_array_ptr(host), runtime=runtime)
            buffers.append(device)
        baseline = malloc(rows * out_features * 4, runtime=runtime)
        candidate = malloc(rows * out_features * 4, runtime=runtime)
        buffers.extend((baseline, candidate))
        gguf_q8_0_gemv_f32_f32_out(
            buffers[0].ptr, buffers[1].ptr, baseline.ptr,
            rows, in_features, out_features, library=library, runtime=runtime,
        )
        gguf_q8_0_pack8_gemv_f32_f32_out(
            buffers[0].ptr, buffers[1].ptr, candidate.ptr,
            rows, in_features, out_features, library=library, runtime=runtime,
        )
        runtime.device_synchronize()
        got = np.empty((rows, out_features), dtype=np.float32)
        expected = np.empty_like(got)
        copy_device_to_host(host_array_ptr(got), candidate, runtime=runtime)
        copy_device_to_host(host_array_ptr(expected), baseline, runtime=runtime)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 7, 8])
def test_q8_0_coltile8_rowbatch4_is_width_invariant_to_serial_c1(rows: int) -> None:
    """MT-1: the rows<=8 body pass must equal serial c1 decode, per row.

    Two links are already tested independently:

    * ``test_q8_0_pack8_f32_matches_scalar_gemv_bits`` - the c1 decode kernel
      (``pack8``) equals the scalar GEMV, bit for bit, at rows=1;
    * ``test_q8_0_f32_rowbatch32_matches_scalar_prefill_bits`` - the
      coltile/rowbatch factorizations equal the scalar GEMV, bit for bit, at
      rows=37.

    Neither composes them, and link 2 is only checked at a single batch width.
    The property MT-1 actually needs is batch-composition invariance: row ``i``
    of a batched launch must equal what serial c1 decode produced for that row,
    for every batch width. That is asserted here directly, against the serial
    c1 kernel, with no scalar-GEMV intermediary.

    RED-first: this is the contract a width-invariant verifier body must meet.
    """
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_to_device,
        free,
        host_array_ptr,
        malloc,
    )

    in_features, out_features = 256, 32
    rng = np.random.default_rng(20260929 + rows)
    x = np.ascontiguousarray(
        rng.normal(0.0, 0.2, size=(rows, in_features)).astype(np.float32)
    )
    weight = np.ascontiguousarray(make_q8_0_weight(out_features, in_features))
    runtime = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    buffers = []
    try:
        x_dev = malloc(x.nbytes, runtime=runtime)
        w_dev = malloc(weight.nbytes, runtime=runtime)
        copy_host_to_device(x_dev, host_array_ptr(x), runtime=runtime)
        copy_host_to_device(w_dev, host_array_ptr(weight), runtime=runtime)
        buffers.extend((x_dev, w_dev))

        batched_dev = malloc(rows * out_features * 4, runtime=runtime)
        buffers.append(batched_dev)
        gguf_q8_0_gemv_coltile8_rowbatch4_f32_f32_out(
            x_dev.ptr, w_dev.ptr, batched_dev.ptr,
            rows, in_features, out_features, library=library, runtime=runtime,
        )

        # Serial c1: one row at a time through the decode kernel, reusing a
        # single-row staging buffer so each launch sees exactly one row.
        row_dev = malloc(out_features * 4, runtime=runtime)
        buffers.append(row_dev)
        serial = np.empty((rows, out_features), dtype=np.float32)
        for row in range(rows):
            x_row_dev = malloc(in_features * 4, runtime=runtime)
            buffers.append(x_row_dev)
            copy_host_to_device(
                x_row_dev, host_array_ptr(np.ascontiguousarray(x[row : row + 1])),
                runtime=runtime,
            )
            gguf_q8_0_pack8_gemv_f32_f32_out(
                x_row_dev.ptr, w_dev.ptr, row_dev.ptr,
                1, in_features, out_features, library=library, runtime=runtime,
            )
            runtime.device_synchronize()
            copy_device_to_host(
                host_array_ptr(serial[row : row + 1]), row_dev,
                out_features * 4, runtime=runtime,
            )

        runtime.device_synchronize()
        batched = np.empty((rows, out_features), dtype=np.float32)
        copy_device_to_host(host_array_ptr(batched), batched_dev, runtime=runtime)
    finally:
        for buffer in reversed(buffers):
            free(buffer, runtime=runtime)

    np.testing.assert_array_equal(batched, serial)


@pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")
@pytest.mark.parametrize("rows,in_features,out_features", [
    (1, 64, 7), (2, 64, 7), (3, 256, 19), (1, 2048, 512),
])
def test_q8_0_dual_f32_matches_two_single_gemvs(
    rows: int, in_features: int, out_features: int,
) -> None:
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import (
        copy_device_to_host,
        copy_host_to_device,
        free,
        host_array_ptr,
        malloc,
    )

    rng = np.random.default_rng(20260701)
    x = np.ascontiguousarray(rng.standard_normal((rows, in_features)).astype(np.float32) * 0.125)
    qweight_a = np.ascontiguousarray(make_q8_0_weight(out_features, in_features))
    qweight_b = np.ascontiguousarray(qweight_a[::-1].copy())
    runtime = get_hip_runtime()
    library = build_gguf_k_gemv(load=True)
    bufs = []
    try:
        xd = malloc(x.nbytes, runtime=runtime)
        wa = malloc(qweight_a.nbytes, runtime=runtime)
        wb = malloc(qweight_b.nbytes, runtime=runtime)
        single_a = malloc(rows * out_features * 4, runtime=runtime)
        single_b = malloc(rows * out_features * 4, runtime=runtime)
        dual_a = malloc(rows * out_features * 4, runtime=runtime)
        dual_b = malloc(rows * out_features * 4, runtime=runtime)
        bufs.extend((xd, wa, wb, single_a, single_b, dual_a, dual_b))
        copy_host_to_device(xd, host_array_ptr(x), runtime=runtime)
        copy_host_to_device(wa, host_array_ptr(qweight_a), runtime=runtime)
        copy_host_to_device(wb, host_array_ptr(qweight_b), runtime=runtime)

        gguf_q8_0_gemv_f32_f32_out(
            xd.ptr,
            wa.ptr,
            single_a.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=runtime,
        )
        gguf_q8_0_gemv_f32_f32_out(
            xd.ptr,
            wb.ptr,
            single_b.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=runtime,
        )
        gguf_q8_0_dual_gemv_f32_f32_out(
            xd.ptr,
            wa.ptr,
            wb.ptr,
            dual_a.ptr,
            dual_b.ptr,
            rows,
            in_features,
            out_features,
            library=library,
            runtime=runtime,
        )
        runtime.device_synchronize()

        got_single_a = np.empty((rows, out_features), dtype=np.float32)
        got_single_b = np.empty((rows, out_features), dtype=np.float32)
        got_dual_a = np.empty((rows, out_features), dtype=np.float32)
        got_dual_b = np.empty((rows, out_features), dtype=np.float32)
        copy_device_to_host(host_array_ptr(got_single_a), single_a, runtime=runtime)
        copy_device_to_host(host_array_ptr(got_single_b), single_b, runtime=runtime)
        copy_device_to_host(host_array_ptr(got_dual_a), dual_a, runtime=runtime)
        copy_device_to_host(host_array_ptr(got_dual_b), dual_b, runtime=runtime)
    finally:
        for buf in reversed(bufs):
            free(buf, runtime=runtime)

    np.testing.assert_array_equal(got_dual_a, got_single_a)
    np.testing.assert_array_equal(got_dual_b, got_single_b)
