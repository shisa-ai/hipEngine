"""Kernels of one MTP draft against float64: its first rows, and one token's Q8_0 experts."""
import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.fused.qwen4_exp_mtp_inputs import qwen4_exp_mtp_inputs
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_wave_rows as waves
from hipengine.speculative.dflash2_native import _quantize_q8_0_raw, _to_bf16_bits
from tests.test_gpu_dflash2_native_forward import _from_bf16_bits, _has_gpu
from tests.test_gpu_qwen4_exp_mixer import _weights

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


@pytest.fixture
def device():
    runtime, buffers = get_hip_runtime(), []

    class Device:
        def put(self, array):
            array = np.ascontiguousarray(array)
            buffers.append(malloc(array.nbytes, runtime=runtime))
            copy_host_to_device(buffers[-1], host_array_ptr(array), array.nbytes, runtime=runtime)
            return buffers[-1]

        def get(self, buffer, shape):
            runtime.device_synchronize()
            out = np.empty(shape, np.uint16)
            copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=runtime)
            return out

    made = Device()
    made.runtime = runtime
    yield made
    for buffer in buffers:
        free(buffer, runtime=runtime)


@pytest.mark.parametrize("hidden", [2048, 2560])
def test_the_first_rows_of_a_draft_match_float64(device, hidden):
    rng = np.random.default_rng(hidden)
    embedding, state = rng.normal(0, 0.02, hidden).astype(np.float32), rng.normal(0, 3, (4, hidden)).astype(np.float32)
    gammas = [rng.normal(1, 0.2, n).astype(np.float32) for n in (hidden, 4 * hidden)]
    out = device.put(np.full(4 * 2 * hidden + 64, 7, np.uint16))
    qwen4_exp_mtp_inputs(device.put(_to_bf16_bits(embedding)).ptr, device.put(_to_bf16_bits(state)).ptr,
                         *(device.put(g).ptr for g in gammas), out.ptr, hidden=hidden, eps=1e-6, runtime=device.runtime)
    got = device.get(out, 4 * 2 * hidden + 64)
    assert (got[-64:] == 7).all()
    parts = [_from_bf16_bits(_to_bf16_bits(x)).astype(np.float64).reshape(-1) for x in (embedding, state)]
    normed = [x / np.sqrt((x**2).mean() + 1e-6) * g for x, g in zip(parts, gammas, strict=True)]
    exact = np.concatenate([np.tile(normed[0], (4, 1)), normed[1].reshape(4, hidden)], axis=1)
    rows = _from_bf16_bits(got[:-64].reshape(4, 2 * hidden))
    assert np.linalg.norm(rows - exact) < 2.5e-3 * np.linalg.norm(exact)
    assert np.abs(rows - exact).max() < 5e-3 * np.abs(exact).max()


def test_the_first_rows_of_several_drafts_are_those_of_each_alone(device):
    hidden, rng = 2048, np.random.default_rng(5)
    embedding, states = rng.normal(0, 0.02, (3, hidden)).astype(np.float32), rng.normal(0, 3, (5, 4, hidden)).astype(np.float32)
    gammas = [device.put(rng.normal(1, 0.2, n).astype(np.float32)).ptr for n in (hidden, 4 * hidden)]
    size, places = 4 * 2 * hidden, np.array([4, 0, 3], np.int64)
    together = device.put(np.full(3 * size + 64, 7, np.uint16))
    how = dict(hidden=hidden, eps=1e-6, runtime=device.runtime)
    embeddings, rows = device.put(_to_bf16_bits(embedding)), device.put(_to_bf16_bits(states))
    qwen4_exp_mtp_inputs(embeddings.ptr, rows.ptr, *gammas, together.ptr, rows=3, places_ptr=device.put(places).ptr, **how)
    got = device.get(together, 3 * size + 64)
    assert (got[-64:] == 7).all()
    for row, place in enumerate(places):
        alone = device.put(np.zeros(size, np.uint16))
        qwen4_exp_mtp_inputs(embeddings.ptr + row * hidden * 2, rows.ptr + int(place) * 4 * hidden * 2, *gammas, alone.ptr, **how)
        assert np.array_equal(got[row * size:(row + 1) * size], device.get(alone, size))
    qwen4_exp_mtp_inputs(embeddings.ptr, rows.ptr, *gammas, together.ptr, rows=2, **how)
    assert np.array_equal(device.get(together, 3 * size + 64)[2 * size:], got[2 * size:]), "the third row is not its own"


@pytest.mark.parametrize("tokens,own_rows,width,features", [
    (1, False, 2048, 512), (1, True, 512, 2048), (1, False, 2560, 640), (3, False, 2048, 512), (3, True, 512, 2048)])
def test_the_experts_of_a_few_tokens_match_float64(device, tokens, own_rows, width, features):
    rng, experts = np.random.default_rng(width + features), 12
    raw = [_quantize_q8_0_raw(rng.normal(0, 0.05, (features, width)).astype(np.float32)) for _ in range(experts)]
    exact_weights = np.stack([_weights(one, width) for one in raw])
    chosen = np.array([11, 0, 5, 3, 7, 1, 10, 2, *range(3, 11), *range(8)], np.int64)[:8 * tokens]
    x = _to_bf16_bits(rng.normal(0, 1, (len(chosen) if own_rows else tokens, width)).astype(np.float32))
    out = device.put(np.full(len(chosen) * features + 64, 7, np.uint16))
    waves.gguf_q8_0_wave_selected(
        device.put(x).ptr, device.put(chosen).ptr, device.put(np.stack(raw)).ptr, out.ptr, len(x), len(chosen), experts,
        width, features, runtime=device.runtime)
    got = device.get(out, len(chosen) * features + 64)
    assert (got[-64:] == 7).all()
    seen = _from_bf16_bits(x).astype(np.float64)
    exact = np.einsum("eij,ej->ei", exact_weights[chosen], np.repeat(seen, len(chosen) // len(x), axis=0))
    values = _from_bf16_bits(got[:-64].reshape(len(chosen), features))
    assert np.linalg.norm(values - exact) < 2.5e-3 * np.linalg.norm(exact)  # BF16 output.


def test_shapes_without_a_kernel_are_refused():
    with pytest.raises(ValueError, match="multiple of 256"):
        qwen4_exp_mtp_inputs(1, 1, 1, 1, 1, hidden=2000, eps=1e-6)
    with pytest.raises(ValueError, match="evenly"):
        waves.gguf_q8_0_wave_selected(1, 1, 1, 1, 3, 8, 256, 2048, 512)


def test_the_same_matrix_is_recognized_in_another_format(device):
    from types import SimpleNamespace as NS

    from hipengine.loading.qwen4_exp_materialize import LAYOUT_RAW_GGUF
    from hipengine.runtime.qwen4_exp_head import same_matrix

    rng = np.random.default_rng(1)
    matrix = rng.normal(0, 0.05, (704, 256)).astype(np.float32)

    def weight(values, shape=None, layout=LAYOUT_RAW_GGUF):
        buffer = device.put(_quantize_q8_0_raw(values))
        return NS(spec=NS(source=NS(shape=shape or values.shape), layout=layout, quant_key="gguf_q8_0"),
                  allocation=lambda name: NS(buffer=buffer, tensor=NS(ptr=buffer.ptr)))

    first, runtime = weight(matrix), device.runtime
    assert same_matrix(first, first, runtime=runtime)
    assert same_matrix(first, weight(matrix * 1.01), runtime=runtime)
    assert not same_matrix(first, weight(np.roll(matrix, 1, axis=0)), runtime=runtime)
    assert not same_matrix(first, weight(matrix[:512]), runtime=runtime)
    assert not same_matrix(first, weight(matrix, layout="packed"), runtime=runtime)
