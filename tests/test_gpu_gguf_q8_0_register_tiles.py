"""Products of long pieces with raw Q8_0 matrices, plain and with the convolution of a recurrence layer."""
import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_register_tiles as tiles
from tests.test_gpu_dflash2_native_forward import _has_gpu

pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


class _Device:
    def __init__(self):
        self.runtime, self.buffers = get_hip_runtime(), []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def get(self, buffer, like):
        self.runtime.device_synchronize()
        out = np.empty_like(like)
        copy_device_to_host(host_array_ptr(out), buffer, out.nbytes, runtime=self.runtime)
        return out


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


def _weight(rng, m, k):
    codes = rng.integers(-128, 128, (m, k // 32, 32), dtype=np.int8)
    scale = rng.uniform(1e-4, 4e-4, (m, k // 32)).astype(np.float16)
    raw = np.empty((m, k // 32, 34), np.uint8)
    raw[..., :2] = scale[..., None].view(np.uint8)
    raw[..., 2:] = codes.view(np.uint8)
    return raw, (codes * scale[..., None].astype(np.float64)).reshape(m, k)


@pytest.mark.parametrize("k,m", [(2048, 4096), (2560, 768), (512, 2048), (4096, 2048), (6144, 2560)])
def test_products_match_float64_at_every_kind_of_tile(device, k, m):
    rng = np.random.default_rng(k + m)
    raw, weight = _weight(rng, m, k)
    w = device.put(raw)
    x = rng.normal(0, 1, (900, k)).astype(np.float16)
    expected = x.astype(np.float64) @ weight.T
    x_ptr = device.put(x).ptr
    before = np.full((900 + 1, m), 7, np.float32)
    whole = None
    # The last tile has 40, 96, 97, 1, 33, 65 and 4 tokens.
    for rows in (40, 96, 97, 129, 161, 321, 900):
        out = device.put(before)
        tiles.gguf_q8_0_register_tiles(x_ptr, w.ptr, out.ptr, rows, k, m, runtime=device.runtime)
        got = device.get(out, before)
        assert (got[rows:] == 7).all(), "wrote past the rows"
        error = np.linalg.norm(got[:rows] - expected[:rows], axis=1) / np.linalg.norm(expected[:rows], axis=1)
        assert error.max() < 4e-4, (rows, error.argmax())
        # A row does not depend on how many there are.
        whole = got if whole is None else whole
        np.testing.assert_array_equal(got[:40], whole[:40])


@pytest.mark.parametrize("k,m", [(2048, 8192), (2560, 1024)])
def test_the_convolution_is_the_same_in_pieces_and_leaves_its_history(device, k, m):
    rng = np.random.default_rng(k * 3 + m)
    raw, weight = _weight(rng, m, k)
    w, taps = device.put(raw), rng.normal(0, 0.5, (m, 4)).astype(np.float32)
    x = rng.normal(0, 1, (480, k)).astype(np.float16)
    history = rng.normal(0, 0.5, (m, 4)).astype(np.float32)
    product = x.astype(np.float64) @ weight.T
    line = np.concatenate([history.T[1:], product])
    mixed = sum(line[i:i + 480] * taps.T[i] for i in range(4))
    expected = mixed / (1 + np.exp(-mixed))
    x_ptr, taps_ptr, kept = device.put(x).ptr, device.put(taps).ptr, []
    for pieces in ((480,), (40, 440), (96, 384), (129, 131, 220), (258, 222)):
        state, scratch = device.put(history), device.put(np.zeros((480, m), np.float32))
        out = device.put(np.full((481, m), 7, np.float32))
        first = 0
        for rows in pieces:
            tiles.gguf_q8_0_register_tiles_convolve(
                x_ptr + first * k * 2, w.ptr, taps_ptr, state.ptr, scratch.ptr, out.ptr + first * m * 4, rows, k, m,
                runtime=device.runtime)
            device.runtime.device_synchronize()
            first += rows
        got = device.get(out, np.empty((481, m), np.float32))
        assert (got[480:] == 7).all(), "wrote past the rows"
        error = np.linalg.norm(got[:480] - expected, axis=1) / np.linalg.norm(expected, axis=1)
        assert error.max() < 5e-4, (pieces, error.argmax())
        after = device.get(state, history)
        assert np.linalg.norm(after - product[-4:].T) < 4e-4 * np.linalg.norm(product[-4:])
        kept.append((got, after))
    for got, after in kept[1:]:
        np.testing.assert_array_equal(got, kept[0][0])
        np.testing.assert_array_equal(after, kept[0][1])


@pytest.mark.parametrize("k,m", [(2048, 4096), (4096, 2048)])
def test_padded_rows_give_the_same_bits(device, k, m):
    from hipengine.kernels.hip_gfx1100.quant.gguf_q8_0_dense_wide import f32_to_f16_rows

    rng = np.random.default_rng(k + 2 * m)
    raw, _ = _weight(rng, m, k)
    values = rng.normal(0, 1, (163, k)).astype(np.float32)
    w, x, wide = device.put(raw), device.put(values.astype(np.float16)), device.put(values)
    blank = np.full((164, k + 64), 7, np.float16)
    padded = device.put(blank)
    f32_to_f16_rows(wide.ptr, padded.ptr, 163, k, k + 64, runtime=device.runtime)
    got = device.get(padded, blank)
    np.testing.assert_array_equal(got[:163, :k], values.astype(np.float16))
    assert (got[:, k:] == 7).all() and (got[163] == 7).all(), "wrote into the padding"
    empty, results = np.zeros((163, m), np.float32), []
    for source, stride in ((x, 0), (padded, k + 64)):
        out = device.put(empty)
        tiles.gguf_q8_0_register_tiles(source.ptr, w.ptr, out.ptr, 163, k, m, x_stride=stride, runtime=device.runtime)
        results.append([device.get(out, empty)])
        if k <= tiles.WIDEST_REGISTER_K:
            taps, state, out = device.put(np.ones((m, 4), np.float32)), device.put(np.zeros((m, 4), np.float32)), device.put(empty)
            tiles.gguf_q8_0_register_tiles_convolve(
                source.ptr, w.ptr, taps.ptr, state.ptr, device.put(empty).ptr, out.ptr, 163, k, m, x_stride=stride,
                runtime=device.runtime)
            results[-1].append(device.get(out, empty))
    for packed, spread in zip(*results, strict=True):
        assert packed.any()
        np.testing.assert_array_equal(packed, spread)


def _bf16(values):
    bits = np.ascontiguousarray(values, np.float32).view(np.uint32)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def _wide(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


@pytest.mark.parametrize("k,m", [(2048, 1024), (4096, 2048)])
def test_bf16_rows_that_do_not_fit_fp16_keep_their_products(device, k, m):
    rng = np.random.default_rng(k)
    raw, weight = _weight(rng, m, k)
    rows, stride = 161, k + 64
    x = rng.normal(0, 1, (rows, k)).astype(np.float32)
    x[3, 5], x[160, 7], x[77] = 90_000.0, -3e6, x[77] * 1e5  # Past the largest half, 65,504.
    bits = _bf16(x)
    image, scales = device.put(np.full((rows + 1, stride), 7, np.float16)), device.put(np.zeros(rows + 1, np.float32))
    tiles.bf16_rows_to_f16(device.put(bits).ptr, image.ptr, scales.ptr, rows, k, stride, runtime=device.runtime)
    halves, factors = device.get(image, np.empty((rows + 1, stride), np.float16)), device.get(scales, np.empty(rows + 1, np.float32))
    large = np.abs(_wide(bits)).max(axis=1) > 65_504
    assert large.sum() == 3 and (factors[:rows][~large] == 1).all() and (factors[:rows][large] > 1).all() and factors[rows] == 0
    assert (np.log2(factors[:rows]) % 1 == 0).all() and np.isfinite(halves).all()
    assert (halves[:, k:] == 7).all() and (halves[rows] == 7).all()
    np.testing.assert_array_equal(halves[:rows, :k], (_wide(bits) / factors[:rows, None]).astype(np.float16))
    w, how = device.put(raw), dict(x_stride=stride, scales_ptr=scales.ptr, runtime=device.runtime)
    full, rounded = np.full((rows + 1, m), 7, np.float32), np.full((rows + 1, m), 7, np.uint16)
    wide, narrow = device.put(full), device.put(rounded)
    tiles.gguf_q8_0_register_tiles(image.ptr, w.ptr, wide.ptr, rows, k, m, **how)
    tiles.gguf_q8_0_register_tiles(image.ptr, w.ptr, narrow.ptr, rows, k, m, bf16_out=True, **how)
    wide, narrow = device.get(wide, full), device.get(narrow, rounded)
    assert (wide[rows] == 7).all() and (narrow[rows] == 7).all()
    np.testing.assert_array_equal(narrow[:rows], _bf16(wide[:rows]))
    exact = _wide(bits).astype(np.float64) @ weight.T
    error = np.linalg.norm(wide[:rows] - exact, axis=1) / np.linalg.norm(exact, axis=1)
    assert error.max() < 6e-4, error.argmax()


def test_other_shapes_are_refused():
    assert tiles.supports(40, 2048, 8192) and not tiles.supports(39, 2048, 8192)
    assert not tiles.supports(96, 2048, 256) and not tiles.supports(96, 2048, 8200) and not tiles.supports(96, 32, 512)
    with pytest.raises(ValueError, match="no register tiles"):
        tiles.gguf_q8_0_register_tiles(1, 1, 1, 39, 2048, 8192)
    with pytest.raises(ValueError, match="no register tiles"):
        tiles.gguf_q8_0_register_tiles_convolve(1, 1, 1, 1, 1, 1, 96, 4096, 2048)
