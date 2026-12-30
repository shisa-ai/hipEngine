"""The likeliest token from the sketch of an output head, against the products with the whole head."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_screened_head as module
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

FEATURES, BLOCKS, BLOCK_BYTES = 2048, 8, 210


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _head(rng, vocabulary):
    """Q6_K rows of different lengths that share a direction, as those of a trained head do."""

    raw = rng.integers(0, 256, size=(vocabulary, BLOCKS, BLOCK_BYTES), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(20, 60, size=(vocabulary, BLOCKS, 16), dtype=np.int8).view(np.uint8)
    raw[..., 208:] = (rng.uniform(2e-5, 6e-5, size=(vocabulary, 1, 1)).astype(np.float16) *
                      np.ones((1, BLOCKS, 1), np.float16)).view(np.uint8)
    common = rng.integers(0, 256, size=(BLOCKS, 192), dtype=np.uint8)
    share = rng.random((vocabulary, BLOCKS, 192)) < 0.15
    raw[..., :192] = np.where(share, common, raw[..., :192])
    return raw.reshape(vocabulary, BLOCKS * BLOCK_BYTES)


class _Device:
    def __init__(self):
        self.runtime, self.buffers, self.heads = get_hip_runtime(), [], []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def head(self, raw, rows=16):
        self.heads.append(module.ScreenedHead(
            self.put(raw).ptr, quant="gguf_q6_k", vocabulary=len(raw), rows=rows, runtime=self.runtime))
        return self.heads[-1]


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for head in owner.heads:
        head.close()
        assert not head._buffers
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


def _inputs(rng, weights, count):
    """Inputs that point to a token, more or less, and some that point nowhere."""

    chosen = weights[rng.integers(len(weights), size=count)]
    noise = rng.normal(size=(count, FEATURES)) * np.linalg.norm(chosen, axis=1, keepdims=True) / FEATURES**0.5
    return ((chosen * rng.choice([0.0, 0.15, 0.4, 2.0], size=(count, 1)) + noise) * 30).astype(np.float32)


@pytest.mark.parametrize("vocabulary", (5, 4096, 30011))
def test_the_screen_finds_the_token_of_the_whole_head(device, vocabulary):
    rng = np.random.default_rng(vocabulary)
    raw = _head(rng, vocabulary)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)
    head, checked = device.head(raw), 0
    for rows in (*range(1, 17), 16, 16, 16, 16):
        x = _inputs(rng, weights, rows)
        head.launch(device.put(x).ptr, rows)
        got = head.tokens(rows)
        logits = x.astype(np.float64) @ weights.T
        best = logits.max(axis=1)
        # Float32 sums may prefer another token only where two are equal to about their last bit.
        close = best - np.take_along_axis(logits, got[:, None], axis=1)[:, 0] <= 1e-5 * np.abs(logits).max(axis=1)
        assert close.all() and (got == logits.argmax(axis=1)).mean() > 0.9
        assert 1 <= head.left <= head.candidates <= rows * vocabulary
        checked += rows
    assert checked == 200


def test_the_lowest_of_equal_tokens_wins_and_every_run_gives_the_same(device):
    rng = np.random.default_rng(5)
    raw = _head(rng, 2000)
    raw[[1999, 700, 31]] = raw[1200]
    x = _inputs(rng, dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K)[1200:1201].astype(np.float64), 1) * 0
    x += dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K)[1200] * 50
    head, x_ptr = device.head(raw), device.put(np.repeat(x, 3, axis=0)).ptr
    for _ in range(5):
        head.launch(x_ptr, 3)
        assert head.tokens(3).tolist() == [31, 31, 31]


def test_without_room_for_all_candidates_the_caller_is_told(device, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "ROOM", 40)
    rng = np.random.default_rng(6)
    raw = _head(rng, 4096)
    head = device.head(raw, rows=2)
    head.launch(device.put(np.zeros((2, FEATURES), np.float32)).ptr, 2)  # Every token is as good as any other.
    assert head.tokens(2) is None and head.candidates == 2 * 4096
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float32)
    head.launch(device.put(weights[[9, 4000]] * 100).ptr, 2)
    assert head.tokens(2).tolist() == [9, 4000]


def test_the_bounds_hold_and_are_as_wide_as_the_theory_says(device):
    """The first bound is 6.5 deviations above the estimate. No product may come near it."""

    rng = np.random.default_rng(7)
    raw = _head(rng, 8192)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)
    head = device.head(raw)
    x = _inputs(rng, weights, 16)
    head.launch(device.put(x).ptr, 16)
    head.runtime.device_synchronize()
    upper, about = np.empty((16, 8192), np.float32), np.empty((8192, 4), np.float32)
    copy_device_to_host(host_array_ptr(upper), head._upper, upper.nbytes, runtime=head.runtime)
    copy_device_to_host(host_array_ptr(about), head._about, about.nbytes, runtime=head.runtime)
    mean = np.empty(FEATURES, np.float32)
    copy_device_to_host(host_array_ptr(mean), head._mean, mean.nbytes, runtime=head.runtime)
    length = np.linalg.norm(x - np.outer(x @ mean, mean), axis=1)
    deviation = np.outer(length, about[:, 2])
    distance = (upper - x.astype(np.float64) @ weights.T) / deviation
    assert abs(distance.mean() - 6.5) < 0.1 and 0.9 < distance.std() < 1.1
    assert distance.min() > 1.0


def test_sizes_that_do_not_fit_are_refused(device):
    raw = _head(np.random.default_rng(8), 64)
    with pytest.raises(ValueError, match="1 to 16"):
        module.ScreenedHead(device.put(raw).ptr, quant="gguf_q6_k", vocabulary=64, rows=17, runtime=device.runtime)
    head = device.head(raw, rows=2)
    with pytest.raises(ValueError, match="room for 2"):
        head.launch(device.put(np.zeros((3, FEATURES), np.float32)).ptr, 3)
