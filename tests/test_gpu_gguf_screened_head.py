"""The likeliest token from the sketch of an output head, against the products with the whole head."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_screened_head as module
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

KINDS = [("gguf_q6_k", 2048), ("gguf_q8_0", 2560), ("gguf_q8_0", 2048), ("gguf_q6_k", 2560)]


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _q6_rows(rng, vocabulary, width):
    """Q6_K rows of different lengths that share a direction, as those of a trained head do."""

    blocks = width // 256
    raw = rng.integers(0, 256, size=(vocabulary, blocks, 210), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(20, 60, size=(vocabulary, blocks, 16), dtype=np.int8).view(np.uint8)
    raw[..., 208:] = (rng.uniform(2e-5, 6e-5, size=(vocabulary, 1, 1)).astype(np.float16) *
                      np.ones((1, blocks, 1), np.float16)).view(np.uint8)
    common = rng.integers(0, 256, size=(blocks, 192), dtype=np.uint8)
    share = rng.random((vocabulary, blocks, 192)) < 0.15
    raw[..., :192] = np.where(share, common, raw[..., :192])
    return raw.reshape(vocabulary, blocks * 210)


def _q8_rows(rng, vocabulary, width):
    """The same in Q8_0."""

    codes = np.clip(rng.normal(0, 45, (vocabulary, width // 32, 32)), -127, 127).astype(np.int8)
    common = np.clip(rng.normal(0, 45, (width // 32, 32)), -127, 127).astype(np.int8)
    raw = np.empty((vocabulary, width // 32, 34), np.uint8)
    raw[..., :2] = (rng.uniform(4e-4, 1.2e-3, (vocabulary, 1, 1)).astype(np.float16) *
                    np.ones((1, width // 32, 1), np.float16)).view(np.uint8)
    raw[..., 2:] = np.where(rng.random(codes.shape) < 0.15, common, codes).view(np.uint8)
    return raw.reshape(vocabulary, -1)


class _Device:
    def __init__(self, quant, width):
        self.quant, self.width = quant, width
        self.runtime, self.buffers, self.heads = get_hip_runtime(), [], []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def raw(self, rng, vocabulary):
        return (_q6_rows if self.quant == "gguf_q6_k" else _q8_rows)(rng, vocabulary, self.width)

    def dense(self, raw):
        kind = GGMLQuantizationType.Q6_K if self.quant == "gguf_q6_k" else GGMLQuantizationType.Q8_0
        return dequantize_gguf_data(raw, kind)

    def head(self, raw, rows=16):
        self.heads.append(module.HeadSketch(
            self.put(raw).ptr, quant=self.quant, width=self.width, vocabulary=len(raw), runtime=self.runtime))
        self.heads.append(module.ScreenedHead(self.heads[-1], rows))
        return self.heads[-1]


@pytest.fixture(params=KINDS, ids=lambda kind: f"{kind[0]}-{kind[1]}")
def device(request):
    owner = _Device(*request.param)
    yield owner
    for head in reversed(owner.heads):
        head.close()
        assert not head._buffers
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


def _inputs(rng, weights, count):
    """Inputs that point to a token, more or less, and some that point nowhere."""

    chosen = weights[rng.integers(len(weights), size=count)]
    noise = rng.normal(size=(count, weights.shape[1])) * np.linalg.norm(chosen, axis=1, keepdims=True) / weights.shape[1]**0.5
    return ((chosen * rng.choice([0.0, 0.15, 0.4, 2.0], size=(count, 1)) + noise) * 30).astype(np.float32)


@pytest.mark.parametrize("vocabulary", (5, 4096, 30011))
def test_the_screen_finds_the_token_of_the_whole_head(device, vocabulary):
    rng = np.random.default_rng(vocabulary)
    raw = device.raw(rng, vocabulary)
    weights = device.dense(raw).astype(np.float64)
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


# Drafts use one deviation. These random heads have far more close calls than a trained one.
@pytest.mark.parametrize("deviations,share", ((3.0, 0.995), (module.ScreenedHead.DRAFT_DEVIATIONS, 0.9)))
@pytest.mark.parametrize("vocabulary", (9, 4096, 30011))
def test_the_shortlist_has_the_best_sixteen_in_order(device, vocabulary, deviations, share, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "DRAFT_DEVIATIONS", deviations)
    rng = np.random.default_rng(vocabulary)
    raw = device.raw(rng, vocabulary)
    weights = device.dense(raw).astype(np.float64)
    head, there, wanted = device.head(raw), 0, min(16, vocabulary)
    for rows in (1, 7, 28, 28, 28, 28):
        x = _inputs(rng, weights, rows)
        ids, values = device.put(np.zeros((rows, 16), np.int32)), device.put(np.zeros((rows, 16), np.float32))
        head.shortlist(device.put(x).ptr, rows, ids.ptr, values.ptr)
        device.runtime.device_synchronize()
        got, logits = np.empty((rows, 16), np.int32), np.empty((rows, 16), np.float32)
        copy_device_to_host(host_array_ptr(got), ids, got.nbytes, runtime=device.runtime)
        copy_device_to_host(host_array_ptr(logits), values, logits.nbytes, runtime=device.runtime)
        exact = x.astype(np.float64) @ weights.T
        got, logits = got[:, :wanted], logits[:, :wanted]
        np.testing.assert_allclose(logits, np.take_along_axis(exact, got, axis=1), rtol=0, atol=2e-5 * np.abs(exact).max())
        assert (np.diff(logits, axis=1) <= 0).all() and all(len(set(row)) == wanted for row in got.tolist())
        best = np.argsort(-exact, axis=1, kind="stable")[:, :wanted]
        there += sum(len(set(a) & set(b)) for a, b in zip(got.tolist(), best.tolist(), strict=True))
    assert there > share * 120 * wanted


def test_a_shortlist_of_the_first_tokens_is_that_of_a_head_without_the_others(device):
    rng = np.random.default_rng(8)
    raw = device.raw(rng, 8192)
    weights = device.dense(raw).astype(np.float64)
    head, rows = device.head(raw), 5
    x = device.put(_inputs(rng, weights, rows)).ptr

    def listed(**how):
        ids, values = device.put(np.zeros((rows, 16), np.int32)), device.put(np.zeros((rows, 16), np.float32))
        head.shortlist(x, rows, ids.ptr, values.ptr, **how)
        device.runtime.device_synchronize()
        got, logits = np.empty((rows, 16), np.int32), np.empty((rows, 16), np.float32)
        copy_device_to_host(host_array_ptr(got), ids, got.nbytes, runtime=device.runtime)
        copy_device_to_host(host_array_ptr(logits), values, logits.nbytes, runtime=device.runtime)
        return got, logits

    first, logits = listed(vocabulary=2048)
    assert first.max() < 2048 <= listed()[0].max()
    exact = (x_rows := _read(device, x, rows)).astype(np.float64) @ weights[:2048].T
    assert x_rows.any() and (first[:, 0] == exact.argmax(axis=1)).all()
    np.testing.assert_allclose(logits, np.take_along_axis(exact, first, axis=1), rtol=0, atol=2e-5 * np.abs(exact).max())
    for wrong in (0, 2047, 8224):
        with pytest.raises(ValueError, match="no shortlist of the first"):
            head.shortlist(x, rows, x, x, vocabulary=wrong)


def _read(device, ptr, rows):
    from hipengine.core.memory import DeviceBuffer

    values = np.empty((rows, device.width), np.float32)
    copy_device_to_host(host_array_ptr(values), DeviceBuffer(ptr, values.nbytes), values.nbytes, runtime=device.runtime)
    return values


def test_the_lowest_of_equal_tokens_wins_and_every_run_gives_the_same(device):
    rng = np.random.default_rng(5)
    raw = device.raw(rng, 2000)
    raw[[1999, 700, 31]] = raw[1200]
    x = _inputs(rng, device.dense(raw)[1200:1201].astype(np.float64), 1) * 0
    x += device.dense(raw)[1200] * 50
    head, x_ptr = device.head(raw), device.put(np.repeat(x, 3, axis=0)).ptr
    for _ in range(5):
        head.launch(x_ptr, 3)
        assert head.tokens(3).tolist() == [31, 31, 31]


def test_without_room_for_all_candidates_the_caller_is_told(device, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "ROOM", 40)
    rng = np.random.default_rng(6)
    raw = device.raw(rng, 4096)
    head = device.head(raw, rows=2)
    head.launch(device.put(np.zeros((2, device.width), np.float32)).ptr, 2)  # Every token is as good as any other.
    assert head.tokens(2) is None and head.candidates == 2 * 4096
    weights = device.dense(raw).astype(np.float32)
    head.launch(device.put(weights[[9, 4000]] * 100).ptr, 2)
    assert head.tokens(2).tolist() == [9, 4000]


def test_the_bounds_hold_and_are_as_wide_as_the_theory_says(device):
    """The first bound is 6.5 deviations above the estimate. No product may come near it."""

    rng = np.random.default_rng(7)
    raw = device.raw(rng, 8192)
    weights = device.dense(raw).astype(np.float64)
    head = device.head(raw)
    x = _inputs(rng, weights, 16)
    head.launch(device.put(x).ptr, 16)
    head.runtime.device_synchronize()
    upper, about = np.empty((16, 8192), np.float32), np.empty((8192, 4), np.float32)
    copy_device_to_host(host_array_ptr(upper), head._upper, upper.nbytes, runtime=head.runtime)
    copy_device_to_host(host_array_ptr(about), head.sketch._buffers[2], about.nbytes, runtime=head.runtime)
    mean = np.empty(device.width, np.float32)
    copy_device_to_host(host_array_ptr(mean), head.sketch._mean, mean.nbytes, runtime=head.runtime)
    length = np.linalg.norm(x - np.outer(x @ mean, mean), axis=1)
    deviation = np.outer(length, about[:, 2])
    distance = (upper - x.astype(np.float64) @ weights.T) / deviation
    assert abs(distance.mean() - 6.5) < 0.1 and 0.9 < distance.std() < 1.1
    assert distance.min() > 1.0


def test_sizes_that_do_not_fit_are_refused(device):
    raw = device.raw(np.random.default_rng(8), 64)
    head = device.head(raw, rows=2)
    with pytest.raises(ValueError, match="at least one"):
        module.ScreenedHead(head.sketch, 0)
    with pytest.raises(ValueError, match="room for 2"):
        head.launch(device.put(np.zeros((3, device.width), np.float32)).ptr, 3)


@pytest.mark.parametrize("rows", [17, 40, 64])
def test_more_rows_than_a_part_give_the_tokens_of_the_whole_head(device, rows):
    rng = np.random.default_rng(rows)
    raw = device.raw(rng, 4096)
    weights = device.dense(raw).astype(np.float64)
    head = device.head(raw, rows=64)
    x = _inputs(rng, weights, rows)
    buffer = device.put(x)
    head.launch(buffer.ptr, rows)
    tokens = head.tokens(rows)
    np.testing.assert_array_equal(tokens, (x.astype(np.float64) @ weights.T).argmax(1))
    alone = []
    for first in range(0, rows, 16):
        count = min(16, rows - first)
        head.launch(buffer.ptr + first * device.width * 4, count)
        alone += head.tokens(count).tolist()
    assert tokens.tolist() == alone
