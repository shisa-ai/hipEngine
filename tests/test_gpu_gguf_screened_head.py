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


class _Q6K:
    quant, features = "gguf_q6_k", FEATURES
    head = staticmethod(_head)

    @staticmethod
    def weights(raw):
        return dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)

    @staticmethod
    def input(x):
        """What the kernels read, and its exact values."""
        return x, x.astype(np.float64)


class _BF16(_Q6K):
    quant = "bf16"

    def __init__(self, features):
        self.features = features

    def head(self, rng, vocabulary):
        common = rng.normal(size=self.features)
        rows = rng.normal(size=(vocabulary, self.features)) + 0.15 * common
        return self.input((rows * rng.uniform(0.01, 0.03, size=(vocabulary, 1))).astype(np.float32))[0]

    @staticmethod
    def weights(raw):
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    @classmethod
    def input(cls, x):
        x = (np.ascontiguousarray(x).view(np.uint32) >> 16).astype(np.uint16)
        return x, cls.weights(x)


KINDS = pytest.mark.parametrize("kind", (_Q6K(), _BF16(3072), _BF16(4096), _BF16(1792), _BF16(100)),
                                ids=lambda kind: f"{kind.quant}-{kind.features}")


class _Device:
    def __init__(self):
        self.runtime, self.buffers, self.heads = get_hip_runtime(), [], []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def head(self, raw, rows=16, kind=_Q6K):
        self.heads.append(module.HeadSketch(
            self.put(raw).ptr, quant=kind.quant, features=kind.features, vocabulary=len(raw), runtime=self.runtime))
        self.heads.append(module.ScreenedHead(self.heads[-1], rows))
        return self.heads[-1]


@pytest.fixture
def device():
    owner = _Device()
    yield owner
    for head in reversed(owner.heads):
        head.close()
        assert not head._buffers
    for buffer in owner.buffers:
        free(buffer, runtime=owner.runtime)


def _inputs(rng, weights, count):
    """Inputs that point to a token, more or less, and some that point nowhere."""

    chosen = weights[rng.integers(len(weights), size=count)]
    features = weights.shape[1]
    noise = rng.normal(size=(count, features)) * np.linalg.norm(chosen, axis=1, keepdims=True) / features**0.5
    return ((chosen * rng.choice([0.0, 0.15, 0.4, 2.0], size=(count, 1)) + noise) * 30).astype(np.float32)


@KINDS
@pytest.mark.parametrize("vocabulary", (5, 4096, 30011))
def test_the_screen_finds_the_token_of_the_whole_head(device, kind, vocabulary):
    rng = np.random.default_rng(vocabulary)
    raw = kind.head(rng, vocabulary)
    weights = kind.weights(raw)
    head, checked = device.head(raw, kind=kind), 0
    for rows in (*range(1, 17), 16, 16, 16, 16):
        x, exact = kind.input(_inputs(rng, weights, rows))
        head.launch(device.put(x).ptr, rows)
        got = head.tokens(rows)
        logits = exact @ weights.T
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
    raw = _head(rng, vocabulary)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)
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


@KINDS
@pytest.mark.parametrize("vocabulary", (5, 4096, 30011))
def test_a_draw_gets_all_likely_tokens_and_the_weight_of_the_rest(device, kind, vocabulary, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "REACH", 2.0)  # These heads have many more tokens near the best one.
    rng = np.random.default_rng(vocabulary + 1)
    raw = kind.head(rng, vocabulary)
    weights = kind.weights(raw)
    head, off, checked = device.head(raw, kind=kind), 0, 0
    for rows in (1, 2, 5, 16, 16, 16):
        temperatures = rng.choice([1e-7, 0.05, 0.3, 0.7, 1.0, 2.0], size=rows).tolist()
        x, exact = kind.input(_inputs(rng, weights, rows))
        given, logits = device.put(x).ptr, exact @ weights.T
        head.launch_draws(given, temperatures)
        found = head.shortlists()
        head.launch_draws(given, temperatures)
        for row, again, scores, temperature in zip(found, head.shortlists(), logits, temperatures, strict=True):
            if row is None:  # Without room for so many.
                assert again is None and (scores >= scores.max() - 2.1).sum() > 100
                continue
            slack, best = 2e-5 * np.abs(scores).max() + 1e-7, scores.max()
            np.testing.assert_allclose(row.scores, scores[row.ids], rtol=0, atol=slack)
            assert np.all(np.diff(row.scores) <= 0) and len(set(row.ids.tolist())) == len(row.ids)
            end = row.scores[0] - row.margin * temperature
            assert set(np.flatnonzero(scores >= end + slack)) <= set(row.ids.tolist()) <= set(np.flatnonzero(scores >= end - slack))
            assert row.margin * temperature >= min(10 * temperature, 2.0) * (1 - 1e-5) - slack
            assert (row.ids.tolist(), row.weight, row.error) == (again.ids.tolist(), again.weight, again.error)
            if temperature >= 0.05:
                weight, checked = np.exp((scores - best) / temperature).sum(), checked + 1
                off += abs(weight - row.weight) > row.error + 2 * slack / temperature * weight
    assert checked > 10 or vocabulary == 30011
    assert off <= 1


def test_a_draw_without_room_reads_the_whole_row(device, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "ROOM", 40)
    rng = np.random.default_rng(8)
    raw = _head(rng, 5000)
    head = device.head(raw)
    head.launch_draws(device.put(_inputs(rng, dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64), 2)).ptr, [1.0, 1.0])
    assert head.shortlists() == [None, None]
    for wrong in ([], [0.0], [float("nan")], [1.0] * 17):
        with pytest.raises(ValueError):
            head.launch_draws(0, wrong)


@pytest.mark.parametrize("features", (3072, 4096, 1792, 100))
def test_products_have_the_bits_of_the_full_bf16_head(device, features):
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import dense_gemv_bf16_f32_out

    rng, kind, vocabulary = np.random.default_rng(features), _BF16(features), 3000
    raw = kind.head(rng, vocabulary)
    x = kind.input(_inputs(rng, kind.weights(raw), 16))[0]
    head, given = device.head(raw, kind=kind), device.put(x).ptr
    ids, values = device.put(np.zeros((16, 16), np.int32)), device.put(np.zeros((16, 16), np.float32))
    full = device.put(np.zeros((16, vocabulary), np.float32))
    head.shortlist(given, 16, ids.ptr, values.ptr)
    for row in range(16):
        dense_gemv_bf16_f32_out(given + row * features * 2, head.sketch.weights_ptr, full.ptr + row * vocabulary * 4,
                                1, features, vocabulary, runtime=device.runtime)
    device.runtime.device_synchronize()
    got, products, logits = np.empty((16, 16), np.int32), np.empty((16, 16), np.float32), np.empty((16, vocabulary), np.float32)
    for array, buffer in ((got, ids), (products, values), (logits, full)):
        copy_device_to_host(host_array_ptr(array), buffer, array.nbytes, runtime=device.runtime)
    np.testing.assert_array_equal(products, np.take_along_axis(logits, got, axis=1))
    head.launch(given, 16)
    assert head.tokens(16).tolist() == logits.argmax(axis=1).tolist()


def test_a_shortlist_of_the_first_tokens_is_that_of_a_head_without_the_others(device):
    rng = np.random.default_rng(8)
    raw = _head(rng, 8192)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)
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

    values = np.empty((rows, 2048), np.float32)
    copy_device_to_host(host_array_ptr(values), DeviceBuffer(ptr, values.nbytes), values.nbytes, runtime=device.runtime)
    return values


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


@KINDS
def test_the_bounds_hold_and_are_as_wide_as_the_theory_says(device, kind):
    """The first bound is 6.5 deviations above the estimate. No product may come near it."""

    rng = np.random.default_rng(7)
    raw = kind.head(rng, 8192)
    weights = kind.weights(raw)
    head = device.head(raw, kind=kind)
    given, x = kind.input(_inputs(rng, weights, 16))
    head.launch(device.put(given).ptr, 16)
    head.runtime.device_synchronize()
    upper, about = np.empty((16, 8192), np.float32), np.empty((8192, 4), np.float32)
    copy_device_to_host(host_array_ptr(upper), head._upper, upper.nbytes, runtime=head.runtime)
    copy_device_to_host(host_array_ptr(about), head.sketch._buffers[2], about.nbytes, runtime=head.runtime)
    mean = np.empty(kind.features, np.float32)
    copy_device_to_host(host_array_ptr(mean), head.sketch._mean, mean.nbytes, runtime=head.runtime)
    length = np.linalg.norm(x - np.outer(x @ mean, mean), axis=1)
    deviation = np.outer(length, about[:, 2])
    distance = (upper - x @ weights.T) / deviation
    assert abs(distance.mean() - 6.5) < 0.1 and 0.9 < distance.std() < 1.1
    assert distance.min() > 1.0


def test_sizes_that_do_not_fit_are_refused(device):
    raw = _head(np.random.default_rng(8), 64)
    head = device.head(raw, rows=2)
    with pytest.raises(ValueError, match="at least one"):
        module.ScreenedHead(head.sketch, 0)
    with pytest.raises(ValueError, match="room for 2"):
        head.launch(device.put(np.zeros((3, FEATURES), np.float32)).ptr, 3)
    for quant, features in (("gguf_q6_k", 3072), ("bf16", 0), ("bf16", 4097), ("q4", 2048)):
        with pytest.raises(ValueError, match="no screened head"):
            module.HeadSketch(head.sketch.weights_ptr, quant=quant, features=features, vocabulary=64)


@pytest.mark.parametrize("rows", [17, 40, 64])
def test_more_rows_than_a_part_give_the_tokens_of_the_whole_head(device, rows):
    rng = np.random.default_rng(rows)
    raw = _head(rng, 4096)
    weights = dequantize_gguf_data(raw, GGMLQuantizationType.Q6_K).astype(np.float64)
    head = device.head(raw, rows=64)
    x = _inputs(rng, weights, rows)
    buffer = device.put(x)
    head.launch(buffer.ptr, rows)
    tokens = head.tokens(rows)
    np.testing.assert_array_equal(tokens, (x.astype(np.float64) @ weights.T).argmax(1))
    alone = []
    for first in range(0, rows, 16):
        count = min(16, rows - first)
        head.launch(buffer.ptr + first * FEATURES * 4, count)
        alone += head.tokens(count).tolist()
    assert tokens.tolist() == alone
