"""The likeliest token from the sketch of an output head, against the products with the whole head."""

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_device_to_host, copy_host_to_device, free, host_array_ptr, malloc
from hipengine.kernels.hip_gfx1100.quant import gguf_screened_head as module
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from hipengine.quant.gguf_t16 import (
    repack_gguf_q6_k_tile16, repack_gguf_q6_k_tile16_qmicro_planar, unpack_gguf_q6_k_tile16,
    unpack_gguf_q6_k_tile16_qmicro_planar)


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


def _q6_rows(rng, vocabulary, features):
    """Q6_K rows of different lengths that share a direction, as those of a trained head do."""

    blocks = features // 256
    raw = rng.integers(0, 256, size=(vocabulary, blocks, 210), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(20, 60, size=(vocabulary, blocks, 16), dtype=np.int8).view(np.uint8)
    raw[..., 208:] = (rng.uniform(2e-5, 6e-5, size=(vocabulary, 1, 1)).astype(np.float16) *
                      np.ones((1, blocks, 1), np.float16)).view(np.uint8)
    common = rng.integers(0, 256, size=(blocks, 192), dtype=np.uint8)
    share = rng.random((vocabulary, blocks, 192)) < 0.15
    raw[..., :192] = np.where(share, common, raw[..., :192])
    return raw.reshape(vocabulary, -1)


def _q8_rows(rng, vocabulary, features):
    """The same in Q8_0."""

    codes, common = (np.clip(rng.normal(0, 45, (rows, features // 32, 32)), -127, 127).astype(np.int8)
                     for rows in (vocabulary, 1))
    raw = np.empty((vocabulary, features // 32, 34), np.uint8)
    raw[..., :2] = (rng.uniform(4e-4, 1.2e-3, (vocabulary, 1, 1)).astype(np.float16) *
                    np.ones((1, features // 32, 1), np.float16)).view(np.uint8)
    raw[..., 2:] = np.where(rng.random(codes.shape) < 0.15, common, codes).view(np.uint8)
    return raw.reshape(vocabulary, -1)


def _as_bf16(x):
    """The values in BF16, cut off, and exactly what they are then."""

    x = (np.ascontiguousarray(x).view(np.uint32) >> 16).astype(np.uint16)
    return x, (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


class _Blocks:
    """Rows in the blocks of a GGUF quant, with FP32 or BF16 inputs."""

    def __init__(self, quant, features, inputs="f32"):
        self.quant, self.features, self.inputs = quant, features, inputs
        self.input_type = np.uint16 if inputs == "bf16" else np.float32
        self.rows, self.kind = {"gguf_q6_k": (_q6_rows, GGMLQuantizationType.Q6_K),
                                "gguf_q8_0": (_q8_rows, GGMLQuantizationType.Q8_0)}[quant]

    def fits(self, vocabulary):
        return vocabulary

    def head(self, rng, vocabulary, same=None):
        raw = self.rows(rng, vocabulary, self.features)
        if same:
            raw[same[0]] = raw[same[1]]
        return raw

    def weights(self, raw):
        return dequantize_gguf_data(raw, self.kind).astype(np.float64)

    def input(self, x):
        """What the kernels read, and its exact values."""
        return _as_bf16(x) if self.inputs == "bf16" else (x, x.astype(np.float64))


class _Tiles(_Blocks):
    """Q6_K rows in tiles of 16, as the loader of Qwen3.5 and 3.6 packs them."""

    def __init__(self, quant, features, inputs="bf16"):
        super().__init__("gguf_q6_k", features, inputs)
        self.quant = quant
        self.pack, self.unpack = {
            "gguf_q6_k_t16_v1": (repack_gguf_q6_k_tile16, unpack_gguf_q6_k_tile16),
            "gguf_q6_k_t16_qmicro_planar_v1": (
                repack_gguf_q6_k_tile16_qmicro_planar, unpack_gguf_q6_k_tile16_qmicro_planar)}[quant]

    def fits(self, vocabulary):
        return (vocabulary + 15) // 16 * 16

    def head(self, rng, vocabulary, same=None):
        return self.pack(super().head(rng, vocabulary, same)[None]).tiles.reshape(vocabulary, -1)

    def weights(self, raw):
        return super().weights(self.unpack(raw.reshape(1, len(raw) // 16, self.features // 256, -1))[0])


class _BF16:
    quant = "bf16"

    def __init__(self, features, inputs="bf16"):
        self.features, self.inputs = features, inputs
        self.input_type = np.uint16 if inputs == "bf16" else np.float32

    def fits(self, vocabulary):
        return vocabulary

    def head(self, rng, vocabulary, same=None):
        common = rng.normal(size=self.features)
        rows = rng.normal(size=(vocabulary, self.features)) + 0.15 * common
        raw = _as_bf16((rows * rng.uniform(0.01, 0.03, size=(vocabulary, 1))).astype(np.float32))[0]
        if same:
            raw[same[0]] = raw[same[1]]
        return raw

    @staticmethod
    def weights(raw):
        return (raw.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

    input = _Blocks.input


Q6K = _Blocks("gguf_q6_k", 2048)
BLOCKS = (Q6K, _Blocks("gguf_q8_0", 2560), _Blocks("gguf_q6_k", 2048, "bf16"), _Blocks("gguf_q8_0", 2304),
          _Blocks("gguf_q8_0", 2816, "bf16"), _Blocks("gguf_q6_k", 5120, "bf16"), _Tiles("gguf_q6_k_t16_v1", 2048),
          _Tiles("gguf_q6_k_t16_qmicro_planar_v1", 5120), _Tiles("gguf_q6_k_t16_v1", 2560, "f32"))
KINDS = pytest.mark.parametrize(
    "kind", (*BLOCKS, _BF16(3072), _BF16(4096), _BF16(2560), _BF16(2400), _BF16(1792), _BF16(100), _BF16(3072, "f32")),
    ids=lambda kind: f"{kind.quant}-{kind.features}-{kind.inputs}")


class _Device:
    def __init__(self):
        self.runtime, self.buffers, self.heads = get_hip_runtime(), [], []

    def put(self, array):
        array = np.ascontiguousarray(array)
        self.buffers.append(malloc(array.nbytes, runtime=self.runtime))
        copy_host_to_device(self.buffers[-1], host_array_ptr(array), array.nbytes, runtime=self.runtime)
        return self.buffers[-1]

    def head(self, raw, rows=16, *, kind):
        self.heads.append(module.HeadSketch(
            self.put(raw).ptr, quant=kind.quant, features=kind.features, vocabulary=len(raw), runtime=self.runtime))
        self.heads.append(module.ScreenedHead(self.heads[-1], rows, inputs=kind.inputs))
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
    vocabulary = kind.fits(vocabulary)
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
        for token, row, listed in zip(got, logits, head.winners(rows), strict=True):
            assert listed.ids.tolist() == [token]
            np.testing.assert_allclose(listed.scores, row[listed.ids], rtol=0, atol=2e-5 * np.abs(row).max())
        checked += rows
    assert checked == 200


# Drafts use one deviation. These random heads have far more close calls than a trained one.
@pytest.mark.parametrize("deviations,share", ((3.0, 0.995), (module.ScreenedHead.DRAFT_DEVIATIONS, 0.9)))
@KINDS
@pytest.mark.parametrize("vocabulary", (9, 4096, 30011))
def test_the_shortlist_has_the_best_sixteen_in_order(device, kind, vocabulary, deviations, share, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "DRAFT_DEVIATIONS", deviations)
    rng = np.random.default_rng(vocabulary)
    vocabulary = kind.fits(vocabulary)
    raw = kind.head(rng, vocabulary)
    weights = kind.weights(raw)
    head, there, wanted = device.head(raw, kind=kind), 0, min(16, vocabulary)
    for rows in (1, 7, 28, 28, 28, 28):
        x, values_of_x = kind.input(_inputs(rng, weights, rows))
        ids, values = device.put(np.zeros((rows, 16), np.int32)), device.put(np.zeros((rows, 16), np.float32))
        head.shortlist(device.put(x).ptr, rows, ids.ptr, values.ptr)
        device.runtime.device_synchronize()
        got, logits = np.empty((rows, 16), np.int32), np.empty((rows, 16), np.float32)
        copy_device_to_host(host_array_ptr(got), ids, got.nbytes, runtime=device.runtime)
        copy_device_to_host(host_array_ptr(logits), values, logits.nbytes, runtime=device.runtime)
        exact = values_of_x @ weights.T
        got, logits = got[:, :wanted], logits[:, :wanted]
        # With one deviation a row may keep fewer tokens. The places after them have the lowest number.
        listed = logits > np.finfo(np.float32).min
        assert listed[:, 0].all() and (deviations == module.ScreenedHead.DRAFT_DEVIATIONS or listed.all())
        np.testing.assert_allclose(logits[listed], np.take_along_axis(exact, got, axis=1)[listed],
                                   rtol=0, atol=2e-5 * np.abs(exact).max())
        assert (np.diff(logits, axis=1) <= 0).all()
        best = np.argsort(-exact, axis=1, kind="stable")[:, :wanted]
        for row, places, others in zip(got, listed, best.tolist(), strict=True):
            assert len(set(row[places].tolist())) == places.sum()
            there += len(set(row[places].tolist()) & set(others))
    assert there > share * 120 * wanted


@KINDS
@pytest.mark.parametrize("vocabulary", (5, 4096, 30011))
def test_a_draw_gets_all_likely_tokens_and_the_weight_of_the_rest(device, kind, vocabulary, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "REACH", 2.0)  # These heads have many more tokens near the best one.
    rng = np.random.default_rng(vocabulary + 1)
    vocabulary = kind.fits(vocabulary)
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
    raw = Q6K.head(rng, 5000)
    head = device.head(raw, kind=Q6K)
    head.launch_draws(device.put(_inputs(rng, Q6K.weights(raw), 2)).ptr, [1.0, 1.0])
    assert head.shortlists() == [None, None]
    for wrong in ([], [0.0], [float("nan")], [1.0] * 17):
        with pytest.raises(ValueError):
            head.launch_draws(0, wrong)


def test_a_row_without_numbers_has_no_winner(device):
    rng = np.random.default_rng(9)
    raw = Q6K.head(rng, 5000)
    inputs = _inputs(rng, Q6K.weights(raw), 2)
    inputs[0] = np.nan
    head = device.head(raw, kind=Q6K)
    head.launch(device.put(inputs).ptr, 2)
    none, found = head.winners(2)
    assert none is None and found.ids.tolist() == [int((inputs[1] @ Q6K.weights(raw).T).argmax())]


@pytest.mark.parametrize("features", (3072, 4096, 2560, 1792, 100))
def test_products_have_the_bits_of_the_full_bf16_head(device, features):
    from hipengine.kernels.hip_gfx1100.linear.dense_gemv import dense_gemv_bf16_f32_out

    rng, kind, vocabulary = np.random.default_rng(features), _BF16(features), 3000
    vocabulary = kind.fits(vocabulary)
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


@KINDS
def test_a_shortlist_of_the_first_tokens_is_that_of_a_head_without_the_others(device, kind):
    rng = np.random.default_rng(8)
    raw = kind.head(rng, 8192)
    weights = kind.weights(raw)
    head, rows = device.head(raw, kind=kind), 5
    given, values_of_x = kind.input(_inputs(rng, weights, rows))
    x = device.put(given).ptr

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
    exact = values_of_x @ weights[:2048].T
    assert (first[:, 0] == exact.argmax(axis=1)).all()
    np.testing.assert_allclose(logits, np.take_along_axis(exact, first, axis=1), rtol=0, atol=2e-5 * np.abs(exact).max())
    for wrong in (0, 2047, 8224):
        with pytest.raises(ValueError, match="no shortlist of the first"):
            head.shortlist(x, rows, x, x, vocabulary=wrong)


@KINDS
def test_the_lowest_of_equal_tokens_wins_and_every_run_gives_the_same(device, kind):
    raw = kind.head(np.random.default_rng(5), 2000, same=([1999, 700, 31], 1200))
    x = kind.input(np.repeat(kind.weights(raw)[1200:1201] * 50, 3, axis=0).astype(np.float32))[0]
    head, x_ptr = device.head(raw, kind=kind), device.put(x).ptr
    for _ in range(5):
        head.launch(x_ptr, 3)
        assert head.tokens(3).tolist() == [31, 31, 31]


@KINDS
def test_without_room_for_all_candidates_the_caller_is_told(device, kind, monkeypatch):
    monkeypatch.setattr(module.ScreenedHead, "ROOM", 40)
    raw = kind.head(np.random.default_rng(6), 4096)
    head = device.head(raw, rows=2, kind=kind)
    head.launch(device.put(np.zeros((2, kind.features), kind.input_type)).ptr, 2)  # Every token is as good as any other.
    assert head.tokens(2) is None and head.candidates == 2 * 4096
    head.launch(device.put(kind.input((kind.weights(raw)[[9, 4000]] * 100).astype(np.float32))[0]).ptr, 2)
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
    head = device.head(Q6K.head(np.random.default_rng(8), 64), rows=2, kind=Q6K)
    with pytest.raises(ValueError, match="at least one"):
        module.ScreenedHead(head.sketch, 0)
    with pytest.raises(ValueError, match="room for 2"):
        head.launch(device.put(np.zeros((3, Q6K.features), np.float32)).ptr, 3)
    for quant, features in (("gguf_q6_k", 3072), ("gguf_q8_0", 2300), ("bf16", 0), ("bf16", 4097), ("q4", 2048)):
        with pytest.raises(ValueError, match="no screened head"):
            module.HeadSketch(head.sketch.weights_ptr, quant=quant, features=features, vocabulary=64)


@KINDS
@pytest.mark.parametrize("rows", [17, 40, 64])
def test_more_rows_than_a_part_give_the_tokens_of_the_whole_head(device, kind, rows):
    rng = np.random.default_rng(rows)
    raw = kind.head(rng, 4096)
    weights = kind.weights(raw)
    head = device.head(raw, rows=64, kind=kind)
    x, exact = kind.input(_inputs(rng, weights, rows))
    buffer = device.put(x)
    head.launch(buffer.ptr, rows)
    tokens = head.tokens(rows)
    np.testing.assert_array_equal(tokens, (exact @ weights.T).argmax(1))
    alone = []
    for first in range(0, rows, 16):
        count = min(16, rows - first)
        head.launch(buffer.ptr + first * x[0].nbytes, count)
        alone += head.tokens(count).tolist()
    assert tokens.tolist() == alone


@KINDS
@pytest.mark.parametrize("token_type", (np.int32, np.int64))
@pytest.mark.parametrize("room", (None, 40))
def test_tokens_on_the_device_are_right_with_and_without_room(device, kind, token_type, room, monkeypatch):
    """Without room for all that could win, the device computes the whole head itself."""

    if room:
        monkeypatch.setattr(module.ScreenedHead, "ROOM", room)
    rng = np.random.default_rng(11)
    raw = kind.head(rng, 4096)
    weights = kind.weights(raw)
    head = device.head(raw, rows=24, kind=kind)
    x, exact = kind.input(_inputs(rng, weights, 24))
    x[3] = 0  # Every token is as likely. The first one wins.
    exact[3] = 0
    given, logits = device.put(x).ptr, exact @ weights.T
    for rows in (1, 5, 24):
        tokens = device.put(np.full(rows + 1, -7, token_type))
        values = device.put(np.full(rows + 1, -7, np.float32))
        head.launch_tokens(given, rows, tokens.ptr, token_bytes=token_type().nbytes, values_ptr=values.ptr)
        device.runtime.device_synchronize()
        got, products = np.empty(rows + 1, token_type), np.empty(rows + 1, np.float32)
        for array, buffer in ((got, tokens), (products, values)):
            copy_device_to_host(host_array_ptr(array), buffer, array.nbytes, runtime=device.runtime)
        assert got[-1] == -7 and products[-1] == -7
        found = np.take_along_axis(logits[:rows], got[:-1, None], axis=1)[:, 0]
        slack = 1e-5 * np.abs(logits[:rows]).max(axis=1) + 1e-7
        assert (logits[:rows].max(axis=1) - found <= slack).all()
        assert (np.abs(products[:-1] - found) <= slack).all()
        assert rows <= 3 or got[3] == 0
        assert rows < 24 or (head.tokens(rows) is None) == bool(room)  # The equal row alone needs more room.


def test_tiles_need_whole_ones(device):
    kind = _Tiles("gguf_q6_k_t16_v1", 2048)
    with pytest.raises(ValueError, match="16 rows each"):
        module.HeadSketch(device.put(kind.head(np.random.default_rng(1), 64)).ptr, quant=kind.quant, vocabulary=60)
