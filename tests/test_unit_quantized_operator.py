"""Check the integer projection oracle without loading a GPU test module."""

import numpy as np
import pytest

from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from tests._gguf_synthetic_weights import make_q4_k_weight, make_q5_k_weight, make_q6_k_weight
from tests._quantized_operator import assert_integer_projection, mmq_reference, source_iq_activations


@pytest.mark.parametrize('planes', [1, 2])
def test_iq_producer_uses_stored_scales_and_rounds_ties_away(planes):
    x = np.zeros((2, 128), dtype=np.float32)
    x[0, :3] = [127, 0.5, -0.5]
    x[0, 32] = 1
    result = source_iq_activations(x, planes=planes)
    np.testing.assert_array_equal(result[1], 0)
    if planes == 1:
        np.testing.assert_array_equal(result[0, :3], [127, 1, -1])
        assert result[0, 32] == 127 * float(np.float16(1 / 127))
    else:
        np.testing.assert_allclose(result, x, atol=1e-7)


@pytest.mark.parametrize('storage', ['d4', 'q8_1'])
def test_plain_and_residual_quantization_use_the_declared_scale(storage):
    from tests._quantized_operator import quantized_rows
    x = np.zeros((2, 64), dtype=np.float32)
    x[0, :4] = [127, .5, -.5, 0]
    x[0, 32] = 1
    scale = float(np.float16(1 / 127)) if storage == 'q8_1' else float(np.float32(1 / 127))
    first = quantized_rows(x, storage=storage, planes=1)
    np.testing.assert_array_equal(first[0, :4], [127, 1, -1, 0])
    assert first[0, 32] == 127 * scale
    np.testing.assert_array_equal(first[1], 0)
    residual = quantized_rows(x, storage=storage, planes=2)
    np.testing.assert_allclose(residual, x, atol=2e-4)
    with pytest.raises(ValueError):
        quantized_rows(x, storage='other', planes=1)


@pytest.mark.parametrize('f16', [False, True])
def test_selected_product_preserves_lane_order_and_expands_shared_inputs(f16):
    from tests._quantized_operator import selected_product
    qtype = GGMLQuantizationType.Q5_K
    raw = make_q5_k_weight(4, 256).reshape(2, 2, -1)
    x = np.random.default_rng(7).normal(size=(2, 256))
    selected = np.array([1, 0, 1, 1])
    expected = []
    for i, expert in enumerate(selected):
        w = dequantize_gguf_data(raw[expert], qtype)
        row = x[i // 2]
        if f16:
            w, row = w.astype(np.float16), row.astype(np.float16)
        expected.append(w.astype(np.float64) @ row.astype(np.float64))
    np.testing.assert_allclose(selected_product(x, raw, selected, qtype, f16=f16), expected)
    with pytest.raises(AssertionError):
        selected_product(x, raw, [-1, 0], qtype)
    with pytest.raises(AssertionError):
        selected_product(x, raw, [1, 0, 1], qtype)


@pytest.mark.parametrize('threads', [32, 64, 128])
def test_selected_q5_accumulation_can_land_on_a_bf16_midpoint(threads):
    from tests._quantized_operator import quantized_rows, selected_product, selected_q5_accumulators

    # The first input and column 388 of the synthetic T16 down projection.
    bits = np.random.default_rng(20260629).normal(0, 0.1, (1, 512)).astype(np.float32).view(np.uint32)
    x = ((bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)).view(np.float32)
    packed = quantized_rows(x, storage='q8_1', planes=1)
    weights = make_q5_k_weight(389, 512)[-2:].reshape(2, 1, -1)
    selected = np.array([1, 0])
    exact = selected_product(packed, weights, selected, GGMLQuantizationType.Q5_K)
    fused, split = selected_q5_accumulators(packed, weights, selected, threads=threads)
    for accumulator in (fused, split):
        assert_integer_projection(accumulator, exact)
    if threads == 64:
        assert fused[0, 0] == -15.46875 < exact[0, 0]
        # The sum is stored one step away from the rounded reference, and both are right.
        for reference in (fused[:1], exact[:1]):
            assert_integer_projection([[-15.5]], reference, bf16=True)
            with pytest.raises(AssertionError):
                assert_integer_projection([[-15.5625]], reference, bf16=True)


def test_projection_measures_math_instead_of_token_rank():
    reference = np.array([[1.0, 1.000001]], dtype=np.float64)
    assert_integer_projection(reference[:, ::-1], reference)
    # A constant offset preserves both softmax and top-1 but breaks the dot.
    with pytest.raises(AssertionError, match="max_abs"):
        assert_integer_projection(reference + 1, reference)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_projection_rejects_nonfinite_inputs_on_either_side(bad):
    with pytest.raises(AssertionError):
        assert_integer_projection([[bad]], [[1.0]])
    with pytest.raises(AssertionError):
        assert_integer_projection([[1.0]], [[bad]])


def test_projection_checks_shape_and_zero_reference():
    assert_integer_projection([[0.0]], [[0.0]])
    with pytest.raises(AssertionError):
        assert_integer_projection([[1e-12]], [[0.0]])
    with pytest.raises(AssertionError):
        assert_integer_projection([[1.0]], [[1.0, 1.0]])
    with pytest.raises(AssertionError):
        assert_integer_projection([], [])


def test_projection_rounds_only_the_reference_at_a_bf16_store():
    reference = np.array([[1.003, 1.004]], dtype=np.float64)
    stored = np.array([[1.0, 1.0078125]])
    assert_integer_projection(stored, reference, bf16=True)
    with pytest.raises(AssertionError):
        assert_integer_projection(stored, reference)
    with pytest.raises(AssertionError):
        assert_integer_projection(reference, reference, bf16=True)


@pytest.mark.parametrize("width", [144, 160, 192, 352])
@pytest.mark.parametrize("quant", ["q4", "q5", "q6"])
def test_mmq_oracle_uses_the_stored_minimum_correction(width, quant):
    # One nonzero quant in each group, with a deliberately different raw sum.
    packed = np.zeros((2, 4, width), dtype=np.uint8)
    groups = 4 if width <= 160 else 8
    if width == 144:
        packed[..., :16].view(np.float16).reshape(2, 4, 4, 2)[:] = [0.5, 2]
    else:
        packed[..., :4 * groups].view(np.float32)[:] = 0.5
        packed[..., 4 * groups:8 * groups].view(np.float32)[:] = 2
    start = width - 128
    if width == 352:
        start = 96
        packed[..., 32:64].view(np.float32)[:] = 0.25
        packed[..., 64:96].view(np.float32)[:] = 2
        packed[..., 224::16] = 1
    step = 128 // groups
    packed[..., start:start + 128:step] = 3
    packed[1] = 0
    value = 1.75 if width == 352 else 1.5
    make_weight = {"q4": make_q4_k_weight, "q5": make_q5_k_weight, "q6": make_q6_k_weight}[quant]
    weight = make_weight(3, 512)
    qtype = GGMLQuantizationType[quant.upper() + "_K"]
    decoded = dequantize_gguf_data(weight, qtype).astype(np.float64)
    expected = value * decoded[:, ::step].sum(axis=1)
    if quant != "q6":
        # The fixture visits every code in each group, including q=0.
        minimum_term = decoded.reshape(3, -1, 32).min(axis=-1)
        expected += (2 - value) * (32 // step) * minimum_term.sum(axis=1)
    actual = mmq_reference(packed, weight, quant=quant)
    np.testing.assert_array_equal(actual, np.stack([expected, np.zeros(3)]))
