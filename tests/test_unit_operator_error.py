"""The accuracy check must pass every correct kernel and no broken one, also through a BF16 output."""
import numpy as np
import pytest

from tests._quantized_operator import assert_integer_projection, assert_operator_error, bf16_rounding_distance


def _store(values):
    """FP32 to BF16, ties to even, and back."""

    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) << 16).astype(np.uint32).view(np.float32)


def _case(rng, rows, outputs, width=512):
    """An integer product: operands exact in float64, and FP32 sums of 128 lanes that a kernel would make."""

    x = rng.integers(-127, 128, (rows, width)) * rng.uniform(1e-3, 1e-2, (rows, 1)).astype(np.float32).astype(np.float64)
    w = rng.integers(-32, 32, (outputs, width)) * rng.uniform(1e-4, 1e-3, (outputs, 1)).astype(np.float32).astype(np.float64)
    terms = (x[:, None, :] * w[None]).reshape(rows, outputs, -1, 128)
    lanes = np.add.accumulate(terms.astype(np.float32), axis=2, dtype=np.float32)[:, :, -1]
    return x @ w.T, np.add.accumulate(lanes, axis=2, dtype=np.float32)[:, :, -1], terms


@pytest.mark.parametrize("rows,outputs", [(1, 32), (4, 64), (33, 256), (64, 1024)])
def test_correct_sums_pass_before_and_after_storage(rows, outputs):
    other_side = 0
    for seed in range(12):
        reference, sums, _ = _case(np.random.default_rng(seed), rows, outputs)
        assert_integer_projection(sums, reference)
        assert_integer_projection(_store(sums), reference, bf16=True)
        other_side += bool((_store(sums) != _store(reference)).any())
    if rows * outputs > 60_000:
        assert other_side  # The case that failed correct kernels: a value that rounds the other way.


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("fault", ["scale", "lost_terms", "shifted_output", "stale_row", "truncated"])
def test_broken_kernels_fail(fault, bf16):
    if fault == "truncated" and not bf16:
        pytest.skip("a fault of the store")
    reference, sums, terms = _case(np.random.default_rng(5), 33, 256)
    if fault == "scale":
        sums = sums * np.float32(1.0005)
    elif fault == "lost_terms":
        sums = sums - terms[:, :, 0, :4].sum(axis=-1).astype(np.float32)
    elif fault == "shifted_output":
        sums = np.roll(sums, 1, axis=1)
    elif fault == "stale_row":
        sums[7] = sums[6]
    stored = (sums.view(np.uint32) & 0xFFFF0000).view(np.float32) if fault == "truncated" else _store(sums)
    with pytest.raises(AssertionError):
        assert_integer_projection(stored if bf16 else sums, reference, bf16=bf16)


def test_distance_is_zero_for_every_sum_that_is_stored_as_the_value():
    values = _store(np.array([0.0, -0.0, 1.0, -1.0, 2.0, 3.1415, -1e-3, 65504.0, 1e-38, -2.5e20], dtype=np.float32))
    assert not bf16_rounding_distance(values, values).any()
    rng = np.random.default_rng(0)
    sums = (rng.normal(size=20_000) * 10.0 ** rng.uniform(-6, 6, 20_000)).astype(np.float32)
    assert not bf16_rounding_distance(_store(sums), sums.astype(np.float64)).any()
    # Below a power of two the steps are half as wide.
    np.testing.assert_allclose(bf16_rounding_distance(np.float32([1.0, 1.0]), [1 - 2.0**-8, 1 + 2.0**-7]), [2.0**-9, 2.0**-8])


def test_wide_bounds_still_compare_with_the_rounded_reference():
    reference = np.full((1, 4), 1.0)
    with pytest.raises(AssertionError):
        assert_operator_error(np.full((1, 4), 1.0 + 2.0**-7, np.float32), reference, bound=2e-3, bf16=True)
    with pytest.raises(AssertionError, match="not stored BF16"):
        assert_operator_error(np.full((1, 4), 1.0001, np.float32), reference, bound=1e-5, bf16=True)
