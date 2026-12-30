"""The device's shortlist of a row of scores against NumPy."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import copy_host_array_to_device, free, malloc
from hipengine.kernels.hip_gfx1100.sampling.shortlist import ShortlistKernel


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="HIP runtime is not available")


@pytest.fixture(scope="module")
def runtime():
    return get_hip_runtime()


def _rows(rng, rows, vocabulary):
    scores = rng.standard_normal((rows, vocabulary)).astype(np.float32) * 2.5
    scores[np.arange(rows), rng.integers(vocabulary, size=rows)] = 15
    if rows > 1:
        scores[1, rng.integers(vocabulary, size=min(40, vocabulary))] = 15  # Ties.
        scores[1, rng.integers(vocabulary, size=vocabulary // 3)] = -np.inf
    return scores


@pytest.mark.parametrize("vocabulary", [1, 5, 2047, 2049, 65537, 248320])
@pytest.mark.parametrize("rows", [1, 3, 16])
def test_lists_and_weights_are_those_of_numpy(runtime, vocabulary, rows):
    rng = np.random.default_rng(vocabulary + rows)
    scores = _rows(rng, rows, vocabulary)
    temperatures = rng.uniform(0.2, 1.3, rows).round(2).tolist()
    buffer = malloc(scores.nbytes, runtime=runtime)
    kernel = ShortlistKernel(vocabulary, rows, runtime=runtime)
    try:
        copy_host_array_to_device(buffer, scores, runtime=runtime)
        lists, again = (kernel(buffer.ptr, temperatures) for _ in range(2))
        for row, temperature, got, repeated in zip(scores.astype(np.float64), temperatures, lists, again, strict=True):
            weights = np.exp((row - row.max()) / temperature)
            near = np.flatnonzero((row - row.max()) / temperature >= -kernel.MARGIN)
            near = near[np.lexsort((near, -row[near]))]
            if near.size > kernel.ROOM:
                assert got is None
                continue
            np.testing.assert_array_equal(got.ids, near)
            np.testing.assert_array_equal(got.scores, row[near])
            assert got.weight == pytest.approx(weights.sum(), rel=2e-6)
            assert (got.temperature, got.margin) == (temperature, kernel.MARGIN)
            assert repeated.weight == got.weight and np.array_equal(repeated.ids, got.ids)
    finally:
        kernel.close()
        free(buffer, runtime=runtime)


def test_a_flat_row_has_no_list_and_a_broken_one_is_an_error(runtime):
    kernel = ShortlistKernel(9000, 2, runtime=runtime)
    buffer = malloc(2 * 9000 * 4, runtime=runtime)
    try:
        scores = np.zeros((2, 9000), dtype=np.float32)
        scores[1, 7] = 30
        copy_host_array_to_device(buffer, scores, runtime=runtime)
        flat, sharp = kernel(buffer.ptr, (1.0, 1.0))
        assert flat is None and sharp.ids.tolist() == [7]
        scores[1, 9] = np.nan
        copy_host_array_to_device(buffer, scores, runtime=runtime)
        with pytest.raises(ValueError, match="not finite"):
            kernel(buffer.ptr, (1.0, 1.0))
    finally:
        kernel.close()
        free(buffer, runtime=runtime)
