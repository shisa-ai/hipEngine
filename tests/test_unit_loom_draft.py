"""The small-row drafter changes storage, not the Q8 quantizer."""
import numpy as np
import pytest

from hipengine.kernels.hip_gfx1100.quant.loom_draft import supports
from hipengine.quant.gguf_t16 import repack_gguf_q8_0_tile16
from hipengine.speculative.dflash2_native import _quantize_q8_0_raw, _quantize_q8_0_tiles


def test_draft_storage():
    w = np.random.default_rng(42).normal(size=(32, 128))
    raw = _quantize_q8_0_raw(w)
    assert raw.shape == (32, 136) and raw.flags.c_contiguous
    np.testing.assert_array_equal(repack_gguf_q8_0_tile16(raw).tiles, _quantize_q8_0_tiles(w))


@pytest.mark.parametrize('rows,k,n,ok', [(0, 128, 16, False), (1, 128, 16, True),
    (7, 2048, 6144, True), (8, 16384, 262144, True), (9, 128, 16, False),
    (4, 64, 16, False), (4, 192, 16, False), (4, 16512, 16, False), (4, 128, 262152, False)])
def test_draft_geometry(rows, k, n, ok):
    assert supports(rows, k, n) is ok
