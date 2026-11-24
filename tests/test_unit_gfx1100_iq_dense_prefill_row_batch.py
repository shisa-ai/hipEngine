"""Prefill-width row slabs for the strict dense-IQ kernel.

Every slab is bit-identical by contract, so the choice is purely which one is
fastest. At prefill widths the kernel is compute- and occupancy-bound, and R=4
measures 21.6-21.9% faster than R=8 on the pinned tensor, so the prefill band
uses R=4 while the decode band keeps the single-read slab.
"""

from __future__ import annotations

import pytest

from hipengine.kernels.hip_gfx1100.quant.gguf_iq_dense import (
    _PREFILL_ROW_BATCH,
    _PREFILL_ROW_BATCH_MIN_ROWS,
    _row_batch,
)


@pytest.mark.parametrize(
    ('rows', 'expected'),
    ((1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (7, 8), (8, 8), (9, 8), (32, 8), (80, 8), (127, 8)),
)
def test_decode_band_keeps_the_single_read_slab(rows: int, expected: int) -> None:
    assert _row_batch(rows) == expected


@pytest.mark.parametrize('rows', (128, 136, 200, 256, 1024, 4096))
def test_prefill_band_uses_the_measured_slab(rows: int) -> None:
    assert _row_batch(rows) == _PREFILL_ROW_BATCH == 4


def test_prefill_threshold_is_the_measured_boundary() -> None:
    assert _PREFILL_ROW_BATCH_MIN_ROWS == 128
    assert _row_batch(_PREFILL_ROW_BATCH_MIN_ROWS - 1) == 8
    assert _row_batch(_PREFILL_ROW_BATCH_MIN_ROWS) == 4
