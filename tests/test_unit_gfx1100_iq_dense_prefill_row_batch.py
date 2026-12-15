"""Row slabs for the strict dense-IQ kernel.

Every slab is bit-identical by contract, so the choice is purely which one is
fastest. Above the decode batch the kernel is compute- and occupancy-bound and
four rows measure 16-22% faster than eight at every width screened, so the whole
prefill band uses four rows; the decode band keeps the single-read slab it was
measured with.
"""

from __future__ import annotations

import pytest

from hipengine.kernels.hip_gfx1100.quant.gguf_iq_dense import (
    _PREFILL_ROW_BATCH,
    _row_batch,
)


@pytest.mark.parametrize(
    ('rows', 'expected'),
    ((1, 1), (2, 2), (3, 4), (4, 4), (5, 8), (6, 8), (7, 8), (8, 8)),
)
def test_decode_band_keeps_the_single_read_slab(rows: int, expected: int) -> None:
    assert _row_batch(rows) == expected


@pytest.mark.parametrize('rows', (9, 16, 32, 39, 64, 80, 112, 136, 200, 256, 1024, 4096))
def test_prefill_band_uses_the_measured_slab(rows: int) -> None:
    assert _row_batch(rows) == _PREFILL_ROW_BATCH == 4


def test_bands_meet_at_the_decode_batch_boundary() -> None:
    assert _row_batch(8) == 8
    assert _row_batch(9) == 4
