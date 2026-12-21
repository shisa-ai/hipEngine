"""Lossless 12-bit BF16 weight codec: packing, exceptions, and threshold."""

from __future__ import annotations

import numpy as np
import pytest

from hipengine.quant.bf16_12bit import (
    EXPONENT_WINDOW,
    PACKED_BYTES_PER_CHUNK,
    decode_bf16_12bit,
    encode_bf16_12bit,
    select_exponent_base,
)


def _clustered_bits(rows: int, cols: int, *, base: int = 60, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sign = rng.integers(0, 2, size=(rows, cols), dtype=np.uint16)
    exponent_high = (base + rng.integers(0, EXPONENT_WINDOW, size=(rows, cols))).astype(
        np.uint16
    )
    exponent_low = rng.integers(0, 2, size=(rows, cols), dtype=np.uint16)
    mantissa = rng.integers(0, 128, size=(rows, cols), dtype=np.uint16)
    low_byte = (exponent_low << 7) | mantissa
    high_byte = (sign << 7) | exponent_high
    return ((high_byte << 8) | low_byte).astype(np.uint16)


def test_all_bf16_bit_patterns_round_trip_bit_exactly() -> None:
    bits = np.arange(65536, dtype=np.uint32).astype(np.uint16).reshape(256, 256)
    coded = encode_bf16_12bit(bits, max_escape_fraction=1.0)
    assert coded is not None
    assert coded.packed.shape == (256, (256 // EXPONENT_WINDOW) * PACKED_BYTES_PER_CHUNK)
    assert coded.packed.nbytes == bits.size * 12 // 8
    decoded = decode_bf16_12bit(coded)
    np.testing.assert_array_equal(decoded, bits)
    assert coded.exception_count > 0


def test_random_bf16_bits_fall_back_under_the_escape_limit() -> None:
    bits = np.arange(65536, dtype=np.uint32).astype(np.uint16).reshape(256, 256)
    assert encode_bf16_12bit(bits) is None


def test_clustered_weights_pack_with_exact_exceptions() -> None:
    bits = _clustered_bits(16, 256)
    # Inject two out-of-window exponents, one below and one above.
    bits[2, 17] = np.uint16(0x2000)  # exponent high below the window
    bits[5, 200] = np.uint16(0x4401)  # exponent high above the window
    coded = encode_bf16_12bit(bits)
    assert coded is not None
    assert coded.base == 60
    assert coded.exception_count == 2
    assert coded.escape_fraction == pytest.approx(2 / bits.size)
    assert coded.packed.nbytes == bits.size * 3 // 2
    assert coded.exception_positions.tolist() == [17, 200]
    assert coded.exception_bits.tolist() == [0x2000, 0x4401]
    assert coded.exception_offsets.tolist() == [0, 0, 0, 1, 1, 1, 2] + [2] * 10
    assert coded.chunk_bitmap.shape == (16, 4)
    assert coded.chunk_bitmap[2, 0] == 1 << 2
    assert coded.chunk_bitmap[5, 3] == 1 << 1
    np.testing.assert_array_equal(decode_bf16_12bit(coded), bits)


def test_escape_threshold_accepts_and_rejects_both_sides() -> None:
    base = _clustered_bits(1, 2048)
    one_escape = base.copy()
    one_escape[0, 0] = np.uint16(0x1000)
    accepted = encode_bf16_12bit(one_escape)
    assert accepted is not None
    assert accepted.escape_fraction == pytest.approx(1 / 2048)
    np.testing.assert_array_equal(decode_bf16_12bit(accepted), one_escape)

    two_escapes = one_escape.copy()
    two_escapes[0, 2047] = np.uint16(0x1000)
    assert encode_bf16_12bit(two_escapes) is None

    wider = _clustered_bits(1, 4096)
    wider[0, 0] = np.uint16(0x1000)
    wider[0, 4095] = np.uint16(0x1000)
    accepted_wider = encode_bf16_12bit(wider)
    assert accepted_wider is not None
    assert accepted_wider.escape_fraction == pytest.approx(2 / 4096)


def test_non_chunk_multiple_geometry_is_not_packed() -> None:
    bits = _clustered_bits(2, 255)
    assert encode_bf16_12bit(bits) is None


def test_select_exponent_base_covers_the_best_window() -> None:
    bits = _clustered_bits(4, 256, base=40)
    base, escaped = select_exponent_base(bits)
    assert base == 40
    assert escaped == 0
