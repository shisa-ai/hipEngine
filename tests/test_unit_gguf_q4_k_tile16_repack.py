from __future__ import annotations

import numpy as np
import pytest

from hipengine.quant.gguf_q4_k import (
    GGUF_Q4_K_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_COLS,
    GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_LITE_META_OFFSET,
    GGUF_Q4_K_TILE16_LITE_Q_OFFSET,
    GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES,
    GGUF_Q4_K_TILE16_QMICRO_META_OFFSET,
    GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET,
    interleave_gguf_q4_k_tile16_dual,
    quantize_gguf_q4_k,
    repack_gguf_q4_k_pack8,
    repack_gguf_q4_k_tile16,
    repack_gguf_q4_k_tile16_lite,
    repack_gguf_q4_k_tile16_qmicro,
    unpack_gguf_q4_k_tile16,
    unpack_gguf_q4_k_tile16_dual,
    unpack_gguf_q4_k_tile16_lite,
    unpack_gguf_q4_k_tile16_qmicro,
)


def _raw_q4_k_bytes(*, experts: int, out_features: int, blocks_per_row: int) -> np.ndarray:
    rng = np.random.default_rng(1234 + experts * 17 + out_features + blocks_per_row)
    raw = rng.integers(
        0,
        256,
        size=(experts, out_features, blocks_per_row * GGUF_Q4_K_BLOCK_BYTES),
        dtype=np.uint8,
    )
    # Force d/dmin to finite ordinary fp16 values so future decode tests do not
    # accidentally depend on NaN payload behavior. The bit-exact roundtrip would
    # work with arbitrary bytes, but finite metadata is a better fixture.
    blocks = raw.reshape(experts, out_features, blocks_per_row, GGUF_Q4_K_BLOCK_BYTES)
    d = np.full((experts, out_features, blocks_per_row), 0.125, dtype=np.float16).view(np.uint8)
    dmin = np.full((experts, out_features, blocks_per_row), 0.25, dtype=np.float16).view(np.uint8)
    blocks[..., 0:2] = d.reshape(experts, out_features, blocks_per_row, 2)
    blocks[..., 2:4] = dmin.reshape(experts, out_features, blocks_per_row, 2)
    return raw


def test_q4_k_tile16_repack_roundtrips_raw_bytes_exactly() -> None:
    raw = _raw_q4_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q4_k_tile16(raw)
    restored = unpack_gguf_q4_k_tile16(packed)

    assert packed.tiles.shape == (3, 2, 2, GGUF_Q4_K_TILE16_BLOCK_BYTES)
    assert packed.experts == 3
    assert packed.out_features == 32
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)


def test_q4_k_tile16_column_major_roundtrips_raw_bytes_exactly() -> None:
    raw = _raw_q4_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q4_k_tile16(raw, column_major=True)
    restored = unpack_gguf_q4_k_tile16(packed, column_major=True)

    assert packed.tiles.shape == (3, 2, 2, GGUF_Q4_K_TILE16_BLOCK_BYTES)
    np.testing.assert_array_equal(restored, raw)


def test_q4_k_tile16_column_major_is_a_q_region_permutation_only() -> None:
    """The K-major repack moves only Q-region bytes, and one lane's K tile is contiguous.

    Every byte outside the Q region is untouched, the Q region is the same
    multiset of bytes, and the byte for (byte column ``p``, K value ``k``) sits
    at ``p * 16 + (k % 16)`` inside its 128-byte K tile -- which is what lets a
    decode lane read its sixteen K values with one 128-bit load.
    """

    from hipengine.quant.gguf_q4_k import (
        GGUF_Q4_K_SUBBLOCK,
        GGUF_Q4_K_SUBBLOCKS,
        GGUF_Q4_K_TILE16_Q_OFFSET,
    )

    raw = _raw_q4_k_bytes(experts=2, out_features=16, blocks_per_row=2)
    row_major = repack_gguf_q4_k_tile16(raw).tiles
    column_major = repack_gguf_q4_k_tile16(raw, column_major=True).tiles

    np.testing.assert_array_equal(
        column_major[..., :GGUF_Q4_K_TILE16_Q_OFFSET],
        row_major[..., :GGUF_Q4_K_TILE16_Q_OFFSET],
    )
    np.testing.assert_array_equal(
        np.sort(column_major[..., GGUF_Q4_K_TILE16_Q_OFFSET:], axis=-1),
        np.sort(row_major[..., GGUF_Q4_K_TILE16_Q_OFFSET:], axis=-1),
    )

    # Row-major stores (k, p) at k * 8 + p inside a sub-block's 256 bytes.
    # K-major stores (k, p) at (k // 16) * 128 + p * 16 + (k % 16).
    row = row_major[..., GGUF_Q4_K_TILE16_Q_OFFSET:].reshape(
        -1, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_SUBBLOCK, 8
    )
    col = column_major[..., GGUF_Q4_K_TILE16_Q_OFFSET:].reshape(
        -1, GGUF_Q4_K_SUBBLOCKS, GGUF_Q4_K_SUBBLOCK, 8
    )
    k_idx = np.arange(GGUF_Q4_K_SUBBLOCK)[:, None]
    p_idx = np.arange(8)[None, :]
    offset = (k_idx // 16) * 128 + p_idx * 16 + (k_idx % 16)
    np.testing.assert_array_equal(col[..., offset // 8, offset % 8], row)

def test_q4_k_tile16_column_major_rejects_the_wrong_unpack() -> None:
    raw = _raw_q4_k_bytes(experts=1, out_features=16, blocks_per_row=1)

    packed = repack_gguf_q4_k_tile16(raw, column_major=True)

    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(unpack_gguf_q4_k_tile16(packed), raw)


def test_q4_k_tile16_repack_has_expected_near_raw_storage_overhead() -> None:
    raw = _raw_q4_k_bytes(experts=2, out_features=16, blocks_per_row=1)
    packed = repack_gguf_q4_k_tile16(raw)

    raw_tile_bytes = GGUF_Q4_K_TILE16_COLS * GGUF_Q4_K_BLOCK_BYTES
    assert raw_tile_bytes == 2304
    assert GGUF_Q4_K_TILE16_BLOCK_BYTES == 2368
    assert packed.tiles.nbytes == 2 * GGUF_Q4_K_TILE16_BLOCK_BYTES
    assert packed.tiles.nbytes / raw.nbytes == pytest.approx(2368 / 2304)


def test_q4_k_tile16_dual_interleave_roundtrips_both_inputs_exactly() -> None:
    raw_a = _raw_q4_k_bytes(experts=3, out_features=32, blocks_per_row=2)
    raw_b = np.roll(raw_a, shift=7, axis=-1)
    tiles_a = repack_gguf_q4_k_tile16(raw_a).tiles
    tiles_b = repack_gguf_q4_k_tile16(raw_b).tiles

    interleaved = interleave_gguf_q4_k_tile16_dual(tiles_a, tiles_b)
    restored_a, restored_b = unpack_gguf_q4_k_tile16_dual(interleaved)

    assert GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES == 2 * GGUF_Q4_K_TILE16_BLOCK_BYTES
    assert interleaved.shape == (3, 2, 2, GGUF_Q4_K_TILE16_DUAL_BLOCK_BYTES)
    assert interleaved.nbytes == tiles_a.nbytes + tiles_b.nbytes
    np.testing.assert_array_equal(restored_a, tiles_a)
    np.testing.assert_array_equal(restored_b, tiles_b)


def test_q4_k_tile16_lite_repack_roundtrips_raw_bytes_exactly() -> None:
    raw = _raw_q4_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q4_k_tile16_lite(raw)
    restored = unpack_gguf_q4_k_tile16_lite(packed)

    assert packed.tiles.shape == (
        3,
        2,
        2,
        GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES,
    )
    assert packed.experts == 3
    assert packed.out_features == 32
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)


def test_q4_k_tile16_lite_is_byte_neutral_with_raw_q4_k() -> None:
    raw = _raw_q4_k_bytes(experts=2, out_features=16, blocks_per_row=3)
    packed = repack_gguf_q4_k_tile16_lite(raw)

    raw_tile_bytes = GGUF_Q4_K_TILE16_COLS * GGUF_Q4_K_BLOCK_BYTES
    assert raw_tile_bytes == 2304
    assert GGUF_Q4_K_TILE16_LITE_BLOCK_BYTES == raw_tile_bytes
    assert packed.tiles.nbytes == raw.nbytes


def test_q4_k_tile16_lite_keeps_packed_metadata_byte_planes_coalesced() -> None:
    raw = _raw_q4_k_bytes(experts=1, out_features=16, blocks_per_row=2)
    packed = repack_gguf_q4_k_tile16_lite(raw)

    raw_meta = raw.reshape(1, 16, 2, 144)[..., 4:16]
    expected = raw_meta.transpose(0, 2, 3, 1)
    actual = packed.tiles[
        ...,
        GGUF_Q4_K_TILE16_LITE_META_OFFSET:
        GGUF_Q4_K_TILE16_LITE_Q_OFFSET,
    ].reshape(1, 1, 2, 12, 16)
    np.testing.assert_array_equal(actual[:, 0], expected)


def test_q4_k_tile16_qmicro_roundtrips_and_is_byte_neutral() -> None:
    raw = _raw_q4_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q4_k_tile16_qmicro(raw)
    restored = unpack_gguf_q4_k_tile16_qmicro(packed)

    assert packed.tiles.shape == (
        3,
        2,
        2,
        GGUF_Q4_K_TILE16_QMICRO_BLOCK_BYTES,
    )
    assert packed.tiles.nbytes == raw.nbytes
    assert packed.experts == 3
    assert packed.out_features == 32
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)


def test_q4_k_tile16_qmicro_metadata_records_decode_four_coefficients() -> None:
    raw = _raw_q4_k_bytes(experts=1, out_features=16, blocks_per_row=1)
    packed = repack_gguf_q4_k_tile16_qmicro(raw)

    blocks = raw.reshape(1, 16, 1, GGUF_Q4_K_BLOCK_BYTES)
    from hipengine.quant.gguf import unpack_q4_k_scale_min

    scales, mins = unpack_q4_k_scale_min(blocks[..., 4:16].reshape(-1, 12))
    expected = np.stack(
        (
            scales.reshape(1, 16, 1, 8),
            mins.reshape(1, 16, 1, 8),
        ),
        axis=3,
    ).transpose(0, 2, 3, 4, 1)
    records = packed.tiles[
        ...,
        GGUF_Q4_K_TILE16_QMICRO_META_OFFSET:
        GGUF_Q4_K_TILE16_QMICRO_Q_OFFSET,
    ].reshape(1, 1, 1, 2, 8, 4, 3)
    words = (
        records[..., 0].astype(np.uint32)
        | (records[..., 1].astype(np.uint32) << np.uint32(8))
        | (records[..., 2].astype(np.uint32) << np.uint32(16))
    )
    decoded = np.stack(
        tuple(
            ((words >> np.uint32(6 * lane)) & np.uint32(0x3F)).astype(np.uint8)
            for lane in range(4)
        ),
        axis=-1,
    ).reshape(1, 1, 2, 8, 16)
    np.testing.assert_array_equal(decoded, expected)


def test_q4_k_tile16_unpack_rejects_out_feature_mismatch() -> None:
    raw = _raw_q4_k_bytes(experts=1, out_features=16, blocks_per_row=1)
    packed = repack_gguf_q4_k_tile16(raw)

    with pytest.raises(ValueError, match="out_features mismatch"):
        unpack_gguf_q4_k_tile16(packed.tiles, out_features=32)


def test_q4_k_tile16_lite_unpack_rejects_out_feature_mismatch() -> None:
    raw = _raw_q4_k_bytes(experts=1, out_features=16, blocks_per_row=1)
    packed = repack_gguf_q4_k_tile16_lite(raw)

    with pytest.raises(ValueError, match="out_features mismatch"):
        unpack_gguf_q4_k_tile16_lite(packed.tiles, out_features=32)


def test_q4_k_tile16_repack_validates_shape() -> None:
    with pytest.raises(ValueError, match=r"\[experts, out_features, bytes_per_row\]"):
        repack_gguf_q4_k_tile16(np.zeros((16, GGUF_Q4_K_BLOCK_BYTES), dtype=np.uint8))
    with pytest.raises(ValueError, match="divisible by 16"):
        repack_gguf_q4_k_tile16(
            np.zeros((1, 15, GGUF_Q4_K_BLOCK_BYTES), dtype=np.uint8)
        )
    with pytest.raises(ValueError, match="multiple of 144"):
        repack_gguf_q4_k_tile16(np.zeros((1, 16, 145), dtype=np.uint8))

def test_q4_k_pack8_repack_matches_scalar_reference_across_row_chunk() -> None:
    from hipengine.quant.gguf import unpack_q4_k_scale_min
    from hipengine.quant.gguf_q4_k import awq_pack8_shift_for_lane

    out_features = 1032  # 129 packs: crosses the 128-pack internal chunk.
    blocks_per_row = 1
    rng = np.random.default_rng(1032)
    raw = rng.integers(
        0,
        256,
        size=(out_features, blocks_per_row * GGUF_Q4_K_BLOCK_BYTES),
        dtype=np.uint8,
    )
    blocks = raw.reshape(out_features, blocks_per_row, GGUF_Q4_K_BLOCK_BYTES)
    blocks[..., 0:2] = np.full(
        (out_features, blocks_per_row), 0.125, dtype=np.float16
    ).view(np.uint8).reshape(out_features, blocks_per_row, 2)
    blocks[..., 2:4] = np.full(
        (out_features, blocks_per_row), 0.25, dtype=np.float16
    ).view(np.uint8).reshape(out_features, blocks_per_row, 2)

    packed = repack_gguf_q4_k_pack8(raw)

    out_packed = out_features // 8
    expected_qweight = np.zeros((out_packed, blocks_per_row * 256), dtype=np.uint32)
    expected_scales = np.empty((blocks_per_row * 8, out_features), dtype=np.float32)
    expected_mins = np.empty((blocks_per_row * 8, out_features), dtype=np.float32)
    for out_col in range(out_features):
        lane = out_col & 7
        out_pack = out_col >> 3
        shift = awq_pack8_shift_for_lane(lane)
        raw_blocks = blocks[out_col]
        d = raw_blocks[:, 0:2].copy().view(np.float16).astype(np.float32).reshape(-1)
        dmin = raw_blocks[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
        sc, minv = unpack_q4_k_scale_min(raw_blocks[:, 4:16])
        expected_scales[:, out_col] = (d[:, None] * sc.astype(np.float32)).reshape(-1)
        expected_mins[:, out_col] = (dmin[:, None] * minv.astype(np.float32)).reshape(-1)
        qs = raw_blocks[:, 16:144].reshape(blocks_per_row, 4, 1, 32)
        q_groups = (qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)
        q_values = q_groups.reshape(blocks_per_row, 256).astype(np.uint32).reshape(-1)
        expected_qweight[out_pack] |= q_values << np.uint32(shift)

    np.testing.assert_array_equal(packed.qweight.view(np.uint8), expected_qweight.view(np.uint8))
    np.testing.assert_array_equal(packed.scales.view(np.uint8), expected_scales.view(np.uint8))
    np.testing.assert_array_equal(packed.mins.view(np.uint8), expected_mins.view(np.uint8))


@pytest.mark.parametrize("offset", [0.0, 0.3, -0.3])
def test_quantize_q4_k_reconstructs_the_weight(offset):
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

    rng = np.random.default_rng(5)
    weight = (rng.standard_normal((300, 512)) * 0.02 + offset * 0.02).astype(np.float32)
    raw = quantize_gguf_q4_k(weight)
    assert raw.shape == (300, 2 * GGUF_Q4_K_BLOCK_BYTES) and raw.dtype == np.uint8
    decoded = dequantize_gguf_data(raw, GGMLQuantizationType.Q4_K)
    error = np.sqrt(np.mean((decoded - weight) ** 2) / np.mean(weight ** 2))
    assert error < 0.09
    assert repack_gguf_q4_k_tile16(raw[None, :288]).tiles.shape[1] == 18


def test_quantize_q4_k_handles_flat_blocks_and_rejects_bad_shapes():
    from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data

    weight = np.zeros((3, 256), dtype=np.float32)
    weight[1], weight[2] = 0.5, -0.5
    decoded = dequantize_gguf_data(quantize_gguf_q4_k(weight), GGMLQuantizationType.Q4_K)
    np.testing.assert_allclose(decoded, weight, atol=2e-3)
    with pytest.raises(ValueError, match="Q4_K needs"):
        quantize_gguf_q4_k(np.zeros((2, 128), dtype=np.float32))
