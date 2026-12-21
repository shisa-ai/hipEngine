from __future__ import annotations

import numpy as np
import pytest

from hipengine.quant import resolve_quant
from hipengine.quant.gguf import GGMLQuantizationType, dequantize_gguf_data
from hipengine.quant.gguf_t16 import (
    GGUF_Q5_K_BLOCK_BYTES,
    GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES,
    GGUF_Q5_K_T16_BLOCK_BYTES,
    GGUF_Q6_K_BLOCK_BYTES,
    GGUF_Q6_K_T16_BLOCK_BYTES,
    GGUF_Q6_K_T16_QMICRO_OFFSET,
    GGUF_Q8_0_BLOCK_BYTES,
    GGUF_Q8_0_T16_BLOCK_BYTES,
    GGUF_T16_COLS,
    convert_gguf_q6_k_tile16_to_qmicro,
    convert_gguf_q6_k_tile16_to_qmicro_planar,
    repack_gguf_q5_k_qmicro_tile16,
    repack_gguf_q5_k_tile16,
    repack_gguf_q6_k_tile16,
    repack_gguf_q6_k_tile16_qmicro,
    repack_gguf_q6_k_tile16_qmicro_planar,
    repack_gguf_q8_0_tile16,
    unpack_gguf_q5_k_qmicro_tile16,
    unpack_gguf_q5_k_tile16,
    unpack_gguf_q6_k_tile16,
    unpack_gguf_q6_k_tile16_qmicro,
    unpack_gguf_q6_k_tile16_qmicro_planar,
    unpack_gguf_q8_0_tile16,
)


def _finite_fp16_bytes(value: float, shape: tuple[int, ...]) -> np.ndarray:
    return np.full(shape, value, dtype=np.float16).view(np.uint8).reshape(*shape, 2)


def _raw_q5_k_bytes(*, experts: int, out_features: int, blocks_per_row: int) -> np.ndarray:
    rng = np.random.default_rng(5000 + experts * 13 + out_features * 7 + blocks_per_row)
    raw = rng.integers(
        0,
        256,
        size=(experts, out_features, blocks_per_row * GGUF_Q5_K_BLOCK_BYTES),
        dtype=np.uint8,
    )
    blocks = raw.reshape(experts, out_features, blocks_per_row, GGUF_Q5_K_BLOCK_BYTES)
    blocks[..., 0:2] = _finite_fp16_bytes(0.125, (experts, out_features, blocks_per_row))
    blocks[..., 2:4] = _finite_fp16_bytes(0.25, (experts, out_features, blocks_per_row))
    return raw


def _raw_q6_k_bytes(*, experts: int, out_features: int, blocks_per_row: int) -> np.ndarray:
    rng = np.random.default_rng(6000 + experts * 17 + out_features * 5 + blocks_per_row)
    raw = rng.integers(
        0,
        256,
        size=(experts, out_features, blocks_per_row * GGUF_Q6_K_BLOCK_BYTES),
        dtype=np.uint8,
    )
    blocks = raw.reshape(experts, out_features, blocks_per_row, GGUF_Q6_K_BLOCK_BYTES)
    blocks[..., 208:210] = _finite_fp16_bytes(0.125, (experts, out_features, blocks_per_row))
    return raw


def _raw_q8_0_bytes(*, out_features: int, blocks_per_row: int) -> np.ndarray:
    rng = np.random.default_rng(8000 + out_features * 3 + blocks_per_row)
    raw = rng.integers(
        0,
        256,
        size=(out_features, blocks_per_row * GGUF_Q8_0_BLOCK_BYTES),
        dtype=np.uint8,
    )
    blocks = raw.reshape(out_features, blocks_per_row, GGUF_Q8_0_BLOCK_BYTES)
    blocks[..., 0:2] = _finite_fp16_bytes(0.125, (out_features, blocks_per_row))
    return raw


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("gguf_q4_k_t16_v1", "gguf_t16_gemv"),
        ("gguf_q4_k_qmicro_t16_v1", "gguf_t16_qmicro_gemv"),
        ("gguf_q5_k_t16_v1", "gguf_t16_gemv"),
        ("gguf_q5_k_qmicro_t16_v1", "gguf_t16_qmicro_gemv"),
        ("gguf_q6_k_t16_v1", "gguf_t16_gemv"),
        ("gguf_q6_k_t16_qmicro_planar_v1", "gguf_t16_gemv"),
        ("gguf_q8_0_t16_v1", "gguf_t16_gemv"),
    ],
)
def test_t16_quant_keys_are_registered(name: str, family: str) -> None:
    plugin = resolve_quant(name)

    assert plugin.name == name
    assert plugin.kernel_family == family
    assert "t16" in plugin.weight_storage
    assert plugin.weight_storage.endswith("_v1")


def test_q5_k_tile16_roundtrips_raw_bytes_and_dequantizes_equivalently() -> None:
    raw = _raw_q5_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q5_k_tile16(raw)
    restored = unpack_gguf_q5_k_tile16(packed)

    assert GGUF_Q5_K_T16_BLOCK_BYTES == 2880
    assert packed.tiles.shape == (3, 2, 2, GGUF_Q5_K_T16_BLOCK_BYTES)
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)
    np.testing.assert_allclose(
        dequantize_gguf_data(restored.reshape(-1, 2 * GGUF_Q5_K_BLOCK_BYTES), GGMLQuantizationType.Q5_K),
        dequantize_gguf_data(raw.reshape(-1, 2 * GGUF_Q5_K_BLOCK_BYTES), GGMLQuantizationType.Q5_K),
        rtol=0,
        atol=0,
    )


def test_q5_k_qmicro_tile16_is_byte_neutral_and_roundtrips() -> None:
    raw = _raw_q5_k_bytes(experts=3, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q5_k_qmicro_tile16(raw)
    restored = unpack_gguf_q5_k_qmicro_tile16(packed)

    assert GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES == 16 * GGUF_Q5_K_BLOCK_BYTES == 2816
    assert packed.tiles.shape == (3, 2, 2, GGUF_Q5_K_QMICRO_T16_BLOCK_BYTES)
    assert packed.tiles.nbytes == raw.nbytes
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)
    np.testing.assert_allclose(
        dequantize_gguf_data(restored.reshape(-1, 2 * GGUF_Q5_K_BLOCK_BYTES), GGMLQuantizationType.Q5_K),
        dequantize_gguf_data(raw.reshape(-1, 2 * GGUF_Q5_K_BLOCK_BYTES), GGMLQuantizationType.Q5_K),
        rtol=0,
        atol=0,
    )


def test_q6_k_tile16_roundtrips_raw_bytes_and_dequantizes_equivalently() -> None:
    raw = _raw_q6_k_bytes(experts=2, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q6_k_tile16(raw)
    restored = unpack_gguf_q6_k_tile16(packed)

    assert GGUF_Q6_K_T16_BLOCK_BYTES == 3360
    assert packed.tiles.shape == (2, 2, 2, GGUF_Q6_K_T16_BLOCK_BYTES)
    assert packed.in_features == 512
    np.testing.assert_array_equal(restored, raw)
    np.testing.assert_allclose(
        dequantize_gguf_data(restored.reshape(-1, 2 * GGUF_Q6_K_BLOCK_BYTES), GGMLQuantizationType.Q6_K),
        dequantize_gguf_data(raw.reshape(-1, 2 * GGUF_Q6_K_BLOCK_BYTES), GGMLQuantizationType.Q6_K),
        rtol=0,
        atol=0,
    )


def test_q6_k_tile16_qmicro_is_byte_neutral_and_roundtrips() -> None:
    raw = _raw_q6_k_bytes(experts=2, out_features=32, blocks_per_row=2)

    packed = repack_gguf_q6_k_tile16_qmicro(raw)
    converted = convert_gguf_q6_k_tile16_to_qmicro(
        repack_gguf_q6_k_tile16(raw)
    )
    restored = unpack_gguf_q6_k_tile16_qmicro(packed)

    assert packed.tiles.shape == (2, 2, 2, GGUF_Q6_K_T16_BLOCK_BYTES)
    assert packed.tiles.nbytes == raw.nbytes
    np.testing.assert_array_equal(converted.tiles, packed.tiles)
    np.testing.assert_array_equal(restored, raw)


def test_q6_k_tile16_qmicro_planar_is_byte_neutral_and_roundtrips() -> None:
    raw = _raw_q6_k_bytes(experts=2, out_features=32, blocks_per_row=2)
    legacy = repack_gguf_q6_k_tile16(raw)
    interleaved = convert_gguf_q6_k_tile16_to_qmicro(legacy)

    packed = repack_gguf_q6_k_tile16_qmicro_planar(raw)
    converted = convert_gguf_q6_k_tile16_to_qmicro_planar(legacy)
    restored = unpack_gguf_q6_k_tile16_qmicro_planar(packed)

    interleaved_records = interleaved.tiles[
        ..., GGUF_Q6_K_T16_QMICRO_OFFSET:
    ].reshape(*interleaved.tiles.shape[:-1], 8, 4, 8, 12)
    planar_records = packed.tiles[
        ..., GGUF_Q6_K_T16_QMICRO_OFFSET:
    ].reshape(*packed.tiles.shape[:-1], 8, 4, 8, 12)
    assert packed.tiles.shape == (2, 2, 2, GGUF_Q6_K_T16_BLOCK_BYTES)
    assert packed.tiles.nbytes == raw.nbytes
    np.testing.assert_array_equal(converted.tiles, packed.tiles)
    np.testing.assert_array_equal(
        planar_records[..., :4],
        interleaved_records[..., :8:2],
    )
    np.testing.assert_array_equal(
        planar_records[..., 4:8],
        interleaved_records[..., 1:8:2],
    )
    np.testing.assert_array_equal(
        planar_records[..., 8:],
        interleaved_records[..., 8:],
    )
    np.testing.assert_array_equal(restored, raw)


def test_q8_0_tile16_roundtrips_raw_bytes_and_dequantizes_equivalently() -> None:
    raw = _raw_q8_0_bytes(out_features=32, blocks_per_row=3)

    packed = repack_gguf_q8_0_tile16(raw)
    restored = unpack_gguf_q8_0_tile16(packed)

    assert GGUF_Q8_0_T16_BLOCK_BYTES == 544
    assert packed.tiles.shape == (2, 3, GGUF_Q8_0_T16_BLOCK_BYTES)
    assert packed.in_features == 96
    np.testing.assert_array_equal(restored, raw)
    np.testing.assert_allclose(
        dequantize_gguf_data(restored, GGMLQuantizationType.Q8_0),
        dequantize_gguf_data(raw, GGMLQuantizationType.Q8_0),
        rtol=0,
        atol=0,
    )


def test_t16_storage_overheads_match_design_doc() -> None:
    q5_raw = _raw_q5_k_bytes(experts=1, out_features=GGUF_T16_COLS, blocks_per_row=1)
    q6_raw = _raw_q6_k_bytes(experts=1, out_features=GGUF_T16_COLS, blocks_per_row=1)
    q8_raw = _raw_q8_0_bytes(out_features=GGUF_T16_COLS, blocks_per_row=1)

    assert repack_gguf_q5_k_tile16(q5_raw).tiles.nbytes / q5_raw.nbytes == pytest.approx(2880 / 2816)
    assert repack_gguf_q6_k_tile16(q6_raw).tiles.nbytes / q6_raw.nbytes == pytest.approx(1.0)
    assert repack_gguf_q8_0_tile16(q8_raw).tiles.nbytes / q8_raw.nbytes == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("repack", "bad_shape", "match"),
    [
        (repack_gguf_q5_k_tile16, np.zeros((16, GGUF_Q5_K_BLOCK_BYTES), dtype=np.uint8), "expert byte shape"),
        (repack_gguf_q5_k_tile16, np.zeros((1, 15, GGUF_Q5_K_BLOCK_BYTES), dtype=np.uint8), "divisible by 16"),
        (repack_gguf_q5_k_tile16, np.zeros((1, 16, GGUF_Q5_K_BLOCK_BYTES + 1), dtype=np.uint8), "multiple of 176"),
        (repack_gguf_q6_k_tile16, np.zeros((1, 16, GGUF_Q6_K_BLOCK_BYTES + 1), dtype=np.uint8), "multiple of 210"),
        (repack_gguf_q8_0_tile16, np.zeros((1, 16, GGUF_Q8_0_BLOCK_BYTES), dtype=np.uint8), "dense byte shape"),
        (repack_gguf_q8_0_tile16, np.zeros((15, GGUF_Q8_0_BLOCK_BYTES), dtype=np.uint8), "divisible by 16"),
        (repack_gguf_q8_0_tile16, np.zeros((16, GGUF_Q8_0_BLOCK_BYTES + 1), dtype=np.uint8), "multiple of 34"),
    ],
)
def test_t16_repack_validates_shapes(repack, bad_shape: np.ndarray, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        repack(bad_shape)


@pytest.mark.parametrize(
    ("raw", "repack", "unpack"),
    [
        (_raw_q5_k_bytes(experts=1, out_features=16, blocks_per_row=1), repack_gguf_q5_k_tile16, unpack_gguf_q5_k_tile16),
        (_raw_q6_k_bytes(experts=1, out_features=16, blocks_per_row=1), repack_gguf_q6_k_tile16, unpack_gguf_q6_k_tile16),
        (_raw_q8_0_bytes(out_features=16, blocks_per_row=1), repack_gguf_q8_0_tile16, unpack_gguf_q8_0_tile16),
    ],
)
def test_t16_unpack_rejects_out_feature_mismatch(raw: np.ndarray, repack, unpack) -> None:
    packed = repack(raw)

    with pytest.raises(ValueError, match="out_features mismatch"):
        unpack(packed.tiles, out_features=32)

def test_q5_k_tile16_repack_crosses_tile_chunks_and_roundtrips() -> None:
    raw = _raw_q5_k_bytes(experts=2, out_features=64, blocks_per_row=2)

    for repack, unpack in (
        (repack_gguf_q5_k_tile16, unpack_gguf_q5_k_tile16),
        (repack_gguf_q5_k_qmicro_tile16, unpack_gguf_q5_k_qmicro_tile16),
    ):
        packed = repack(raw)
        assert packed.tiles.shape[1] == 4
        np.testing.assert_array_equal(unpack(packed), raw)


def test_q6_k_qmicro_repack_crosses_tile_chunks_and_roundtrips() -> None:
    raw = _raw_q6_k_bytes(experts=1, out_features=16 * 65, blocks_per_row=1)

    for repack, unpack in (
        (repack_gguf_q6_k_tile16, unpack_gguf_q6_k_tile16),
        (repack_gguf_q6_k_tile16_qmicro, unpack_gguf_q6_k_tile16_qmicro),
        (
            repack_gguf_q6_k_tile16_qmicro_planar,
            unpack_gguf_q6_k_tile16_qmicro_planar,
        ),
    ):
        packed = repack(raw)
        assert packed.tiles.shape[1] == 65
        np.testing.assert_array_equal(unpack(packed), raw)


def test_q8_0_tile16_repack_crosses_tile_chunks_and_roundtrips() -> None:
    raw = _raw_q8_0_bytes(out_features=16 * 9, blocks_per_row=2)

    packed = repack_gguf_q8_0_tile16(raw)
    restored = unpack_gguf_q8_0_tile16(packed)

    assert packed.tiles.shape == (9, 2, GGUF_Q8_0_T16_BLOCK_BYTES)
    np.testing.assert_array_equal(restored, raw)
