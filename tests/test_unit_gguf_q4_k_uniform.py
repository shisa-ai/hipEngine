"""Uniform Q4_K is a property of each block, not the entire model's coefficients."""

import numpy as np
import pytest

from hipengine.quant.gguf_q4_k import _pack_q4_k_scale_min, repack_gguf_q4_k_tile16
from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_t16, unpack_uniform_t16


def uniform_raw(experts, rows, groups):
    rng = np.random.default_rng(397)
    blocks = rng.integers(256, size=(experts, rows, groups, 144), dtype=np.uint8)
    # Cover every coefficient, including high bits stored in adjacent fields.
    scale = np.arange(experts * rows * groups, dtype=np.uint8).reshape(blocks.shape[:-1] + (1,)) % 64
    blocks[..., 4:16] = _pack_q4_k_scale_min(scale.repeat(8, -1), (63 - scale).repeat(8, -1))
    return blocks.reshape(experts, rows, groups * 144)


@pytest.mark.parametrize('rows, groups', [(16, 1), (32, 3), (1040, 26)])
def test_uniform_t16_roundtrip_and_lane_order(rows, groups):
    raw = uniform_raw(2, rows, groups)
    raw.setflags(write=False)
    packed = try_pack_uniform_t16(raw)
    assert packed.shape == (2, rows // 16, groups, 2144)
    assert packed.flags.c_contiguous
    standard = repack_gguf_q4_k_tile16(raw).tiles
    np.testing.assert_array_equal(packed[..., :64], standard[..., :64])
    np.testing.assert_array_equal(packed[..., 64:80], standard[..., 64:80])
    np.testing.assert_array_equal(packed[..., 80:96], standard[..., 192:208])
    np.testing.assert_array_equal(packed[..., 96:], standard[..., 320:])
    np.testing.assert_array_equal(unpack_uniform_t16(packed), raw)


@pytest.mark.parametrize('bit', range(96))
def test_one_nonuniform_field_rejects_entire_weight(bit):
    raw = uniform_raw(2, 32, 3)
    raw[-1, -1, -144 + 4 + bit // 8] ^= 1 << (bit % 8)
    assert try_pack_uniform_t16(raw) is None


@pytest.mark.parametrize('shape', [(16, 144), (1, 15, 144), (1, 17, 144), (1, 32, 143), (1, 16, 145)])
def test_invalid_raw_geometry_is_not_a_mixed_weight(shape):
    with pytest.raises(ValueError):
        try_pack_uniform_t16(np.zeros(shape, np.uint8))


@pytest.mark.parametrize('outputs, groups', [(16, 1), (32, 3), (1040, 26)])
def test_uniform_matrix_operands_match_gguf(outputs, groups):
    from hipengine.quant.gguf import _dequant_q4_k_blocks
    from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_wmma

    raw = uniform_raw(2, outputs, groups)
    blocks = raw.reshape(-1, 144)
    rng = np.random.default_rng(11)
    blocks[:, :4] = rng.uniform(1e-5, .2, (len(blocks), 2)).astype('<f2').view('u1')
    tiles = try_pack_uniform_wmma(raw)
    assert tiles.shape == (2, outputs // 16, groups, 2176)
    assert tiles.flags.c_contiguous
    factors = tiles[..., :128].view('<f4')
    words = tiles[..., 128:].reshape(*tiles.shape[:-1], 32, 16, 4)
    codes = np.stack((words & 15, words >> 4), axis=-2).transpose(0, 1, 4, 2, 3, 5, 6)
    scale, minimum = (plane.transpose(0, 1, 3, 2).reshape(-1, 1)
                      for plane in np.split(factors, 2, axis=-1))
    actual = codes.reshape(-1, 256) * scale - minimum
    np.testing.assert_array_equal(actual, _dequant_q4_k_blocks(blocks).reshape(-1, 256))
    blocks[-1, 15] ^= 1
    assert try_pack_uniform_wmma(raw) is None


def test_invalid_storage():
    with pytest.raises(ValueError, match='uint8'):
        try_pack_uniform_t16(np.zeros((1, 16, 144), np.float32))
    with pytest.raises(ValueError):
        unpack_uniform_t16(np.zeros((1, 2, 3, 2368), np.uint8))
