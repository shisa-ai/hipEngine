"""Ternary GGUF blocks against TernaryNet/llama.cpp@ce0c72e, and the input rotation."""
from functools import reduce
import hashlib

import numpy as np
import pytest

from hipengine.quant import gguf_ternary as ternary
from hipengine.quant.gguf import dequantize_gguf_data, quant_layout, quant_shape_to_byte_shape

# SHA-256 of the fork's dequantize_row_* output for the blocks made in the test.
REFERENCE = {
    "T3_2": (67, 512, 108, "b68a284a9838e37a77e2f58e46eacbd0f143a103df60b83a006891234599da76"),
    "U9_2": (73, 256, 106, "a4d77ef8dc39a0cf45ddccb40ef4a6986a7277a12a8ac1894d1e91b18d2ed846"),
    "U27_1": (66, 128, 80, "e66c220252783f89b048271de5548fa97b533235e5b5ececf65852160dfb61be"),
}


@pytest.mark.parametrize("name", REFERENCE)
def test_blocks_match_the_reference_decoder(name):
    type_id, weights, size, digest = REFERENCE[name]
    raw = np.random.default_rng(11).integers(0, 256, (64, size), dtype=np.uint8)
    if name == "U27_1":
        raw[:, 1] &= 0x3B  # finite scales
    out = dequantize_gguf_data(raw, type_id)
    assert out.shape == (64, weights)
    assert hashlib.sha256(out.tobytes()).hexdigest() == digest
    layout = quant_layout(type_id)
    assert (layout.name, layout.block_size, layout.type_size) == (name, weights, size)


def test_code_ranges():
    rng = np.random.default_rng(3)
    for unpack, size, top in ((ternary.unpack_t3_2, 108, 1), (ternary.unpack_u9_2, 106, 4),
                              (ternary.unpack_u27_1, 80, 13)):
        codes, _ = unpack(rng.integers(0, 256, (256, size), dtype=np.uint8))
        assert (codes.min(), codes.max()) == (-top, top)


def test_checkpoint_shapes():
    assert quant_shape_to_byte_shape((465, 7168, 1536), 67) == (465, 7168, 324)
    assert quant_shape_to_byte_shape((47, 1536, 7168), 73) == (47, 1536, 2968)
    assert quant_shape_to_byte_shape((15360, 5632), 66) == (15360, 3520)


@pytest.mark.parametrize("block", [1, 128, 512])
def test_rotation_is_the_signed_hadamard_product(block):
    rng = np.random.default_rng(5)
    x, signs = rng.standard_normal((3, 1536)), rng.choice([-1.0, 1.0], 1536)
    h = reduce(np.kron, [np.array([[1.0, 1.0], [1.0, -1.0]])] * int(np.log2(block)), np.eye(1)) / block**0.5
    expected = ((x * signs).reshape(3, -1, block) @ h).reshape(x.shape)
    np.testing.assert_allclose(ternary.rotate_input(x, signs, block), expected, atol=1e-13)


def test_rotation_refuses_widths_it_cannot_split():
    for width, block in ((1536, 1024), (1536, 384)):
        with pytest.raises(ValueError, match="cannot rotate"):
            ternary.rotate_input(np.zeros(width), np.ones(width), block)
