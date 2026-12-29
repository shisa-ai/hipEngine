"""Uniform Q4_K is a property of each block, not the entire model's coefficients."""

import numpy as np
import pytest

from hipengine.quant.gguf_q4_k import _pack_q4_k_scale_min, repack_gguf_q4_k_tile16
from hipengine.quant.gguf_q4_k_uniform import is_uniform_t16, try_pack_uniform_t16, unpack_uniform_t16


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
    assert is_uniform_t16(standard)
    np.testing.assert_array_equal(packed[..., :64], standard[..., :64])
    np.testing.assert_array_equal(packed[..., 64:80], standard[..., 64:80])
    np.testing.assert_array_equal(packed[..., 80:96], standard[..., 192:208])
    np.testing.assert_array_equal(packed[..., 96:], standard[..., 320:])
    np.testing.assert_array_equal(unpack_uniform_t16(packed), raw)


@pytest.mark.parametrize('bit', range(96))
def test_one_nonuniform_field_rejects_entire_weight(bit):
    raw = uniform_raw(2, 32, 3)
    raw[-1, -1, -144 + 4 + bit // 8] ^= 1 << (bit % 8)
    from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_wmma

    assert try_pack_uniform_t16(raw) is None
    assert try_pack_uniform_wmma(raw) is None
    assert not is_uniform_t16(repack_gguf_q4_k_tile16(raw).tiles)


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


def test_uniform_matrix_operands_accept_read_only_strided_rows():
    from hipengine.quant.gguf_q4_k_uniform import try_pack_uniform_wmma

    raw = uniform_raw(2, 32, 3)
    raw.reshape(-1, 144)[:, :4] = np.array([.002, .005], dtype='<f2').view('u1')
    interleaved = np.repeat(raw, 2, axis=-1)
    interleaved.setflags(write=False)
    tiles = try_pack_uniform_wmma(interleaved[:, ::2, ::2])
    assert tiles.flags.c_contiguous
    np.testing.assert_array_equal(tiles, try_pack_uniform_wmma(raw[:, ::2]))


def test_uniform_integer_kernel_registration_and_index_limits():
    from hipengine.kernels.hip_gfx1100 import quant
    from hipengine.kernels.registry import resolve

    for layer, variant, fn in [('linear', 'wmma_int8_f32', quant.uniform_q4_k_project),
                               ('quantize', 'group_int8', quant.uniform_q4_k_prepare)]:
        assert resolve(backend='hip_gfx1100', layer=layer, quant='gguf_q4_k_uniform', variant=variant) is fn
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import workspace_bytes

    assert workspace_bytes(16, 512) == 16 * (512 + 16)
    assert workspace_bytes(65535 * 16, 256) == 65535 * 16 * 264
    for rows, hidden in [(65535 * 16 + 1, 256), (0, 256), (1, 257), (1 << 19, 4096)]:
        with pytest.raises(ValueError):
            workspace_bytes(rows, hidden)
    for outputs in (0, 15, 17, 1 << 30):
        with pytest.raises(ValueError):
            quant.uniform_q4_k_project(0, 0, 0, 16, 256, outputs)


def test_uniform_producers_validate_before_launch():
    from hipengine.kernels.registry import resolve
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    def producer(name):
        return resolve(backend='hip_gfx1100', layer='quantize', quant=UNIFORM_WMMA,
                       variant=name + '_group_int8')

    silu, norm = producer('silu'), producer('norm')
    for rows, k in [(0, 256), (7, 257), (1 << 19, 4096)]:
        with pytest.raises(ValueError):
            silu(1, 2, 3, rows, k)
        with pytest.raises(ValueError):
            norm(1, 2, 3, 4, 5, 6, rows, k, 1e-5, 1e-6)
    for out, k in [(5, 8448), (1, 256), (2, 6656), (6, 8192)]:
        with pytest.raises(ValueError):
            norm(1, 2, 3, 4, out, 6, 16, k, 1e-5, 1e-6)


def test_swiglu_projection_validates_before_launch():
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import RESIDENT_VARIANT, project_swiglu_bf16
    from hipengine.kernels.registry import resolve
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    assert resolve(backend='hip_gfx1100', layer='linear_swiglu', quant=UNIFORM_WMMA,
                   variant=RESIDENT_VARIANT) is project_swiglu_bf16
    for m, k, n in [(15, 256, 1040), (17, 256, 1040), (16, 257, 1040), (16, 256, 1024),
                    (16, 256, 1032), (16, 256, 1 << 30), (16, 1 << 20, 1 << 20)]:
        with pytest.raises(ValueError):
            project_swiglu_bf16(1, 2, 3, 4, m, k, n)
    for out in (1, 2, 3):
        with pytest.raises(ValueError):
            project_swiglu_bf16(1, 2, 3, out, 16, 6656, 19968)


def test_grouped_integer_projection_validates_all_segments_before_launch():
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import RESIDENT_VARIANT, project_group_bf16
    from hipengine.kernels.registry import resolve
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA

    assert resolve(backend='hip_gfx1100', layer='linear_group', quant=UNIFORM_WMMA,
                   variant=RESIDENT_VARIANT) is project_group_bf16
    for m, k, widths in [(15, 256, [16, 16]), (17, 256, [16, 16]), (16, 257, [16, 16]),
                         (16, 256, [16]), (16, 256, [16] * 5), (16, 256, [16, 0]),
                         (16, 256, [16, 32, 17]), (16, 256, [16, 16, 32, 1 << 30])]:
        with pytest.raises(ValueError):
            project_group_bf16(1, [(2, 3, n) for n in widths], m, k)


def test_compact_builds_pair_compute_units_only_for_integer_kernels(monkeypatch):
    from functools import lru_cache
    from unittest.mock import Mock

    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_uniform as mod

    builds = []
    launches = []
    runtime = Mock()

    def build(*, sources, profile, **kwargs):
        builds.append((profile, [source.name for source in sources]))
        return profile

    def bind(library, symbol, *args):
        launches.append((library, symbol))
        return lambda *args: 0

    monkeypatch.setattr(mod, 'build_hip', build)
    monkeypatch.setattr(mod, 'signed_kernel_fn', bind)
    # Use isolated caches: never replace a live library with the test double.
    for name in ('_library', '_dense_library'):
        monkeypatch.setattr(mod, name, lru_cache(maxsize=1)(getattr(mod, name).__wrapped__))
    mod.prefill(1, 2, 3, 39, 256, 32, half_input=True, runtime=runtime)
    mod.exact(1, 2, 3, 1, 256, 32, runtime=runtime)
    mod.prepare(1, 2, 16, 256, runtime=runtime)
    mod.project_bf16(2, 3, 4, 16, 256, 32, runtime=runtime)
    mod.project_group_bf16(2, [(3, 4, 32), (5, 6, 32)], 16, 256, runtime=runtime)
    mod.exact(1, 2, 3, 2, 256, 32, runtime=runtime, library='provided')
    assert builds == [('decode', ['gguf_q4_k_uniform_dense.hip']), ('prefill', ['gguf_q4_k_uniform.hip'])]
    assert launches == [
        ('decode', 'uniform_matrix_prefill'), ('decode', 'uniform_matrix_exact'),
        ('prefill', 'uniform_prepare'), ('prefill', 'uniform_project_bf16'),
        ('prefill', 'uniform_group_bf16'), ('provided', 'uniform_matrix_exact'),
    ]


def test_compact_exact_and_prefill_guard_their_launch_shapes():
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import exact, prefill

    for rows in (0, 9, 33):
        with pytest.raises(ValueError, match='one to eight'):
            exact(0, 0, 0, rows, 256, 16)
    for rows, k, n in [(0, 256, 16), (16, 257, 16), (7, 256, 15), (1, 1 << 20, 1 << 20)]:
        with pytest.raises(ValueError):
            prefill(0, 0, 0, rows, k, n)


def test_invalid_storage():
    with pytest.raises(ValueError, match='uint8'):
        try_pack_uniform_t16(np.zeros((1, 16, 144), np.float32))
    with pytest.raises(ValueError):
        unpack_uniform_t16(np.zeros((1, 2, 3, 2368), np.uint8))
