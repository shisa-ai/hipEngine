from __future__ import annotations

from dataclasses import replace
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.hy4 import engram_delta, mla_attend, pool_key, rope, select_experts, selected_positions
from hipengine.loading.gguf import GGUFModelInfo
from hipengine.loading.hy4_gguf import hy4_shards
from hipengine.kvcache.prompt_reuse import PromptReuse


def test_hy4_sliding_and_sparse_reference_maths():
    np.testing.assert_allclose(rope(np.array([1, 0, 0, 1], dtype=np.float32), 1, 4),
                               [np.cos(1), np.sin(1), -np.sin(.5), np.cos(.5)], atol=1e-7)
    q = np.array([[1.0, 0.0], [2.0, 0.0]])
    keys = np.array([[0.0, 0.0], [1.0, 0.0]])
    v = np.array([[3.0], [1.0]])
    np.testing.assert_allclose(mla_attend(q, keys, v, np.array([1., 2.]), 1.),
                               [[(3 + np.e) / (1 + 2 * np.e)], [(3 + np.e**2) / (1 + 2 * np.e**2)]])
    # Top 4 with pools of two reserves the unfinished tail; the most recent
    # full group only becomes eligible after its final token leaves the tail.
    pools = np.array([[1.], [2.], [10.]])
    assert selected_positions(3, 2, 4, pools, np.array([[1.]]), np.array([1.])) == slice(0, 4)
    np.testing.assert_array_equal(selected_positions(5, 2, 4, pools, np.array([[1.]]), np.array([1.])), [2, 3, 4, 5])
    values = np.array([[2., 10.], [6., 2.]])
    ape = np.log(np.array([[1., 3.], [3., 1.]]))
    np.testing.assert_allclose(pool_key(values, np.zeros_like(ape), ape, 1., 0.), [5/np.sqrt(44.5), 8/np.sqrt(44.5)])


def test_hy4_engram_value_gate_and_router_selection_bias():
    streams = np.array([[1., 1.], [1., -1.]])
    projected = np.array([[1., 1.], [-1., 1.], [3., 3.]])
    delta = engram_delta(streams, projected, np.ones_like(streams), np.ones(2), np.zeros_like(streams))
    positive = 1 / (1 + np.exp(-np.sqrt(np.sqrt(2))))
    np.testing.assert_allclose(delta, [[positive, positive], [1-positive, 1-positive]], atol=3e-7)
    # Bias selects expert zero instead of expert one; combine weights must not
    # include that bias.
    ids, weights = select_experts(np.array([0., 1., 2.]), np.array([.4, 0., .1]), 2, 4.)
    np.testing.assert_array_equal(ids, [2, 0])
    baseline = np.array([1 / (1 + np.exp(-2)), .5])
    np.testing.assert_allclose(weights, 4 * baseline / baseline.sum())


@pytest.mark.parametrize('rows,k', [(2, 1), (7, 16), (31, 16), (32, 511), (32, 512)])
@pytest.mark.parametrize('with_bias', [False, True])
def test_hy4_partial_router_preserves_scalar_order_and_weights(rows, k, with_bias):
    from hipengine.runtime.hy4_runner import _select_experts_chunk

    rng = np.random.default_rng(980)
    logits = rng.standard_normal((rows, 1024), dtype=np.float32)[:, ::2]
    logits[0] = -120  # Ties span the cutoff; normalization uses the floor.
    logits[1, :24] = 100
    bias = np.zeros(1024, dtype=np.float32)[::2] if with_bias else 0
    expected_ids, expected_weights = map(np.stack, zip(*(select_experts(row, bias, k, 2.5) for row in logits)))
    ids, weights = _select_experts_chunk(logits, bias, k, 2.5)
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(weights.view('u4'), expected_weights.view('u4'))


def test_hy4_router_partitions_only_supported_inputs(monkeypatch):
    from hipengine.runtime.hy4_runner import _select_experts_chunk

    real = np.argpartition
    calls = []

    def partition(*args, **kwargs):
        calls.append(args[0].shape)
        return real(*args, **kwargs)

    monkeypatch.setattr(np, 'argpartition', partition)
    for logits, bias, k in ((np.ones((7, 32), 'f4'), 0, 16),
                            (np.ones((7, 32), 'f8'), 0, 16),
                            (np.ones((7, 32), 'f4'), np.zeros(32, 'f8'), 16),
                            (np.ones((7, 32), 'f4'), 0, 32),
                            (np.ones((1, 32), 'f4'), 0, 16)):
        expected = tuple(map(np.stack, zip(*(select_experts(row, bias, k, 2.5) for row in logits))))
        actual = _select_experts_chunk(logits, bias, k, 2.5)
        for a, b in zip(actual, expected, strict=True):
            assert a.dtype == b.dtype
            np.testing.assert_array_equal(a.view('u1'), b.view('u1'))
    assert calls == [(7, 32)]


@pytest.mark.parametrize('rows', [2, 7, 32])
def test_hy4_expert_activation_scratch_matches_reference(rows):
    from hipengine.kernels.cpu_reference.hy4 import sigmoid
    from hipengine.runtime.hy4_runner import Hy4Session

    def session():
        cfg = SimpleNamespace(context=64, sliding=(), indexed=())
        return Hy4Session(cfg, None, None, 64)

    a, b = session(), session()
    rng = np.random.default_rng(84)
    gate, up = rng.standard_normal((2, rows, 4, 64), dtype=np.float32)
    gate[0, 0, :8] = [-120., -97., -7., -0., 0., 1., 8., 120.]
    gate_copy, up_copy = gate.copy(), up.copy()
    limit = 7.
    clipped_gate = np.minimum(gate, limit)
    expected = clipped_gate * sigmoid(clipped_gate) * np.clip(up, -limit, limit)
    first = a._prefill_expert_activation(gate, up, limit)
    np.testing.assert_array_equal(first.view('u4'), expected.view('u4'))
    isolated = b._prefill_expert_activation(gate, up, limit)
    assert not np.shares_memory(first, isolated)
    # Smaller tails reuse the allocation without touching the inputs.
    tail = a._prefill_expert_activation(gate[:2], up[:2], limit)
    assert np.shares_memory(first, tail)
    np.testing.assert_array_equal(tail.view('u4'), expected[:2].view('u4'))
    np.testing.assert_array_equal(gate.view('u4'), gate_copy.view('u4'))
    np.testing.assert_array_equal(up.view('u4'), up_copy.view('u4'))


def test_hy4_requires_finished_shards(tmp_path):
    first = tmp_path / "test-00001-of-00003.gguf"
    first.touch()
    (tmp_path / "test-00002-of-00003.gguf").touch()
    (tmp_path / "test-00003-of-00003.gguf.part").touch()
    info = GGUFModelInfo(first, 3, 32, {"general.architecture": "hy_v4_flash", "split.count": 3}, (), 32)
    with pytest.raises(FileNotFoundError, match="test-00003-of-00003.gguf"):
        hy4_shards(tmp_path, info)
    with pytest.raises(ValueError, match="first GGUF shard"):
        hy4_shards(tmp_path, replace(info, path=tmp_path / "test-00002-of-00003.gguf"))


def test_hy4_weight_placement_prices_tail_padding_and_large_owners():
    from hipengine.runtime.hy4_weights import _ARENA_BYTES, _placement

    sizes = [128, _ARENA_BYTES + 1, _ARENA_BYTES - 4096, 1, 8193]
    owners, assignment = _placement(sizes)
    assert owners == [_ARENA_BYTES, _ARENA_BYTES + 4096, 16384]
    assert assignment == [0, 1, 0, 2, 2]


def test_hy4_dense_q8_dispatch_uses_geometry_and_keeps_scalar_fallback():
    from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS, Hy4Weights, Q

    weights = object.__new__(Hy4Weights)
    weights._launch = {Q.Q8_0: 'scalar-q8', Q.Q4_K: 'scalar-q4'}
    weights._dense_tiles = {(Q.Q8_0, False): ('pack8', 'decode'),
                            (Q.Q8_0, True): ('coltile', 'prefill')}
    weights._dense_checked = 'checked'
    weights._dense_iu8 = None
    assert weights._dense_launch(Q.Q8_0, 1, 3072, 8192) == 'decode'
    # The row cap and the admissible geometry are separate gates: below the cap an
    # incomplete four-row group keeps the unchecked tile, above it everything is scalar.
    for rows in (2, 7, HY4_PREFILL_ROWS - 1):
        assert weights._dense_launch(Q.Q8_0, rows, 3072, 8192) == 'prefill'
    for rows in (4, 12, HY4_PREFILL_ROWS):
        assert weights._dense_launch(Q.Q8_0, rows, 3072, 8192) == 'checked'
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 1 << 28) == 'prefill'
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 8194) == 'scalar-q8'
    assert weights._dense_launch(Q.Q4_K, HY4_PREFILL_ROWS, 3072, 8192) == 'scalar-q4'
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS + 1, 3072, 8192) == 'scalar-q8'
    weights._dense_checked = None
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 8192) == 'prefill'
    weights._dense_tiles.clear()
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 8192) == 'scalar-q8'


def test_hy4_dense_q8_iu8_prefill_dispatch_prefers_matrix_cores_from_nine_rows():
    from hipengine.runtime.hy4_weights import HY4_PREFILL_ROWS, Hy4Weights, Q

    weights = object.__new__(Hy4Weights)
    weights._launch = {Q.Q8_0: 'scalar-q8', Q.Q4_K: 'scalar-q4'}
    weights._dense_tiles = {(Q.Q8_0, False): ('pack8', 'decode'),
                            (Q.Q8_0, True): ('coltile', 'prefill')}
    weights._dense_checked = 'checked'
    weights._dense_iu8 = 'iu8'
    # The int8 kernel has a flat launch cost, so below nine rows the scalar
    # tiles are faster and keep the previous dispatch.
    assert weights._dense_launch(Q.Q8_0, 2, 3072, 8192) == 'prefill'
    assert weights._dense_launch(Q.Q8_0, 8, 3072, 8192) == 'checked'
    # From nine rows wide outputs take the matrix-core path; the narrow
    # indexer projection (n == 128) stays on the checked scalar path.
    assert weights._dense_launch(Q.Q8_0, 9, 3072, 256) == 'iu8'
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 8192) == 'iu8'
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 128) == 'checked'
    weights._dense_iu8 = None
    assert weights._dense_launch(Q.Q8_0, HY4_PREFILL_ROWS, 3072, 8192) == 'checked'


@pytest.mark.parametrize('shape', [(65,), (1, 65), (2, 65), (7, 65), (32, 65)])
def test_hy4_router_threads_only_multi_token_projections(shape):
    from contextlib import ExitStack

    from hipengine.runtime.hy4_weights import Hy4Weights

    rng = np.random.default_rng(43)
    x = rng.standard_normal(shape, dtype=np.float32)
    mat = rng.standard_normal((67, 65), dtype=np.float32)
    name = 'blk.1.ffn_gate_inp.weight'
    w = object.__new__(Hy4Weights)
    w._owned = ExitStack()
    w._closed = False
    w._host = {name: mat, 'other.weight': mat}
    w._threaded_router = True
    w._router_pool = None
    try:
        expected = np.einsum('ij,...j->...i', mat, x)
        np.testing.assert_array_equal(w.linear('other.weight', x).view('u4'), expected.view('u4'))
        assert w._router_pool is None
        np.testing.assert_array_equal(w.linear(name, x).view('u4'), expected.view('u4'))
        pool = w._router_pool
        assert (pool is not None) == (x.ndim == 2 and len(x) > 1)
        np.testing.assert_array_equal(w.linear(name, x).view('u4'), expected.view('u4'))
        assert w._router_pool is pool
    finally:
        w.close()
    if pool is not None:
        with pytest.raises(RuntimeError, match='shutdown'):
            pool.submit(lambda: None)


@pytest.mark.parametrize('tokens,registered,four_registered,expected_variant', [
    (1, True, True, 'pair'), (1, False, False, None),
    (5, True, True, 'pair'), (5, False, False, None),
    (4, True, True, 'four'), (32, True, True, 'four'),
    (8, True, False, 'pair'),
])
def test_hy4_head_projection_dispatches_without_index_transfer(tokens, registered, four_registered, expected_variant):
    import ctypes

    from hipengine.core.runtime import MemcpyKind
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    w = object.__new__(Hy4Weights)
    w._closed = False
    name = 'blk.0.attn_k_b.weight'
    x = np.ones((tokens, 3, 32), dtype=np.float32)
    output = np.full((tokens, 3, 8), 2., dtype=np.float32)
    w._device = {name: (11, (3, 8, 32), Q.Q8_0, 0)}
    w._input, w._output = 1, output.ctypes.data
    w._max_input, w._max_output = x.size, output.size
    w._libraries = {Q.Q8_0: None}
    copies, launches, fallback = [], [], []

    def copy(dst, src, size, kind):
        copies.append((kind, size))
        if kind == MemcpyKind.DEVICE_TO_HOST:
            ctypes.memmove(dst, src, size)

    def linear(weight, operand, indices):
        assert weight == name and operand is x
        np.testing.assert_array_equal(indices, np.broadcast_to(np.arange(3), (tokens, 3)))
        fallback.append(weight)
        return output

    w.runtime = SimpleNamespace(memcpy=copy)
    w.linear = linear
    w._head_pairs = (lambda *args, **kw: launches.append(('pair', args))) if registered else None
    w._head_fourrows = (lambda *args, **kw: launches.append(('four', args))) if four_registered else None
    np.testing.assert_array_equal(w.project_heads(name, x), output)
    if registered:
        assert not fallback
        assert launches == [(expected_variant, (1, 11, w._output, tokens, 3, 32, 8))]
        assert copies == [(MemcpyKind.HOST_TO_DEVICE, x.nbytes), (MemcpyKind.DEVICE_TO_HOST, output.nbytes)]
    else:
        assert fallback == [name] and not launches and not copies


@pytest.mark.parametrize('rows,k,n,available', [
    (32, 8192, 3072, True), (32, 16384, 3072, True),
    (1, 8192, 3072, True), (24, 8192, 3072, True), (32, 4096, 3072, True),
    (32, 8192, 3080, True), (32, 8192, 3072, False),
])
def test_hy4_attention_output_tile_is_scoped(rows, k, n, available):
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    w = object.__new__(Hy4Weights)
    w._attn_output_rows8 = 'eight' if available else None
    w._dense_launch = lambda codec, *shape: ('existing', codec, *shape)
    expected = ('eight' if available and (rows, k, n) in ((32, 8192, 3072), (32, 16384, 3072))
                else ('existing', Q.Q8_0, rows, k, n))
    assert w._attention_output_launch(rows, k, n) == expected


@pytest.mark.parametrize('tokens,enabled,limit,codec,expected', [
    (32, True, 1024, 'Q8_0', True), (12, True, 1024, 'Q8_0', True),
    (1, True, 1024, 'Q8_0', False), (5, True, 1024, 'Q8_0', False),
    (32, False, 1024, 'Q8_0', False), (32, True, 1023, 'Q8_0', False),
    (32, True, 1024, 'Q4_K', False),
])
def test_hy4_prefill_attention_output_residency(tokens, enabled, limit, codec, expected):
    import ctypes

    from hipengine.core.runtime import MemcpyKind
    from hipengine.kernels.cpu_reference.hy4 import sigmoid
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    w = object.__new__(Hy4Weights)
    w._closed = False
    v_name, o_name = 'blk.0.attn_v_b.weight', 'blk.0.attn_output.weight'
    w._device = {v_name: (1, (4, 8, 32), Q.Q8_0, 0), o_name: (2, (8, 32), Q[codec], 0)}
    v = np.ones((tokens, 4, 32), dtype=np.float32)
    gate = np.linspace(-2, 2, tokens * 32, dtype=np.float32).reshape(tokens, 32)
    sample = np.tile(np.arange(32, dtype=np.float32), (tokens, 1))
    host_out = (sample * sigmoid(gate)).reshape(tokens, 4, 8).sum(axis=1)
    scratch_in, scratch_out, factor = np.empty_like(v), np.empty_like(gate), np.empty_like(gate)
    w._input, w._output, w._attn_factor = (a.ctypes.data for a in (scratch_in, scratch_out, factor))
    w._max_input, w._max_output, w._attn_factor_count = v.size, sample.size, limit
    w._libraries, w._attn_mul_library = {Q.Q8_0: object()}, object()
    events = []

    def copy(dst, src, size, kind):
        events.append((kind, size))
        ctypes.memmove(dst, src, size)

    def heads(src, weight, dst, rows, nh, k, n, **kw):
        events.append('heads')
        assert (src, weight, dst, rows, nh, k, n) == (w._input, 1, w._output, tokens, 4, 32, 8)
        np.testing.assert_array_equal(scratch_in, v)
        scratch_out[:] = sample

    def mul(src, factors, dst, count, **kw):
        events.append('mul')
        assert (src, factors, dst, count) == (w._output, w._attn_factor, w._input, sample.size)
        scratch_in.flat[:count] = (scratch_out * factor).flat

    def output(src, weight, dst, rows, k, n, **kw):
        events.append('output')
        assert (src, weight, dst, rows, k, n) == (w._input, 2, w._output, tokens, 32, 8)
        scratch_out.flat[:rows * n] = scratch_in.flat[:rows * k].reshape(rows, 4, 8).sum(axis=1).flat

    def host_heads(name, operand):
        assert name == v_name and operand is v
        events.append('host_heads')
        return sample.reshape(tokens, 4, 8)

    def host_output(name, operand):
        assert name == o_name
        events.append('host_output')
        return operand.reshape(tokens, 4, 8).sum(axis=1)

    w.runtime = SimpleNamespace(memcpy=copy)
    w._head_fourrows, w._attn_mul = heads, mul if enabled else None
    w._attn_output_rows8 = None
    w._dense_launch = lambda *args: output
    w.project_heads, w.linear = host_heads, host_output
    np.testing.assert_array_equal(w.prefill_attention_output(v_name, o_name, v, gate), host_out)
    if expected:
        assert events == [(MemcpyKind.HOST_TO_DEVICE, v.nbytes),
                          (MemcpyKind.HOST_TO_DEVICE, gate.nbytes), 'heads', 'mul', 'output',
                          (MemcpyKind.DEVICE_TO_HOST, host_out.nbytes)]
    else:
        assert events == ['host_heads', 'host_output']


def test_hy4_dense_group_shares_transfers():
    import ctypes

    from hipengine.core.runtime import MemcpyKind
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    w = object.__new__(Hy4Weights)
    w._closed = False
    w._device = {'a': (3, (8, 32), Q.Q8_0, 0), 'b': (4, (16, 32), Q.Q8_0, 0)}
    scratch = np.empty(48, dtype=np.float32)
    w._input, w._output = 1, scratch.ctypes.data
    w._max_input, w._max_output = 64, 48
    w._dense_tiles, w._libraries = {}, {Q.Q8_0: None}
    events = []

    def copy(dst, src, size, kind):
        events.append((kind, size))
        if kind == MemcpyKind.DEVICE_TO_HOST:
            ctypes.memmove(dst, src, size)

    def launch(x, weight, out, rows, k, n, **kwargs):
        assert (x, rows, k) == (1, 2, 32)
        np.ctypeslib.as_array((ctypes.c_float * (rows * n)).from_address(out)).fill(weight)
        events.append(weight)

    w.runtime = SimpleNamespace(memcpy=copy)
    w._launch = {Q.Q8_0: launch}
    x = np.ones((2, 32), dtype=np.float32)
    a, b = w.dense_group(('a', 'b'), x)
    assert a.shape == (2, 8) and b.shape == (2, 16)
    np.testing.assert_array_equal(a, 3)
    np.testing.assert_array_equal(b, 4)
    assert events == [(MemcpyKind.HOST_TO_DEVICE, x.nbytes), 3, 4,
                      (MemcpyKind.DEVICE_TO_HOST, scratch.nbytes)]
    w._max_output -= 1
    w.linear = lambda name, _: name
    assert w.dense_group(('a', 'b'), x) == ('a', 'b')


def test_hy4_expert_pair_map_keeps_original_routes_and_odd_tails():
    from hipengine.runtime.hy4_weights import _expert_pair_map

    ids = np.array([[3, 1, 2], [2, 3, 0], [3, 1, 4]], dtype=np.int64)
    actual = _expert_pair_map(ids)
    assert actual.dtype == np.int32 and actual.flags.c_contiguous
    np.testing.assert_array_equal(actual, [[0, 5, -1], [1, 1, 7], [2, 2, 3],
                                          [3, 0, 4], [3, 6, -1], [4, 8, -1]])


def test_hy4_paired_selected_projections_share_transfers():
    import ctypes

    from hipengine.core.runtime import MemcpyKind
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    calls = []
    scratch = np.empty((2, 4, 8), dtype=np.float32)

    def copy(dst, src, size, kind):
        calls.append((kind, size))
        if kind == MemcpyKind.DEVICE_TO_HOST:
            ctypes.memmove(dst, src, size)

    def launch(x, ids, weight, out, x_rows, rows, experts, k, n, **kwargs):
        assert (x, ids, x_rows, rows, experts, k, n) == (1, 2, 2, 4, 3, 256, 8)
        values = np.ctypeslib.as_array((ctypes.c_float * (rows * n)).from_address(out))
        values.fill(weight)
        calls.append(weight)

    weights = object.__new__(Hy4Weights)
    weights._closed = False
    weights._device = {'gate': (3, (3, 8, 256), Q.Q4_K, 3456), 'up': (4, (3, 8, 256), Q.Q4_K, 3456)}
    weights._selected = {Q.Q4_K: launch}
    weights._pair_rows = None
    weights._selected_tiles = {}
    weights._libraries = {Q.Q4_K: None}
    weights._input, weights._indices, weights._output = 1, 2, scratch.ctypes.data
    weights._max_input, weights._max_selected, weights._max_output = 512, 4, 64
    weights.runtime = SimpleNamespace(memcpy=copy)
    x = np.ones((2, 256), dtype=np.float32)
    ids = np.array([[2, 1], [0, 2]], dtype=np.int64)
    gate, up = weights.selected_pair('gate', 'up', x, ids)
    assert gate.shape == up.shape == (2, 2, 8)
    np.testing.assert_array_equal(gate, 3)
    np.testing.assert_array_equal(up, 4)
    assert calls == [(MemcpyKind.HOST_TO_DEVICE, x.nbytes), (MemcpyKind.HOST_TO_DEVICE, ids.nbytes),
                     3, 4, (MemcpyKind.DEVICE_TO_HOST, scratch.nbytes)]
    weights._max_output = 32
    fallback = []
    weights.linear = lambda name, *_: fallback.append(name) or name
    assert weights.selected_pair('gate', 'up', x, ids) == ('gate', 'up')
    assert fallback == ['gate', 'up']


@pytest.mark.parametrize('batched', [False, True])
def test_hy4_routed_tail_keeps_intermediate_on_device(batched):
    import ctypes

    from hipengine.core.runtime import MemcpyKind
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    rows, routes, experts, k, n, m = (2 if batched else 1), 2, 3, 256, 8, 16
    x = np.ones((rows, routes, k) if batched else (routes, k), dtype=np.float32)
    ids = np.broadcast_to([2, 0], (rows, routes) if batched else (routes,))
    routing = np.full(ids.shape, .5, dtype=np.float32)
    events = []
    output = np.empty((rows, m), dtype=np.float32)
    weights = object.__new__(Hy4Weights)
    weights._closed = False
    weights._device = {'down': (11, (experts, n, k), Q.Q4_K, 0),
                       'up': (12, (m, n), Q.Q8_0, 0)}
    weights._input, weights._indices, weights._route_weights = 1, 2, 3
    weights._output = output.ctypes.data
    weights._max_input, weights._max_selected, weights._max_output = x.size, ids.size, rows * routes * n
    weights._libraries = {Q.Q4_K: None, Q.Q8_0: None}
    weights._routed_sum_library = None
    weights._selected_tiles = weights._dense_tiles = {}

    def copy(dst, src, size, kind):
        if kind == MemcpyKind.DEVICE_TO_HOST:
            assert src == weights._output
            ctypes.memmove(dst, src, size)
            events.append(('read', size))
        else:
            events.append(('write', dst, size))

    def project_down(*args, **kwargs):
        assert args == (1, 2, 11, weights._output, ids.size, ids.size, experts, k, n)
        events.append('down')

    def reduce(*args, **kwargs):
        assert args == (weights._output, 3, 1, rows, routes, n)
        events.append('sum')

    def project_up(*args, **kwargs):
        assert args == (1, 12, weights._output, rows, n, m)
        output.fill(7)
        events.append('up')

    weights.runtime = SimpleNamespace(memcpy=copy)
    weights._selected = {Q.Q4_K: project_down}
    weights._routed_sum = reduce
    weights._pair_rows = None
    weights._launch = {Q.Q8_0: project_up}
    actual = weights.routed_tail('down', 'up', x, ids, routing)
    assert actual.shape == (*ids.shape[:-1], m)
    np.testing.assert_array_equal(actual, 7)
    assert events == [('write', 1, x.nbytes), ('write', 2, ids.nbytes), ('write', 3, routing.nbytes),
                      'down', 'sum', 'up', ('read', output.nbytes)]

    events.clear()
    weights._max_output -= 1

    def fallback(name, activation, indices=None):
        events.append(name)
        if name == 'down':
            assert indices is ids
            return np.full((*ids.shape, n), 2, dtype=np.float32)
        np.testing.assert_array_equal(activation, 2)
        return np.full((*ids.shape[:-1], m), 7, dtype=np.float32)

    weights.linear = fallback
    np.testing.assert_array_equal(weights.routed_tail('down', 'up', x, ids, routing), actual)
    assert events == ['down', 'up']


def test_hy4_decode_expert_chain_reuses_only_compatible_staging():
    from hipengine.kernels.cpu_reference.hy4 import sigmoid
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    w = object.__new__(Hy4Weights)
    w._device = {'gate': (10, (3, 8, 16), Q.Q4_K, 0),
                 'down': (11, (3, 16, 8), Q.Q4_K, 0)}
    x = np.ones(16, dtype=np.float32)
    ids = np.array([2, 0], dtype=np.int64)
    routing = np.array([.25, .75], dtype=np.float32)
    gate = np.full((2, 8), 8, dtype=np.float32)
    up = np.full((2, 8), -9, dtype=np.float32)
    events = []

    def pair(first, second, value, indices, *, decode=False):
        assert decode and (first, second) == ('gate', 'up') and value is x and indices is ids
        events.append('pair')
        return gate, up, staged

    def tail(down, final, value, indices, weights, *, reuse_routes=False, decode=False):
        assert decode and (down, final) == ('down', 'final') and indices is ids and weights is routing
        np.testing.assert_array_equal(value, np.full_like(gate, 2) * sigmoid(np.full_like(gate, 2)) * -2)
        events.append(reuse_routes)
        return x

    w._selected_pair = pair
    w._routed_tail = tail
    for staged, codec, expected in ((True, Q.Q4_K, True), (False, Q.Q4_K, False), (True, Q.Q8_0, False)):
        w._device['down'] = (11, (3, 16, 8), codec, 0)
        assert w.decode_routed_experts('gate', 'up', 'down', 'final', x, ids, routing, 2.) is x
        assert events == ['pair', expected]
        events.clear()


def test_hy4_aligned_expert_headers_keep_other_routes():
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    weights = object.__new__(Hy4Weights)
    weights._decode_wavecol = object()
    parent = object()
    ids = np.arange(16)
    pick = weights._decode_expert_launch
    assert pick(Q.Q4_K, 1536, ids, parent) is weights._decode_wavecol
    assert pick(Q.Q4_K, 1536, ids[None], parent) is parent
    assert pick(Q.Q4_K, 13, ids, parent) is parent
    assert pick(Q.Q8_0, 1536, ids, parent) is parent
    weights._decode_wavecol = None
    assert pick(Q.Q4_K, 1536, ids, parent) is parent


def test_hy4_chunked_prefill_preserves_logits_and_continuation_state(monkeypatch):
    # The bitwise chunk/serial equivalence asserted here holds for the NumPy
    # reference path; the GPU attention path reorders fp32 reductions (covered
    # with tolerances in tests/test_gpu_hy4_attention.py).
    monkeypatch.setattr("hipengine.runtime.hy4_runner._GPU_ATTENTION", False)
    from hipengine.loading.hy4_gguf import Hy4Config
    from hipengine.runtime.hy4_runner import Hy4Session

    # Small hybrid trunk: one sliding and one sparse layer, one dense layer and
    # one routed layer, Engram on both; vocabulary ID 3 has no Engram entry.
    rng = np.random.default_rng(411)

    def hash_rows(layer, tokens, *, history):
        stream = (*((0,) * (2 - len(history))), *history, *tokens)
        rows = [[((a * 7 + b * 3 + c) if col == 0 else (b * 5 + c)) + 32 * layer
                 for col in range(2)] for a, b, c in zip(stream, stream[1:], stream[2:])]
        return np.asarray(rows), np.asarray(tokens) != 3

    layout = SimpleNamespace(layers=(0, 1), ngram_size=3, row_count=128, width=2, columns=2,
                             hash_rows=hash_rows)
    cfg = Hy4Config(layers=2, hidden=8, vocab=11, context=20, hc=2, eps=1e-4, hc_eps=1e-4,
                    hc_magnitude=2., q_rank=4, kv_rank=4, qk=6, value=4, rope=2,
                    rope_base=10000., swa_rope_base=8000., heads=(2, 1), window=3,
                    sliding=(True, False), indexed=(False, True), index_heads=2,
                    index_key=4, index_top_k=4, pool=2, dense_layers=1, dense_ff=5,
                    shared=1, experts=4, top_k=2, expert_ff=6, latent=4,
                    expert_scale=2., clamps=(2., 2.), engram=layout)
    dense = {name: rng.uniform(-.2, .2, shape).astype(np.float32)
             for name, shape in cfg.expected_shapes().items()}
    for name, arr in dense.items():
        if arr.ndim == 1 and 'norm' in name:
            arr.fill(1.)
    batch_projections = []
    routed_input_groups = []

    def dense_group(names, x):
        if names[0].endswith('.ffn_routed_down.weight'):
            routed_input_groups.append((names, x.ndim))
        return tuple(linear(name, x) for name in names)

    def linear(name, x, indices=None):
        weights = dense[name]
        if indices is None:
            if x.ndim == 2:
                batch_projections.append((name, len(x)))
            return np.einsum('nk,...k->...n', weights, x)
        indices = np.asarray(indices)
        if indices.ndim == 2:
            batch_projections.append((name, len(indices)))
        return np.einsum('...gnk,...gk->...gn', weights[indices],
                         x if x.ndim == indices.ndim + 1 else x[..., None, :])

    def routed_tail(down, up, x, ids, route_weights):
        return linear(up, np.sum(linear(down, x, ids) * route_weights[..., None], axis=-2))

    def decode_routed_experts(gate, up, down, final, x, ids, route_weights, limit):
        from hipengine.kernels.cpu_reference.hy4 import sigmoid

        g = np.minimum(linear(gate, x, ids), limit)
        u = np.clip(linear(up, x, ids), -limit, limit)
        return routed_tail(down, final, g * sigmoid(g) * u, ids, route_weights)

    def project_heads(name, x):
        return linear(name, x, np.broadcast_to(np.arange(x.shape[1]), x.shape[:2]))

    def attention_output(value_name, output_name, v, gate):
        from hipengine.kernels.cpu_reference.hy4 import sigmoid

        return linear(output_name, project_heads(value_name, v).reshape(len(v), -1) * sigmoid(gate))

    weights = SimpleNamespace(embedding=lambda t: dense['token_embd.weight'][t],
                              host=dense.__getitem__, optional_host=dense.get, linear=linear,
                              project_heads=project_heads, prefill_attention_output=attention_output,
                              dense_group=dense_group,
                              selected_pair=lambda a, b, x, ids: (linear(a, x, ids), linear(b, x, ids)),
                              routed_tail=routed_tail, decode_routed_experts=decode_routed_experts)
    requested = []
    read_threads = []
    main_thread = threading.get_ident()

    def read_rows(ids, valid):
        read_threads.append(threading.get_ident())
        requested.extend(tuple(int(v) for v in pair) for pair in ids[valid])
        return dense['per_layer_token_embd.weight'][ids] * valid[:, None, None]

    engram = SimpleNamespace(read_rows=read_rows)
    tokens = (1, 2, 3, 4, 5, 6, 7, 3, 8, 1, 2)
    serial = Hy4Session(cfg, weights, engram, 16)
    expected = [serial.step(t) for t in tokens]
    expected_rows = sorted(requested)
    requested.clear()
    read_threads.clear()
    batch_projections.clear()
    chunked = Hy4Session(cfg, weights, engram, 16, prompt_length=9)
    for first, end in ((0, 2), (2, 5), (5, 8), (8, 9)):
        np.testing.assert_array_equal(chunked.prefill_chunk(tokens[first:end]), expected[end - 1])
    assert any(thread != main_thread for thread in read_threads), "chunk prefill did not use helper prefetch"
    assert not [
        thread for thread in threading.enumerate()
        if thread.name == "hy4-engram-prefetch" and thread.is_alive()
    ]
    assert not routed_input_groups
    np.testing.assert_array_equal(chunked.step(tokens[9]), expected[9])
    np.testing.assert_array_equal(chunked.step(tokens[10]), expected[10])
    routed_inputs = ('blk.1.ffn_routed_down.weight', 'blk.1.ffn_gate_shexp.weight', 'blk.1.ffn_up_shexp.weight')
    assert routed_input_groups == [(routed_inputs, 1)] * 2
    assert sorted(requested) == expected_rows
    assert chunked.position == serial.position and chunked.history == serial.history
    for actual, target in zip(chunked.keys, serial.keys, strict=True):
        np.testing.assert_array_equal(actual[:len(tokens)], target[:len(tokens)])
    for actual, target in zip(chunked.pools[1], serial.pools[1], strict=True):
        np.testing.assert_array_equal(actual[:len(tokens) // cfg.pool], target[:len(tokens) // cfg.pool])
    assert ('blk.0.attn_k_b.weight', 3) in batch_projections
    assert ('blk.1.ffn_down_exps.weight', 3) in batch_projections

    interrupted = Hy4Session(cfg, weights, engram, 16)
    checks = 0

    def cancel_mid_chunk():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise TimeoutError('interrupted prefill')

    with pytest.raises(TimeoutError, match='interrupted prefill'):
        interrupted.prefill_chunk(tokens[:3], check=cancel_mid_chunk)
    assert interrupted.position == 0 and interrupted.history == ()
    with pytest.raises(RuntimeError, match='incomplete step'):
        interrupted.step(tokens[0])


def test_hy4_forcing_uses_request_capacity_and_releases_sessions():
    from threading import RLock
    from hipengine.generation.hy4_gguf import Hy4GGUFGenerator, Hy4ForcingRunner
    from scripts.quality_gate import forcing_runner, teacher_force

    events = []
    class Session:
        def prefill_chunk(self, ids, *, logits, check):
            events.append((tuple(ids), logits))
            return np.arange(8) if logits else None

        def step(self, token):
            if token == 6:
                raise ValueError('bad step')
            events.append(token)
            return np.arange(8)

        def close(self):
            events.append('close')

    g = object.__new__(Hy4GGUFGenerator)
    g.reuse = PromptReuse(64)
    g._lock = RLock()
    g._owner = None
    g.model = SimpleNamespace(config=SimpleNamespace(vocab=8))
    g.max_sequence_length = 20480
    g.prepare = lambda: None
    g.weights = SimpleNamespace(prefill_rows=2)
    g._make_session = lambda n, length: events.append((n, length)) or Session()
    g.runner = Hy4ForcingRunner(g)
    runner = forcing_runner(g)
    result = teacher_force(runner, [1, 2, 3], [4, 5, 7])
    assert result.argmax == [7, 7, 7]
    assert events == [(5, 3), ((1, 2), False), ((3,), True), 4, 5]
    runner.reset()
    runner.reset()
    assert events.count('close') == 1
    with pytest.raises(RuntimeError):
        runner.step(1)
    with pytest.raises(ValueError, match='bad step'):
        teacher_force(runner, [2], [6, 1])
    assert events[-1] == 'close'
    with pytest.raises(ValueError):
        teacher_force(runner, [], [4])
    with pytest.raises(ValueError):
        teacher_force(runner, [8], [4])
    g.max_sequence_length = 2
    with pytest.raises(ValueError):
        teacher_force(runner, [1, 2], [3, 4])
    assert runner.prefill([3]).logits.shape == (8,)
    g.close()
    assert events.count('close') == 3


def test_hy4_generator_keeps_prompt_history_and_stops_without_advancing(monkeypatch):
    from threading import RLock

    from hipengine.generation import hy4_gguf
    from hipengine.generation.registry import GenerationRequest

    calls = []

    class Session:
        def __init__(self, config, weights, engram, needed, *, prompt_length):
            assert needed == 5 and prompt_length == 2

        def step(self, token, *, logits=True):
            calls.append((token, logits))
            return np.array([0., 1., 2., 3.]) if logits else None

    monkeypatch.setattr(hy4_gguf, "Hy4Session", Session)
    g = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    g.reuse = PromptReuse(64)
    g.model = SimpleNamespace(config=SimpleNamespace(vocab=4))
    g.weights = g.engram = None
    g._lock = RLock()
    g.max_sequence_length = 8
    g.prepare = lambda: None
    g.tokenizer = SimpleNamespace(eos_token_id=3, decode=lambda ids, **_: str(tuple(ids)),
                                  incremental_decoder=lambda: SimpleNamespace(feed=lambda _: ""))
    out, = g.generate_detailed(GenerationRequest(((1, 2),), 4, 0., 1., False))
    assert calls == [(1, False), (2, True)]
    assert out.generated_token_ids == (3,)
    assert out.text == "()"
    assert out.finish_details.reason == "eos"
    assert out.prompt_tokens == 2
