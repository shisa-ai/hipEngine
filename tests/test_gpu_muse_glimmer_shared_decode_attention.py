"""GPU tier: Muse Glimmer shared-row WMMA decode/verify attention.

The kernel replaces per-row decode attention for both AR decode and the exact
DFlash block verify, so it carries two contracts:

* Outer floor vs the f32 CPU reference over the same BF16 operands
  (max |err| <= 0.02 on BF16 outputs), for decode and multi-row causal blocks,
  with and without the sliding window.
* Verify exactness: row i of a block equals a tokens=1 call at that row's
  position bit-for-bit, on both sides of split boundaries and for SWA windows
  that start mid-tile; the device ``key_end`` (decode-graph) path equals the
  host one.
"""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

try:
    ctypes.CDLL("libamdhip64.so")
    _HIP = True
except OSError:
    _HIP = False

pytestmark = pytest.mark.skipif(not _HIP, reason="ROCm runtime not available")

N_Q, N_KV, D = 32, 2, 128
SPLIT_KEYS, N_BLOCKS = 64, 16


def _bf16(x: np.ndarray) -> np.ndarray:
    from hipengine.loading.materialize import float_array_to_bf16_bits
    return float_array_to_bf16_bits(np.asarray(x, dtype=np.float32))


def _f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


class _Bufs:
    def __init__(self):
        from hipengine.core.hip import get_hip_runtime
        self.rt = get_hip_runtime()
        self.items = []

    def up(self, a):
        from hipengine.core.memory import copy_host_array_to_device, malloc
        b = malloc(max(a.nbytes, 2), runtime=self.rt)
        copy_host_array_to_device(b, np.ascontiguousarray(a), runtime=self.rt)
        self.items.append(b)
        return b

    def read(self, b, shape, dtype=np.uint16):
        from hipengine.core.memory import copy_device_to_host
        out = np.empty(shape, dtype=dtype)
        self.rt.device_synchronize()
        copy_device_to_host(out.ctypes.data, b, out.nbytes, runtime=self.rt)
        return out

    def close(self):
        from hipengine.core.memory import free
        for b in reversed(self.items):
            free(b, runtime=self.rt)


def _attend(bufs, q, kc, vc, *, key_end, tokens, window, gate=None, key_end_dev=0, paths=0,
            blocks=N_BLOCKS):
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_decode_attention_shared,
    )

    dq = bufs.up(q)
    out = bufs.up(np.zeros(tokens * N_Q * D, np.uint16))
    parts = bufs.up(np.zeros(blocks * tokens * N_Q * 130, np.float32))
    muse_glimmer_decode_attention_shared(
        dq.ptr, kc.ptr, vc.ptr, out.ptr, parts.ptr, n_q_heads=N_Q, n_kv_heads=N_KV,
        key_begin=0, key_end=key_end, split_keys=SPLIT_KEYS, n_blocks=blocks,
        tokens=tokens, window=window, scale=D ** -0.5,
        gate_ptr=0 if gate is None else gate.ptr, key_end_dev=key_end_dev, runtime=bufs.rt,
        paths_ptr=paths,
    )
    return bufs.read(out, (tokens, N_Q * D))


def _cache(rng, keys):
    return _bf16(rng.standard_normal(keys * N_KV * D)), _bf16(rng.standard_normal(keys * N_KV * D))


@pytest.mark.parametrize("keys,tokens,window", [
    (37, 1, 0), (512, 1, 0), (3000, 1, 2048), (1100, 5, 0), (2500, 5, 1000), (700, 12, 0),
])
def test_shared_attention_matches_cpu_reference(keys, tokens, window) -> None:
    from hipengine.kernels.cpu_reference.muse_glimmer import gqa_attention

    rng = np.random.default_rng(keys * 7 + tokens)
    q = _bf16(rng.standard_normal(tokens * N_Q * D) * 0.5)
    kb, vb = _cache(rng, keys)
    bufs = _Bufs()
    try:
        got = _f32(_attend(bufs, q, bufs.up(kb), bufs.up(vb), key_end=keys, tokens=tokens,
                           window=window)).reshape(tokens, N_Q, D)
    finally:
        bufs.close()
    pos = np.arange(keys - tokens, keys)[:, None]
    key = np.arange(keys)[None, :]
    mask = key <= pos
    if window:
        mask &= key > pos - window
    ref = gqa_attention(_f32(q).reshape(tokens, N_Q, D), _f32(kb).reshape(keys, N_KV, D),
                        _f32(vb).reshape(keys, N_KV, D), mask, n_heads=N_Q,
                        n_kv_heads=N_KV, scale=D ** -0.5)
    assert np.isfinite(got).all()
    err = float(np.abs(got - ref).max())
    assert err <= 0.02, f"keys={keys} tokens={tokens} window={window}: max|err| {err}"


@pytest.mark.parametrize("key_end,tokens,window", [
    (64 * 7 + 3, 5, 0),       # block straddles a split boundary
    (64 * 40, 5, 0),          # block ends exactly on a split boundary
    (64 * 50 + 9, 8, 300),    # SWA window starting mid-tile, full wave group
    (64 * 33 + 1, 13, 2048),  # two token groups, window
    (5, 5, 0),                # whole context is the block
])
def test_verify_rows_equal_decode_steps(key_end, tokens, window) -> None:
    rng = np.random.default_rng(key_end + tokens)
    q = _bf16(rng.standard_normal(tokens * N_Q * D) * 0.5)
    gate = _bf16(rng.standard_normal(tokens * N_Q * D) * 4)
    kb, vb = _cache(rng, key_end)
    bufs = _Bufs()
    try:
        kc, vc = bufs.up(kb), bufs.up(vb)
        dg = bufs.up(gate)
        block = _attend(bufs, q, kc, vc, key_end=key_end, tokens=tokens, window=window, gate=dg)
        row_q = q.reshape(tokens, N_Q * D)
        row_g = gate.reshape(tokens, N_Q * D)
        for i in range(tokens):
            gi = bufs.up(row_g[i])
            single = _attend(bufs, row_q[i], kc, vc, key_end=key_end - tokens + i + 1,
                             tokens=1, window=window, gate=gi)
            np.testing.assert_array_equal(single[0], block[i], err_msg=f"row {i}")
    finally:
        bufs.close()


def test_device_key_end_matches_host_key_end() -> None:
    rng = np.random.default_rng(3)
    keys = 64 * 9 + 5
    q = _bf16(rng.standard_normal(N_Q * D) * 0.5)
    kb, vb = _cache(rng, keys + 100)
    bufs = _Bufs()
    try:
        kc, vc = bufs.up(kb), bufs.up(vb)
        host = _attend(bufs, q, kc, vc, key_end=keys, tokens=1, window=2048)
        dev_end = bufs.up(np.asarray([keys], dtype=np.int64))
        # The host extent is a capacity bound when the device extent is given.
        dev = _attend(bufs, q, kc, vc, key_end=keys + 100, tokens=1, window=2048,
                      key_end_dev=dev_end.ptr)
        np.testing.assert_array_equal(dev, host)
    finally:
        bufs.close()


@pytest.mark.parametrize('live,split,blocks', [(63, 64, 16), (64, 64, 16), (65, 64, 16),
                                             (67, 64, 16), (111, 48, 3), (145, 48, 3)])
@pytest.mark.parametrize('tree', [False, True])
def test_empty_split_suffix_is_neither_read_nor_written(live, split, blocks, tree):
    """A one-key window can use a late split or wrap back to the first block."""
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_decode_attention_shared,
    )

    paths = np.array([[1, 0, 0, 0, 0], [2, 0, 1, 0, 0], [2, 0, 2, 0, 0], [3, 0, 2, 3, 0]], np.int32)
    tokens, capacity = len(paths), live + split
    v = np.random.default_rng(live).integers(-64, 65, (capacity, N_KV, D))
    # A stale finite maximum can dominate the softmax, unlike an empty (-inf) slot.
    stale = np.full((blocks, tokens, N_Q, D + 2), 120., np.float32)
    bufs = _Bufs()
    try:
        q = bufs.up(np.zeros((tokens, N_Q, D), np.uint16))
        out = bufs.up(np.zeros((tokens, N_Q, D), np.uint16))
        parts = bufs.up(stale)
        muse_glimmer_decode_attention_shared(
            q.ptr, bufs.up(np.zeros_like(v, dtype=np.uint16)).ptr, bufs.up(_bf16(v)).ptr,
            out.ptr, parts.ptr, n_q_heads=N_Q, n_kv_heads=N_KV, key_begin=11,
            key_end=capacity if tree else live, split_keys=split, n_blocks=blocks,
            tokens=tokens, window=1, scale=D ** -0.5, runtime=bufs.rt,
            key_end_dev=bufs.up(np.array([live], np.int64)).ptr if tree else 0,
            paths_ptr=bufs.up(paths).ptr if tree else 0, gate_ptr=q.ptr if tree else 0,
        )
        # Each row sees only its own physical value. A zero gate halves it.
        expected = np.repeat(v[live - tokens:live], N_Q // N_KV, axis=1)
        np.testing.assert_array_equal(bufs.read(out, expected.shape), _bf16(expected * (.5 if tree else 1.)))
        active = min(blocks, (live + split - 1) // split)
        np.testing.assert_array_equal(bufs.read(parts, stale.shape, np.float32)[active:], stale[active:])
    finally:
        bufs.close()


@pytest.mark.parametrize('prefix,window', [(0, 0), (62, 17), (1023, 0), (2050, 2048)])
def test_tree_rows_equal_isolated_branch_decode(prefix, window):
    rng = np.random.default_rng(312)
    parents = [-1, 0, 0, 2, 1, 3, 2, 6]
    n = len(parents)
    paths = np.full((n, n + 1), -1, np.int32)
    branches = []
    for row, parent in enumerate(parents):
        branch = ([] if parent < 0 else branches[parent]) + [row]
        branches.append(branch)
        paths[row, :1 + len(branch)] = [len(branch), *branch]
    q = _bf16(rng.standard_normal((n, N_Q * D)))
    k, v = (x.reshape(prefix + n, -1) for x in _cache(rng, prefix + n))
    bufs = _Bufs()
    try:
        end = bufs.up(np.array([prefix + n], np.int64))
        got = _attend(bufs, q, bufs.up(k), bufs.up(v), key_end=prefix + n,
                      tokens=n, window=window, key_end_dev=end.ptr, paths=bufs.up(paths).ptr)
        for row, branch in enumerate(branches):
            indices = np.r_[0:prefix, prefix + np.array(branch)]
            expected = _attend(bufs, q[row], bufs.up(k[indices]), bufs.up(v[indices]),
                               key_end=len(indices), tokens=1, window=window)
            np.testing.assert_array_equal(got[row], expected[0])
    finally:
        bufs.close()


@pytest.mark.parametrize('blocks,group_rows', [(16, 4), (32, 4), (63, 4), (64, 2), (65, 2)])
def test_full_tree_shares_prefix_but_not_branch_keys(blocks, group_rows):
    """Move a mixed tile across a split and a wrap without recapturing."""
    from contextlib import ExitStack

    from hipengine.core.memory import copy_host_array_to_device
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_decode_attention_shared,
    )

    rng = np.random.default_rng(6741)
    n, window = 16, 81
    capacity = blocks * SPLIT_KEYS + n
    paths = np.full((n, n + 1), -1, np.int32)
    branches = []
    for row in range(n):
        branch = ([] if not row else branches[(row - 1) // 2]) + [row]
        branches.append(branch)
        paths[row, :1 + len(branch)] = [len(branch), *branch]
    q = _bf16(rng.standard_normal((n, N_Q * D)))
    k, v = (x.reshape(capacity, -1) for x in _cache(rng, capacity))
    with ExitStack() as stack:
        bufs = _Bufs()
        stack.callback(bufs.close)
        rt = bufs.rt
        dq, dk, dv, rows = map(bufs.up, (q, k, v, paths))
        end = bufs.up(np.array([capacity], np.int64))
        out = bufs.up(np.zeros_like(q))
        parts = bufs.up(np.full(blocks * n * N_Q * 130, 123., np.float32))
        stream = rt.stream_create(nonblocking=True)
        stack.callback(rt.stream_destroy, stream)
        rt.stream_begin_capture(stream)
        try:
            muse_glimmer_decode_attention_shared(
                dq.ptr, dk.ptr, dv.ptr, out.ptr, parts.ptr, n_q_heads=N_Q, n_kv_heads=N_KV,
                key_begin=0, key_end=capacity, key_end_dev=end.ptr, split_keys=SPLIT_KEYS,
                n_blocks=blocks, tokens=n, window=window, scale=D ** -0.5, paths_ptr=rows.ptr,
                stream=stream, runtime=rt)
        finally:
            graph = rt.stream_end_capture(stream)
        stack.callback(rt.graph_destroy, graph)
        executable = rt.graph_instantiate(graph)
        stack.callback(rt.graph_exec_destroy, executable)
        for prefix in (blocks * SPLIT_KEYS - 1, 0, 61, 64, 173):
            copy_host_array_to_device(end, np.array([prefix + n], np.int64), runtime=rt)
            rt.graph_launch(executable, stream)
            got = bufs.read(out, q.shape)
            for row, branch in enumerate(branches):
                indices = np.r_[0:prefix, prefix + np.array(branch)]
                expected = _attend(bufs, q[row], bufs.up(k[indices]), bufs.up(v[indices]),
                                   key_end=len(indices), tokens=1, window=window, blocks=blocks)
                np.testing.assert_array_equal(got[row], expected[0])
        # A split and its merge, not separate prefix and suffix dispatches.
        nodes = [rt.graph_kernel_node_params(node) for node in rt.graph_nodes(graph)]
        assert len(nodes) == 2
        group, = (node for node in nodes if node.gridDim.y == N_KV)
        assert group.blockDim.x == group_rows * 32
        assert group.gridDim.z * group_rows == n


@pytest.mark.parametrize('dim', [64, 126, 128, 130])
def test_tree_rotary_replays_physical_slots_and_repeated_positions(dim):
    """Siblings share rotary positions, not cache slots. Move the tree without recapture."""
    from contextlib import ExitStack

    from hipengine.core.memory import copy_host_array_to_device
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_qk_norm_rope_kv_append,
    )

    rng = np.random.default_rng(341)
    tokens, capacity, queries = 16, 64, 7
    q, k, v = [_bf16(rng.standard_normal((tokens, h, dim))) for h in (queries, N_KV, N_KV)]
    qw, kw = [rng.uniform(.1, 1.8, dim).astype('f') for _ in range(2)]
    angles = rng.uniform(-3, 3, (capacity, dim)).astype('f')
    poison = np.full((capacity, N_KV, dim), 0x7fc0, np.uint16)

    def rotated(src, weights, positions):
        x = _f32(src).astype(np.float64)
        x *= weights / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)
        paired = np.concatenate((-x[..., dim // 2:], x[..., :dim // 2]), axis=-1)
        phase = angles[positions, None].astype(np.float64)
        return x * np.cos(phase) + paired * np.sin(phase)

    with ExitStack() as stack:
        bufs = _Bufs()
        stack.callback(bufs.close)
        rt = bufs.rt
        inputs = [bufs.up(a).ptr for a in (q, k, v, qw, kw, np.cos(angles), np.sin(angles))]
        pos = bufs.up(np.zeros(tokens, np.int64))
        out, kc, vc = map(bufs.up, (np.zeros_like(q), poison, poison))
        stream = rt.stream_create(nonblocking=True)
        stack.callback(rt.stream_destroy, stream)
        rt.stream_begin_capture(stream)
        try:
            muse_glimmer_qk_norm_rope_kv_append(
                *inputs, pos.ptr, out.ptr, kc.ptr, vc.ptr, eps=1e-5, n_q_heads=queries,
                n_kv_heads=N_KV, head_dim=dim, max_positions=capacity, tokens=tokens,
                tree=True, stream=stream, runtime=rt,
            )
        finally:
            graph = rt.stream_end_capture(stream)
        stack.callback(rt.graph_destroy, graph)
        node, = rt.graph_nodes(graph)
        assert rt.graph_kernel_node_params(node).blockDim.x == (32 if dim == 128 else 256)
        exe = rt.graph_instantiate(graph)
        stack.callback(rt.graph_exec_destroy, exe)
        for start in (capacity - tokens, 0):
            positions = start + (np.arange(tokens, dtype=np.int64) + 1) // 2
            copy_host_array_to_device(pos, positions, runtime=rt)
            for cache in (kc, vc):
                copy_host_array_to_device(cache, poison, runtime=rt)
            rt.graph_launch(exe, stream)
            used = slice(start, start + tokens)
            cached = bufs.read(kc, poison.shape)
            for got, ref in ((bufs.read(out, q.shape), rotated(q, qw, positions)),
                             (cached[used], rotated(k, kw, positions))):
                assert np.linalg.norm(_f32(got) - ref) <= .008 * np.linalg.norm(ref)
            cached[used] = poison[used]
            np.testing.assert_array_equal(cached, poison)
            expected = poison.copy()
            expected[used] = v
            np.testing.assert_array_equal(bufs.read(vc, poison.shape), expected)


@pytest.mark.parametrize('tokens,prefix,window,blocks,tree', [
    (1, 0, 0, 16, False), (7, 62, 17, 16, True), (16, 512, 0, 16, False),
    (16, 1023, 2048, 32, True), (16, 4095, 2048, 64, True), (17, 2049, 2048, 64, False),
    (32, 4128, 257, 64, True),
])
def test_gated_attention_prepares_exact_int8_groups(hip_test_target_arch, tokens, prefix, window, blocks, tree):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('requires the gfx1100 uniform verifier')
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import (
        muse_glimmer_decode_attention_shared,
    )
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import prepare, workspace_bytes
    from hipengine.kernels.registry import resolve

    fused = resolve(backend='hip_gfx1100', layer='attention_decode', quant='bf16',
                    variant='muse_glimmer_gated_int8')
    rng = np.random.default_rng(prefix + tokens)
    bufs = _Bufs()
    try:
        width, keys = N_Q * D, prefix + tokens
        q, gate = [bufs.up(_bf16(rng.normal(0, sd, (tokens, width)))) for sd in (.5, 4)]
        k, v = _cache(rng, keys)
        if not prefix:
            v.fill(0)
        inputs = (q.ptr, bufs.up(k).ptr, bufs.up(v).ptr)
        paths = np.zeros((tokens, tokens + 1), np.int32)
        for row in range(tokens):
            if row:
                paths[row] = paths[(row - 1) // 2]
            paths[row, 0] += 1
            paths[row, paths[row, 0]] = row
        kw = dict(n_q_heads=N_Q, n_kv_heads=N_KV, key_begin=0, key_end=keys + 37 if tree else keys,
                  split_keys=SPLIT_KEYS, n_blocks=blocks, tokens=tokens, window=window, scale=D**-0.5,
                  key_end_dev=bufs.up(np.array([keys], np.int64)).ptr if tree else 0, gate_ptr=gate.ptr,
                  paths_ptr=bufs.up(paths).ptr if tree else 0, runtime=bufs.rt)
        partials = bufs.up(np.full(blocks * tokens * N_Q * 130, 120., np.float32))
        out = bufs.up(np.zeros(tokens * width, np.uint16))
        size = workspace_bytes(tokens, width)
        scratch = bufs.up(np.zeros(size, np.uint8))
        muse_glimmer_decode_attention_shared(*inputs, out.ptr, partials.ptr, **kw)
        prepare(out.ptr, scratch.ptr, tokens, width, runtime=bufs.rt)
        expected = bufs.read(scratch, size, np.uint8)
        for poison in (0, 255):
            dst = bufs.up(np.full(size + 128, poison, np.uint8))
            fused(*inputs, dst.ptr + 64, partials.ptr, **kw)
            data = bufs.read(dst, size + 128, np.uint8)
            np.testing.assert_array_equal(data[64:-64], expected)
            assert (data[:64] == poison).all() and (data[-64:] == poison).all()
    finally:
        bufs.close()


def test_masked_keys_cannot_move_a_verify_row() -> None:
    """Real-model case (layer call 13 of a 5-row verify at key_end 35, captured
    from Muse Glimmer greedy decode). Before each wave zeroed the K/V of keys
    its row cannot see, row 2 differed from its decode step by one BF16 ulp
    (0xb6e3 vs 0xb6e2): the f16 WMMA is not exactly invariant to V entries
    multiplied by a zero probability."""

    from pathlib import Path

    case = np.load(Path(__file__).parent.parent / "fixtures" / "muse_glimmer"
                   / "shared_attention_masked_v_case.npz")
    key_end, tokens, window = int(case["key_end"]), int(case["tokens"]), int(case["window"])
    q = case["Q"]
    bufs = _Bufs()
    try:
        kc, vc = bufs.up(case["K"]), bufs.up(case["V"])
        block = _attend(bufs, q, kc, vc, key_end=key_end, tokens=tokens, window=window)
        rows = q.reshape(tokens, N_Q * D)
        for i in range(tokens):
            single = _attend(bufs, rows[i], kc, vc, key_end=key_end - tokens + i + 1,
                             tokens=1, window=window)
            np.testing.assert_array_equal(single[0], block[i], err_msg=f"row {i}")
    finally:
        bufs.close()
