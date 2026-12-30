"""GPU tier: Muse Glimmer 1.5 DFlash2 kernels vs the CPU reference.

Covers the F32-base grouped dynamic conv (Muse's ``conv_base`` is F32 while
hidden/dynamic are BF16) and the reused top-16 + candidate-selector walk.
Inputs are BF16-rounded in the oracle to isolate kernel math.
"""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest

from hipengine.kernels.cpu_reference.dflash2 import (
    candidate_selector_select,
    dflash2_topk,
    grouped_dynamic_convolve,
)


def _has_gpu() -> bool:
    try:  # noqa: SIM105
        from hipengine.core.hip import get_hip_runtime
    except Exception:
        return False
    try:
        get_hip_runtime()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _has_gpu(), reason="HIP runtime not available")


def _to_bf16_bits(x_f32: np.ndarray) -> np.ndarray:
    bits = x_f32.view(np.uint32)
    lsb = (bits >> 16) & 1
    return ((bits + 0x7FFF + lsb) >> 16).astype(np.uint16)


def _from_bf16_bits(x_u16: np.ndarray) -> np.ndarray:
    return (x_u16.astype(np.uint32) << 16).view(np.float32)


@pytest.fixture(scope="module")
def _dflash2_lib(hip_test_target_arch):
    from hipengine.kernels.backends import hip_target_arch_environment
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import build_dflash2

    compiler_file = os.environ.get("HIPENGINE_COMPILER_VERSION_FILE")
    compiler_version = pathlib.Path(compiler_file).read_text(encoding="utf-8") if compiler_file else None
    with hip_target_arch_environment(hip_test_target_arch):
        return build_dflash2(load=True, compiler_version=compiler_version)


@pytest.fixture(scope="module")
def _runtime():
    from hipengine.core.hip import get_hip_runtime

    return get_hip_runtime()


def test_host_tree_matches_heap_and_defers_ambiguous_edges(_dflash2_lib):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_host_tree
    from hipengine.speculative.dflash2_tree import proposal_tree

    def select(ids, scores):
        return dflash2_host_tree(ids, scores, library=_dflash2_lib)

    kwargs = dict(anchor=561, position=1331, budget=15)
    rng = np.random.default_rng(748361)
    ids = np.arange(240, dtype=np.int32).reshape(15, 16)
    for scale in (.01, 1., 8., 450.):
        for _ in range(12):
            scores = rng.standard_normal((15, 16, 16), dtype=np.float32) * np.float32(scale)
            expected = proposal_tree(ids, scores, **kwargs)
            assert select(ids, scores) is not None
            assert proposal_tree(ids, scores, select=select, **kwargs) == expected

    # A tie late in an otherwise certain chain must discard the whole
    # partial result. Even the final few bits can change the parent order.
    scores.fill(-100)
    scores[:, :, 5] = 0
    for gap in (0., 1.e-15, -1.e-15, 2.**-33, 2.**-31):
        scores[-1, 5, 0] = gap
        assert (select(ids, scores) is None) == (abs(gap) < 2.**-32)
        assert proposal_tree(ids, scores, select=select, **kwargs) == proposal_tree(ids, scores, **kwargs)
    scores[-1, 5, 0] = -100
    assert select(ids, scores) is not None
    assert select(ids[:, ::-1], scores) is None
    assert select(ids, scores.astype(np.float64)) is None
    assert select(ids[:1], scores[:1]) is None
    misaligned = np.ndarray(scores.shape, dtype=np.float32, buffer=bytearray(scores.nbytes + 1), offset=1)
    assert select(ids, misaligned) is None

    scores[-1, -1, -1] = np.nan  # Invalid even for an unreachable predecessor.
    with pytest.raises(ValueError, match='finite'):
        proposal_tree(ids, scores, select=select, **kwargs)
    scores[-1, -1, -1] = 0
    for value, error in ((-1, 'nonnegative'), (ids[-1, 0], 'duplicate')):
        ids[-1, -1] = value
        with pytest.raises(ValueError, match=error):
            proposal_tree(ids, scores, select=select, **kwargs)


def _upload(runtime, bufs, array, dtype=None):
    from hipengine.core.memory import copy_host_to_device, host_array_ptr, malloc

    arr = np.ascontiguousarray(array, dtype=dtype if dtype is not None else array.dtype)
    buf = malloc(arr.nbytes, runtime=runtime)
    bufs.append(buf)
    copy_host_to_device(buf, host_array_ptr(arr), runtime=runtime)
    return buf


def _download(runtime, buf, shape, dtype):
    from hipengine.core.memory import copy_device_to_host, host_array_ptr

    arr = np.empty(shape, dtype=dtype)
    copy_device_to_host(host_array_ptr(arr), buf, runtime=runtime)
    return arr


def _free_all(runtime, bufs):
    from hipengine.core.memory import free

    for buf in reversed(bufs):
        free(buf, runtime=runtime)


@pytest.mark.parametrize("rows", [1, 5, 16])
@pytest.mark.parametrize("hidden_size", [512, 6656])
def test_dflash2_grouped_conv_f32base_matches_oracle(
    _dflash2_lib, _runtime, rows, hidden_size
):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
        dflash2_grouped_conv_f32base,
    )

    group_size = 16
    groups = hidden_size // group_size
    kernel_size = 2
    rng = np.random.default_rng(0xDF2B1 + rows * 17 + hidden_size)
    hidden_f32 = rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.5
    dyn_f32 = rng.standard_normal((rows, 2 * kernel_size * groups), dtype=np.float32) * 0.1
    base_f32 = rng.standard_normal((2, kernel_size, hidden_size), dtype=np.float32) * 0.2
    hidden_bf = _to_bf16_bits(hidden_f32)
    dyn_bf = _to_bf16_bits(dyn_f32)
    hidden_oracle = _from_bf16_bits(hidden_bf)
    dyn_oracle = _from_bf16_bits(dyn_bf).reshape(rows, 2, kernel_size, groups)

    bufs = []
    try:
        hidden_dev = _upload(_runtime, bufs, hidden_bf)
        dyn_dev = _upload(_runtime, bufs, dyn_bf)
        for side in (0, 1):
            base_side = np.ascontiguousarray(base_f32[side])
            base_dev = _upload(_runtime, bufs, base_side)
            out_dev = _upload(_runtime, bufs, np.zeros((rows, hidden_size), np.uint16))
            dflash2_grouped_conv_f32base(
                hidden_dev.ptr, dyn_dev.ptr, base_dev.ptr, out_dev.ptr,
                rows, hidden_size, group_size, kernel_size,
                dyn_offset=side * kernel_size * groups,
                dyn_stride=2 * kernel_size * groups,
                library=_dflash2_lib, runtime=_runtime,
            )
            _runtime.device_synchronize()
            got = _from_bf16_bits(_download(_runtime, out_dev, (rows, hidden_size), np.uint16))
            oracle = grouped_dynamic_convolve(
                hidden_oracle[None], dyn_oracle[None, :, side], base_side, group_size
            )[0]
            oracle_round = _from_bf16_bits(_to_bf16_bits(oracle))
            scale = max(float(np.max(np.abs(oracle_round))), 1.0)
            np.testing.assert_allclose(got, oracle_round, atol=1e-3 * scale, rtol=1e-3)
    finally:
        _free_all(_runtime, bufs)


@pytest.mark.parametrize('rows,k', [(1, 256), (5, 512), (15, 6400), (16, 6656), (17, 6912), (16, 8192)])
def test_draft_conv_producers_match_unfused(hip_test_target_arch, _runtime, rows, k):
    if hip_test_target_arch != 'gfx1100':
        pytest.skip('requires the gfx1100 Glimmer draft producers')
    from hipengine.kernels.hip_gfx1100.fused.gguf_ops import gguf_bf16_add
    from hipengine.kernels.hip_gfx1100.gemma4.gemma4_norm import gemma4_rmsnorm_f32w_bf16
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import prepare, workspace_bytes
    from hipengine.kernels.registry import resolve

    spec = dict(backend='hip_gfx1100', layer='dflash2_grouped_conv_f32base', quant='bf16')
    conv = resolve(**spec)
    before = resolve(**spec, variant='group_int8')
    after = resolve(**spec, variant='add_norm')
    rng = np.random.default_rng(rows * 31 + k)
    x, skip = [_to_bf16_bits(rng.standard_normal((rows, k), dtype=np.float32)) for _ in range(2)]
    x[0, :256] = 0
    dyn = _to_bf16_bits(rng.normal(0, .4, (rows, 2, 2, k // 16)).astype('f'))
    base = rng.normal(0, .3, (2, 2, k)).astype('f')
    # The unfused accumulator starts at +0. A bare first multiply instead
    # yields -0 here, which survives addition to a negative-zero residual.
    x[0, 0] = skip[0, 0] = 0x8000
    base[1, 0, 0] = 1
    dyn[0, 1, 0, 0] = 0
    weight = rng.uniform(.2, 1.3, k).astype('f')
    rt, bufs = _runtime, []

    def upload(data):
        return _upload(rt, bufs, data)

    stream = rt.stream_create()
    try:
        kw = dict(stream=stream, runtime=rt)
        a, b, d, h, w = (upload(z).ptr for z in (x, skip, dyn, base, weight))
        tmp = upload(np.zeros_like(x))
        sizes = workspace_bytes(rows, k), x.nbytes, x.nbytes
        expected = [upload(np.zeros(size, np.uint8)) for size in sizes]
        actual = [upload(np.zeros(size + 128, np.uint8)) for size in sizes]
        conv(a, d, h, tmp.ptr, rows, k, 16, 2, **kw)
        prepare(tmp.ptr, expected[0].ptr, rows, k, **kw)
        output_base = h + base[0].nbytes
        conv(a, d, output_base, tmp.ptr, rows, k, 16, 2, dyn_offset=k // 8, **kw)
        gguf_bf16_add(b, tmp.ptr, expected[1].ptr, rows * k, **kw)
        gemma4_rmsnorm_f32w_bf16(expected[1].ptr, w, expected[2].ptr, rows, k, 1e-6, **kw)
        for fill in (0, 255):
            for buf in actual:
                rt.memset_async(buf.ptr, fill, buf.nbytes, stream)
            before(a, d, h, actual[0].ptr + 64, rows, k, **kw)
            after(a, d, output_base, b, w, actual[1].ptr + 64, actual[2].ptr + 64, rows, k, 1e-6, **kw)
            rt.stream_synchronize(stream)
            for buf, ref in zip(actual, expected, strict=True):
                data = _download(rt, buf, buf.nbytes, np.uint8)
                np.testing.assert_array_equal(data[64:-64], _download(rt, ref, ref.nbytes, np.uint8))
                np.testing.assert_array_equal(data[:64], fill)
                np.testing.assert_array_equal(data[-64:], fill)
    finally:
        rt.stream_destroy(stream)
        _free_all(rt, bufs)


@pytest.mark.parametrize('vocab,hidden_size', [(2048, 512), (8192, 512), (2048, 31),
                                               (2048, 129), (2048, 6656)])
def test_dflash2_selector_path_matches_oracle(_dflash2_lib, _runtime, vocab, hidden_size):
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import (
        dflash2_selector,
        dflash2_top16_rows,
    )

    rng = np.random.default_rng(0xDF2B2 + vocab)
    rows, rank, top_k = 5, 64, 16
    anchor = 123
    hidden_f32 = rng.standard_normal((rows, hidden_size), dtype=np.float32) * 0.5
    proj_f32 = rng.standard_normal((rank, hidden_size), dtype=np.float32) * 0.05
    prev_f32 = rng.standard_normal((vocab, rank), dtype=np.float32) * 0.2
    next_f32 = rng.standard_normal((vocab, rank), dtype=np.float32) * 0.2
    logits_f32 = rng.standard_normal((rows, vocab), dtype=np.float32) * 2.0

    hidden_bf = _to_bf16_bits(hidden_f32)
    proj_bf = _to_bf16_bits(proj_f32)
    prev_bf = _to_bf16_bits(prev_f32)
    next_bf = _to_bf16_bits(next_f32)

    oracle = candidate_selector_select(
        _from_bf16_bits(hidden_bf)[None],
        logits_f32[None],
        np.asarray([anchor], dtype=np.int64),
        _from_bf16_bits(prev_bf),
        _from_bf16_bits(next_bf),
        _from_bf16_bits(proj_bf),
        top_k=top_k,
    )
    oracle_vals, oracle_ids = dflash2_topk(logits_f32, top_k)

    bufs = []
    try:
        logits_dev = _upload(_runtime, bufs, logits_f32)
        ids_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.int32))
        vals_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_top16_rows(
            logits_dev.ptr, ids_dev.ptr, vals_dev.ptr, rows, vocab, top_k,
            library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        got_ids = _download(_runtime, ids_dev, (rows, top_k), np.int32)
        got_vals = _download(_runtime, vals_dev, (rows, top_k), np.float32)
        for r in range(rows):
            assert set(got_ids[r].tolist()) == set(int(i) for i in oracle_ids[r].tolist())
            val_by_id = {int(i): float(v) for i, v in zip(got_ids[r].tolist(), got_vals[r].tolist())}
            for i, v in zip(oracle_ids[r].tolist(), oracle_vals[r].tolist()):
                assert val_by_id[int(i)] == pytest.approx(float(v), rel=1e-6)

        hidden_dev = _upload(_runtime, bufs, hidden_bf)
        proj_dev = _upload(_runtime, bufs, proj_bf)
        prev_dev = _upload(_runtime, bufs, prev_bf)
        next_dev = _upload(_runtime, bufs, next_bf)
        anchor_dev = _upload(_runtime, bufs, np.asarray([anchor], dtype=np.int32))
        h_dev = _upload(_runtime, bufs, np.zeros((rows, rank), np.float32))
        path_dev = _upload(_runtime, bufs, np.zeros((rows,), np.int32))
        scores_dev = _upload(_runtime, bufs, np.zeros((rows, top_k), np.float32))
        dflash2_selector(
            hidden_dev.ptr, proj_dev.ptr, ids_dev.ptr, vals_dev.ptr, anchor_dev.ptr,
            prev_dev.ptr, next_dev.ptr, h_dev.ptr, path_dev.ptr, scores_dev.ptr,
            rows, hidden_size, rank, top_k, vocab,
            library=_dflash2_lib, runtime=_runtime,
        )
        _runtime.device_synchronize()
        projected = _download(_runtime, h_dev, (rows, rank), np.float32)
        reference = (_from_bf16_bits(hidden_bf).astype(np.float64)
                     @ _from_bf16_bits(proj_bf).astype(np.float64).T)
        assert np.linalg.norm(projected - reference) <= 1e-5 * np.linalg.norm(reference)
        got_path = _download(_runtime, path_dev, (rows,), np.int32)
        got_scores = _download(_runtime, scores_dev, (rows, top_k), np.float32)
        np.testing.assert_array_equal(got_path, oracle.path[0].astype(np.int32))
        scale = max(float(np.max(np.abs(oracle.scores[0]))), 1.0)
        np.testing.assert_allclose(got_scores, oracle.scores[0], atol=2e-3 * scale, rtol=2e-3)

        # Tree scoring needs the projection but not the greedy walk. The
        # anchor is the low word of the already uploaded int64 block.
        anchor_dev = _upload(_runtime, bufs, np.asarray([anchor, 0], dtype=np.int64))
        _runtime.memset(h_dev.ptr, 0, rows * rank * 4)
        dflash2_selector(
            hidden_dev.ptr, proj_dev.ptr, ids_dev.ptr, vals_dev.ptr, anchor_dev.ptr,
            prev_dev.ptr, next_dev.ptr, h_dev.ptr, 0, 0,
            rows, hidden_size, rank, top_k, vocab,
            library=_dflash2_lib, runtime=_runtime,
        )
        np.testing.assert_array_equal(_download(_runtime, h_dev, (rows, rank), np.float32), projected)

        # Check every predecessor, not just the single walked path. The first
        # position conditions every column on the same external anchor.
        from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_transition_scores

        for k in (1, 7, top_k):
            ids = np.ascontiguousarray(got_ids[:, :k])
            vals = np.ascontiguousarray(got_vals[:, :k])
            ids_buf = _upload(_runtime, bufs, ids)
            vals_buf = _upload(_runtime, bufs, vals)
            lattice = _upload(_runtime, bufs, np.full((rows, k, k), np.nan, np.float32))
            dflash2_transition_scores(
                h_dev.ptr, ids_buf.ptr, vals_buf.ptr, anchor_dev.ptr, prev_dev.ptr,
                next_dev.ptr, lattice.ptr, rows, rank, k, library=_dflash2_lib, runtime=_runtime,
            )
            got = _download(_runtime, lattice, (rows, k, k), np.float32)
            h = _download(_runtime, h_dev, (rows, rank), np.float32).astype(np.float64)
            predecessors = np.vstack([np.full((1, k), anchor), ids[:-1]])
            a = _from_bf16_bits(prev_bf)[predecessors].astype(np.float64)
            b = _from_bf16_bits(next_bf)[ids].astype(np.float64)
            ref = vals[:, None, :] + (a * h[:, None, :]) @ b.transpose(0, 2, 1)
            assert np.isfinite(got).all()
            assert np.linalg.norm(got - ref) <= 1e-5 * np.linalg.norm(ref)
            if k == top_k:
                for i in range(rows):
                    parent = 0 if not i else np.flatnonzero(ids[i-1] == got_path[i-1])[0]
                    np.testing.assert_array_equal(got[i, parent], got_scores[i])
    finally:
        _free_all(_runtime, bufs)
