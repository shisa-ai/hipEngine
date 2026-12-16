"""Fused attention preparation for Inkling 2 rows (HIP): one launch for four separate kernels' arithmetic."""

import ctypes
from contextlib import ExitStack

import numpy as np
import pytest

from hipengine.core.hip import get_hip_runtime
from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
from hipengine.kernels.hip_gfx1100.norm.inkling2_attention_prepare import (
    launch_prepare_clip,
    launch_prepare_group,
    launch_prepare_rms,
)

_DIM, _HEADS, _KV_HEADS, _REL_WIDTH = 128, 24, 8, 16


def _available():
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError as exc:
        pytest.skip(f"HIP unavailable: {exc}")
    backend = resolve_backend("auto", execution_device=True)
    if backend not in ("hip_gfx1100", "hip_gfx1151"):
        pytest.skip("test requires gfx1100 or gfx1151")
    return hip_target_arch_for_backend(backend)


@pytest.mark.parametrize("rows", [1, 5])
@pytest.mark.parametrize("logscale", [False, True])
def test_prepare_group_equals_the_four_separate_launches(rows, logscale):
    from hipengine.core.hip import HipMemcpyKind as Copy

    arch = _available()
    runtime = get_hip_runtime()
    rng = np.random.default_rng(47 + rows)
    sources = (rng.standard_normal((rows, _HEADS * _DIM)), rng.standard_normal((rows, _KV_HEADS * _DIM)),
               rng.standard_normal((rows, _KV_HEADS * _DIM)), rng.standard_normal((rows, _HEADS * _REL_WIDTH)))
    sources = [x.astype(np.float32) for x in sources]
    query_scale = rng.uniform(0.5, 1.5, _HEADS * _DIM).astype(np.float32)
    relative_scale = rng.uniform(0.5, 1.5, _HEADS * _REL_WIDTH).astype(np.float32)
    threshold, relative_threshold, eps = 22.6274166, 8.0, 1e-6
    alpha, floor, first = 0.1, 8192.0, 1718
    shapes = [(x.size,) for x in sources]
    separate = [np.full(shape, np.nan, np.float32) for shape in shapes]
    grouped = [np.full(shape, np.nan, np.float32) for shape in shapes]
    with ExitStack() as owned:
        def upload(data):
            ptr = runtime.malloc(data.nbytes)
            owned.callback(runtime.free, ptr)
            runtime.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
            return ptr

        src = [upload(x) for x in sources]
        dst = [runtime.malloc(x.nbytes) for x in separate]
        for ptr in dst:
            owned.callback(runtime.free, ptr)
        qs, rs = upload(query_scale), upload(relative_scale)
        common = dict(target_arch=arch, alpha=alpha, floor=floor, first=first, logscale=logscale)
        launch_prepare_clip(src[0], dst[0], qs, rows, _DIM, _HEADS, threshold, **common)
        launch_prepare_clip(src[1], dst[1], 0, rows, _DIM, _KV_HEADS, threshold, target_arch=arch)
        launch_prepare_rms(src[2], dst[2], rows, _DIM, _KV_HEADS, eps, target_arch=arch)
        launch_prepare_clip(src[3], dst[3], rs, rows, _REL_WIDTH, _HEADS, relative_threshold, **common)
        for out, ptr in zip(separate, dst, strict=True):
            runtime.memcpy(out.ctypes.data, ptr, out.nbytes, Copy.DEVICE_TO_HOST)
        launch_prepare_group(src[0], dst[0], qs, _HEADS, threshold, key=src[1], key_out=dst[1],
                             key_heads=_KV_HEADS, key_threshold=threshold, value=src[2], value_out=dst[2],
                             value_heads=_KV_HEADS, eps=eps, relative=src[3], relative_out=dst[3],
                             relative_scale=rs, relative_heads=_HEADS, relative_threshold=relative_threshold,
                             relative_width=_REL_WIDTH, dim=_DIM, rows=rows, target_arch=arch,
                             alpha=alpha, floor=floor, first=first, logscale=logscale)
        for out, ptr in zip(grouped, dst, strict=True):
            runtime.memcpy(out.ctypes.data, ptr, out.nbytes, Copy.DEVICE_TO_HOST)
    for index, (one, many) in enumerate(zip(separate, grouped, strict=True)):
        assert np.isfinite(one).all(), index
        np.testing.assert_array_equal(many.view(np.uint32), one.view(np.uint32))
    # The group is not a copy of its input: the query rows come out clipped and scaled.
    assert not np.array_equal(grouped[0], sources[0])


@pytest.mark.parametrize('dynamic,taps,masked,position', [
    (False, 2, False, 7), (True, 4, False, 7), (True, 16, True, 10), (True, 4, False, 16003),
])
def test_decode_kv_uses_mapped_slot_and_advances_histories(dynamic, taps, masked, position):
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.hip import HipMemcpyKind as Copy
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1100.norm.inkling2_attention_prepare import launch_prepare_decode_kv
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.runtime.inkling2_mini_reference import _clip, _rms

    arch = _available()
    rt = get_hip_runtime()
    rng = np.random.default_rng(432)
    nq, nk, dim, rel = 6, 2, 67, 11
    scale = 1 / np.sqrt((2 if dynamic else 1) * taps + 1)
    with ExitStack() as owned:
        def upload(data):
            ptr = rt.malloc(data.nbytes)
            owned.callback(rt.free, ptr)
            rt.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
            return ptr

        def read(ptr, template):
            result = np.empty_like(template)
            rt.memcpy(result.ctypes.data, ptr, result.nbytes, Copy.DEVICE_TO_HOST)
            return result

        def tensor(values, dtype=DType.INT32):
            data = np.array(values, np.uint8 if dtype == DType.BOOL else np.int32)
            return Tensor(upload(data), data.shape, dtype, Device('hip'))

        spans = KVLiveSpans(base_offsets=tensor([1, 2, 0]), live_counts=tensor([3]), max_live_count=3,
                            token_positions=tensor([6, 4, 5]), evict_mask=tensor([0, masked, 0], DType.BOOL),
                            row_positions=tensor([position]), storage_dtype=DType.FP32)
        q, r, k, v = [rng.standard_normal(shape, dtype=np.float32)
                      for shape in ((nq, dim), (nq, rel), (nk, dim), (nk, dim))]
        histories = [rng.standard_normal((nk, dim, taps), dtype=np.float32) for _ in range(2)]
        fixed = [rng.standard_normal(h.shape, dtype=np.float32) for h in histories]
        delta = [rng.standard_normal((nk, 1, taps), dtype=np.float32) for _ in histories]
        hp = tuple(map(upload, histories))
        bank = np.full((3, nk, dim), -77, np.float32)
        keys, values = upload(bank), upload(bank)
        qo, ro = upload(np.zeros_like(q)), upload(np.zeros_like(r))
        launch_prepare_decode_kv(keys, values, spans, query=upload(q), query_out=qo, query_scale=0,
                                 heads=nq, threshold=2., alpha=0.1, floor=8., first=8, key=upload(k),
                                 value=upload(v), kv_heads=nk, eps=1e-6, relative=upload(r), relative_out=ro,
                                 relative_scale=0, relative_threshold=1., relative_width=rel, dim=dim,
                                 logscale=dynamic, histories=hp, fixed=tuple(map(upload, fixed)),
                                 deltas=tuple(map(upload, delta)) if dynamic else (0, 0), taps=taps,
                                 scale=scale, target_arch=arch)
        # The recorded first stays at 8. A replay must use the live, zero-based header instead.
        factor = 1 + 0.1 * np.log(max(1, (position + 1) / 8)) if dynamic else 1.
        np.testing.assert_allclose(read(qo, q), _clip(q.astype(float), 2.) * factor, atol=2e-6)
        np.testing.assert_allclose(read(ro, r), _clip(r.astype(float), 1.) * factor, atol=2e-6)
        positions = read(spans.token_positions.ptr, np.empty(3, np.int32))
        np.testing.assert_array_equal(positions, [6, 4 if masked else position, 5])
        for i, (x, ptr) in enumerate(((k, keys), (v, values))):
            history = np.concatenate((x[..., None], histories[i][..., :-1]), axis=-1)
            np.testing.assert_array_equal(read(hp[i], history), history)
            expected = bank.copy()
            if not masked:
                weights = fixed[i].astype(float) + (delta[i] if dynamic else 0)
                convolved = (x + (history * weights).sum(axis=-1)) * scale
                expected[2] = _rms(convolved) if i else _clip(convolved, 2.)
            actual = read(ptr, bank)
            np.testing.assert_array_equal(actual[:2], bank[:2])
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=3e-6)


@pytest.mark.parametrize('dynamic,logscale,masked,position', [
    (False, False, False, 7), (False, True, True, 10),
    (True, False, False, 7), (True, True, False, 16003), (True, True, True, 10),
])
def test_decode_kv_specialized_geometry_matches_reference(dynamic, logscale, masked, position):
    from hipengine.core.device import Device
    from hipengine.core.dtype import DType
    from hipengine.core.hip import HipMemcpyKind as Copy
    from hipengine.core.tensor import Tensor
    from hipengine.kernels.hip_gfx1100.norm.inkling2_attention_prepare import launch_prepare_decode_kv
    from hipengine.kvcache.spans import KVLiveSpans
    from hipengine.runtime.inkling2_mini_reference import _clip, _rms

    arch = _available()
    rt = get_hip_runtime()
    rng = np.random.default_rng(433 + position)
    nq, nk, dim, rel, taps = _HEADS, _KV_HEADS, _DIM, _REL_WIDTH, 4
    scale = 1 / np.sqrt((2 if dynamic else 1) * taps + 1)
    with ExitStack() as owned:
        def upload(data):
            ptr = rt.malloc(data.nbytes)
            owned.callback(rt.free, ptr)
            rt.memcpy(ptr, data.ctypes.data, data.nbytes, Copy.HOST_TO_DEVICE)
            return ptr

        def read(ptr, template):
            result = np.empty_like(template)
            rt.memcpy(result.ctypes.data, ptr, result.nbytes, Copy.DEVICE_TO_HOST)
            return result

        def tensor(values, dtype=DType.INT32):
            data = np.array(values, np.uint8 if dtype == DType.BOOL else np.int32)
            return Tensor(upload(data), data.shape, dtype, Device('hip'))

        spans = KVLiveSpans(base_offsets=tensor([1, 2, 0]), live_counts=tensor([3]), max_live_count=3,
                            token_positions=tensor([6, 4, 5]), evict_mask=tensor([0, masked, 0], DType.BOOL),
                            row_positions=tensor([position]), storage_dtype=DType.FP32)
        q, r, k, v = [rng.standard_normal(shape, dtype=np.float32)
                      for shape in ((nq, dim), (nq, rel), (nk, dim), (nk, dim))]
        histories = [rng.standard_normal((nk, dim, taps), dtype=np.float32) for _ in range(2)]
        fixed = [rng.standard_normal(h.shape, dtype=np.float32) for h in histories]
        delta = [rng.standard_normal((nk, 1, taps), dtype=np.float32) for _ in histories]
        hp = tuple(map(upload, histories))
        bank = np.full((3, nk, dim), -77, np.float32)
        keys, values = upload(bank), upload(bank)
        qo, ro = upload(np.zeros_like(q)), upload(np.zeros_like(r))
        launch_prepare_decode_kv(keys, values, spans, query=upload(q), query_out=qo, query_scale=0,
                                 heads=nq, threshold=2., alpha=0.1, floor=8., first=8, key=upload(k),
                                 value=upload(v), kv_heads=nk, eps=1e-6, relative=upload(r), relative_out=ro,
                                 relative_scale=0, relative_threshold=1., relative_width=rel, dim=dim,
                                 logscale=logscale, histories=hp, fixed=tuple(map(upload, fixed)),
                                 deltas=tuple(map(upload, delta)) if dynamic else (0, 0), taps=taps,
                                 scale=scale, target_arch=arch)
        factor = 1 + 0.1 * np.log(max(1, (position + 1) / 8)) if logscale else 1.
        np.testing.assert_allclose(read(qo, q), _clip(q.astype(float), 2.) * factor, atol=2e-6)
        np.testing.assert_allclose(read(ro, r), _clip(r.astype(float), 1.) * factor, atol=2e-6)
        positions = read(spans.token_positions.ptr, np.empty(3, np.int32))
        np.testing.assert_array_equal(positions, [6, 4 if masked else position, 5])
        for i, (x, ptr) in enumerate(((k, keys), (v, values))):
            history = np.concatenate((x[..., None], histories[i][..., :-1]), axis=-1)
            np.testing.assert_array_equal(read(hp[i], history), history)
            expected = bank.copy()
            if not masked:
                weights = fixed[i].astype(float) + (delta[i] if dynamic else 0)
                convolved = (x + (history * weights).sum(axis=-1)) * scale
                expected[2] = _rms(convolved) if i else _clip(convolved, 2.)
            actual = read(ptr, bank)
            np.testing.assert_array_equal(actual[:2], bank[:2])
            np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=3e-6)
