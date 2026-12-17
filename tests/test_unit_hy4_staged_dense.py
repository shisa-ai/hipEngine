"""Dense projection may borrow head arithmetic scratch, but not its live tile plan."""
from types import SimpleNamespace

import pytest

from hipengine.runtime import hy4_device as mod


@pytest.mark.parametrize('pos,packed,size,want', [(2, True, 80, False), (3, True, 80, True),
                                                  (5, False, 80, False), (5, True, 79, False)])
def test_decode_panel_preserves_prompt_tail_and_requires_scratch(pos, packed, size, want):
    calls = []
    s = object.__new__(mod.Hy4DeviceSession)
    s.position, s._prompt_length = pos, 3
    s.runtime = object()
    s._buf, s._bytes = {'head_planes': 4}, {'head_planes': size}
    s.w = SimpleNamespace(_dense_panels={1: 5} if packed else {}, _expert_i8_library=object(),
                          _decode_panel=lambda *args, **kw: calls.append(args))
    assert s._decode_panel(1, 2, 3, 16, 64) is want
    assert calls == ([(3, 5, 4, 2, 16, 64)] if want else [])


@pytest.mark.parametrize('pos,size,paired', [(2, 80, False), (3, 79, False), (5, 80, True)])
def test_decode_group_pairs_outer_panels_only_after_prompt(pos, size, paired):
    s = object.__new__(mod.Hy4DeviceSession)
    calls = []
    s.position, s._prompt_length, s.runtime = pos, 3, object()
    s._buf, s._bytes = {'head_planes': 4}, {'head_planes': size}
    s.w = SimpleNamespace(_device={i: (i, (i * 16, 64), None, 0) for i in (1, 2, 3)},
                          _dense_panels={1: 11, 3: 13}, _expert_i8_library=object(),
                          _decode_panel=lambda *args, **kw: calls.append((args, kw['pair'])))
    s._dense = lambda name, src, dst, rows: calls.append((name, dst))
    s._dense_group((1, 2, 3), 7, (21, 22, 23), 1)
    assert calls == ([((7, 11, 4, 21, 16, 64), (13, 23, 48)), (2, 22)] if paired else
                     [(1, 21), (2, 22), (3, 23)])


@pytest.mark.parametrize('rows,k,n,want', [(127, 3072, 1024, False), (128, 3072, 1024, True),
                                           (224, 3072, 1536, True), (225, 3072, 1536, False),
                                           (512, 3072, 576, False), (512, 16384, 3072, True)])
def test_dense_staged_uses_only_complete_tile_pairs_and_private_plan(monkeypatch, rows, k, n, want):
    calls = []
    s = object.__new__(mod.Hy4DeviceSession)
    s._buf = {key: i + 20 for i, key in enumerate(('head_planes', 'head_da', 'head_xs', 'dense_te', 'dense_tr', 'dense_tc', 'dense_mask'))}
    s._bytes = {key: 1 << 30 for key in s._buf}
    s.rows, s._dense_plan_ready = 512, False
    s.runtime = SimpleNamespace(memcpy=lambda dst, *args: calls.append(dst))
    s.w = SimpleNamespace(_head_grouped_i8=lambda *a, **kw: calls.append('gemm'), _expert_i8_library=object(),
                          _dense_panels={})
    monkeypatch.setattr(mod, 'hy4_expert_stage_i8', lambda *a, **kw: calls.append('stage'))
    assert s._dense_staged(1, 2, 3, rows, k, n) is want
    if want:
        assert calls == [s._buf[key] for key in ('dense_te', 'dense_tr', 'dense_tc', 'dense_mask')] + ['stage', 'gemm']
        calls.clear()
        assert s._dense_staged(1, 2, 3, rows, k, n)
        assert calls == ['stage', 'gemm']
        s._bytes['head_planes'] = 1
        assert not s._dense_staged(1, 2, 3, rows, k, n)
    else:
        assert calls == []


def test_dense_prefill_selects_packed_weights_without_replacing_decode_storage(monkeypatch):
    s = object.__new__(mod.Hy4DeviceSession)
    s.rows, s._dense_plan_ready = 512, True
    s._buf = dict.fromkeys(('head_planes', 'head_da', 'head_xs', 'dense_te', 'dense_tr', 'dense_tc', 'dense_mask'), 1)
    s._bytes = dict.fromkeys(s._buf, 1 << 30)
    calls = []
    s.runtime = object()
    s.w = SimpleNamespace(_expert_i8_library=object(), _dense_panels={101: 202},
                          _dense_panel_gemm=lambda *a, **kw: calls.append(('panel', a[2])),
                          _head_grouped_i8=lambda *a, **kw: calls.append(('raw', a[2])))
    monkeypatch.setattr(mod, 'hy4_expert_stage_i8', lambda *a, **kw: None)
    assert not s._dense_staged(1, 101, 3, 1, 3072, 1024)
    assert s._dense_staged(1, 101, 3, 512, 3072, 1024)
    assert s._dense_staged(1, 103, 3, 512, 3072, 1024)
    assert calls == [('panel', 202), ('raw', 103)]


@pytest.mark.parametrize('rows,n,k,packed,shared', [
    (512, 16384, 3072, True, True), (512, 3072, 16384, True, True),
    (512, 3072, 8192, True, True), (512, 3072, 13824, True, False),
    (480, 3072, 8192, True, False), (192, 16384, 3072, True, False),
    (512, 3072, 8192, False, False),
])
def test_dense_stage_and_project_use_the_same_encoding(monkeypatch, rows, n, k, packed, shared):
    session = object.__new__(mod.Hy4DeviceSession)
    session.rows, session._dense_plan_ready, session.runtime = 512, True, object()
    session._buf = dict.fromkeys(('head_planes', 'head_da', 'head_xs', 'dense_te', 'dense_tr', 'dense_tc', 'dense_mask'), 1)
    session._bytes = dict.fromkeys(session._buf, 1 << 30)
    calls = []
    def record(phase):
        return lambda *a, **kw: calls.append((phase, kw.get('shared_scale', False)))
    session.w = SimpleNamespace(_expert_i8_library=object(), _dense_panels={11: 21} if packed else {},
                                _dense_panel_gemm=record('packed'), _head_grouped_i8=record('raw'))
    monkeypatch.setattr(mod, 'hy4_expert_stage_i8', record('stage'))
    assert session._dense_staged(1, 11, 3, rows, k, n)
    assert calls == [('stage', shared), ('packed' if packed else 'raw', shared)]


@pytest.mark.parametrize('rows,n,k,scatter,planes,sliced', [
    (352, 3072, 16384, None, 3, False), (384, 3072, 16384, None, 3, True),
    (448, 3072, 13824, None, 3, True), (512, 16384, 3072, None, 3, False),
    (512, 3072, 8192, None, 3, False), (512, 3072, 16384, 77, 3, False),
    (512, 3072, 16384, None, 2, False),
])
def test_dense_panel_selects_serial_k_only_for_long_identity_projections(monkeypatch, rows, n, k, scatter, planes, sliced):
    from hipengine.kernels.hip_gfx1151 import hy4_expert_i8 as kernel

    symbols = []
    monkeypatch.setattr(kernel, 'signed_kernel_fn', lambda lib, symbol, *args: symbols.append(symbol) or (lambda *a: 0))
    kernel.hy4_dense_panel_q8_i8(1, 2, 3, 4, 5, 6, scatter, 8, rows, n, k, rows // 16, planes,
                                library=object(), runtime=SimpleNamespace(check=lambda status: None))
    assert symbols == ['hipengine_hy4_dense_panel_q8_i8_sliced' if sliced else 'hipengine_hy4_dense_panel_q8_i8']
