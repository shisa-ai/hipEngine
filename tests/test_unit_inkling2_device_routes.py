"""CPU tests for when the Inkling 2 GGUF device-side route selection is active (no GPU)."""

import threading

import pytest

from hipengine.loading.inkling2_gguf_device import Inkling2GGUFDeviceProjections


def _projection(*, requested=True, fast=True):
    projection = Inkling2GGUFDeviceProjections.__new__(Inkling2GGUFDeviceProjections)
    projection._device_routes = None
    projection._device_routes_requested = requested
    projection._mix = lambda *args, **kwargs: None
    # The split activation exists only with the fast expert chain; the selected kernels do not.
    projection._activation = (lambda *args, **kwargs: None) if fast else None
    projection._selected_launches = {"q8_0": object()}
    projection._shared_q8_dot = (lambda *args, **kwargs: None) if fast else None
    return projection


def test_route_scratch_covers_rows_and_routes_and_survives_failed_growth(monkeypatch):
    from types import SimpleNamespace
    from hipengine.loading import inkling2_gguf_device as module

    owner = _projection()
    owner._runtime = owner._route_state = None
    owner.scratch_generation = 0
    live = {}

    def allocate(size, runtime):
        if len(live) == 10:
            raise MemoryError
        buf = SimpleNamespace(ptr=len(live), nbytes=size)
        live[buf.ptr] = buf
        return buf

    monkeypatch.setattr(module, 'malloc', allocate)
    monkeypatch.setattr(module, 'free', lambda buf, runtime: live.pop(buf.ptr))
    initial = owner._route_buffers(1, 8, 128)
    for rows in range(2, 9):
        assert owner._route_buffers(rows, 8, 128) is initial
    assert live[initial['routing']].nbytes >= 8 * 128 * 4
    assert live[initial['ids64']].nbytes >= 8 * 8 * 8
    with pytest.raises(MemoryError):
        owner._route_buffers(9, 4, 128)
    assert owner._route_state is initial and len(live) == 8
    assert owner.scratch_generation == 0
    monkeypatch.setattr(module, 'malloc', lambda size, runtime: SimpleNamespace(ptr=100, nbytes=size))
    larger = owner._route_buffers(9, 4, 128)
    assert larger is not initial and not live
    assert owner.scratch_generation == 1


def test_device_routes_are_inert_without_the_fast_expert_chain():
    # The strict profile has no shared Q8 dot and no split activation. Selecting routes on the
    # device there reached a kernel that is None and failed mid-generation with a TypeError.
    assert _projection(fast=False).device_routes_enabled() is False
    assert _projection(fast=False).device_routes_supported(_visit()) is False


def test_device_routes_follow_the_request_with_the_fast_expert_chain():
    assert _projection().device_routes_enabled() is True
    assert _projection(requested=False).device_routes_enabled() is False


def _visit():
    from types import SimpleNamespace

    return SimpleNamespace(weight_layer=0)


def test_device_routes_report_a_named_capability_miss_for_unsupported_banks():
    from types import SimpleNamespace

    from hipengine.quant.gguf import GGMLQuantizationType as Q

    projection = _projection()
    layer = SimpleNamespace(
        gate_up=SimpleNamespace(weight=SimpleNamespace(ggml_type=Q.Q4_K, shape=(128, 4608, 2304))),
        down=SimpleNamespace(weight=SimpleNamespace(ggml_type=Q.Q4_K, shape=(128, 2304, 1152))),
    )
    projection._weights = SimpleNamespace(mapping=SimpleNamespace(layers=[layer]))
    assert projection.device_routes_supported(_visit()) is False


def _routed_projection():
    """A projection whose kernels, scratch and copies only record what the route chain asked of them."""
    from types import SimpleNamespace

    from hipengine.quant.gguf import GGMLQuantizationType as Q

    calls, copies = [], []
    projection = Inkling2GGUFDeviceProjections.__new__(Inkling2GGUFDeviceProjections)
    projection._lock = threading.Lock()
    projection._closed = False
    projection._device_routes = None
    projection._device_routes_requested = True
    gate = SimpleNamespace(weight=SimpleNamespace(ggml_type=Q.NVFP4, shape=(128, 2304, 2304)))
    down = SimpleNamespace(weight=SimpleNamespace(ggml_type=Q.NVFP4, shape=(128, 2304, 1152)))
    layer = SimpleNamespace(gate_up=gate, down=down)
    projection._weights = SimpleNamespace(mapping=SimpleNamespace(layers=[layer], gate_cap=8.0, up_cap=8.0))
    banks = {id(gate): (SimpleNamespace(ptr=0x1000), None), id(down): (SimpleNamespace(ptr=0x2000), None)}
    projection._bank = lambda bank: banks[id(bank)]
    projection._selected_launches = {Q.NVFP4: lambda *args: calls.append(("selected", *args))}
    projection._shared_selected_launches = {
        Q.NVFP4: lambda *args, **kwargs: calls.append(("shared", *args, kwargs["routes_per_input"]))}
    projection._shared_situ_launches = {}
    projection._down_mix_launches = {}
    projection._replicate = lambda *args: calls.append(("replicate", *args))
    projection._activation = lambda *args: calls.append(("activation", *args))
    projection._mix = lambda *args, **kwargs: calls.append(("mix", *args, kwargs))
    pointers = {"_device_route_out": 0x9000, "_device_route_interim": 0xA000, "_device_route_hidden_rep": 0xB000}
    projection._scratch = lambda name, nbytes: SimpleNamespace(ptr=pointers[name])
    projection.copy_device = lambda dst, src, nbytes: copies.append((dst, src, nbytes))
    # The Q8-dot chain belongs to the eager visit; it is not what the device route runs.
    projection._q8_dot = projection._shared_q8_dot = projection._split_q8_dot = None
    return projection, calls, copies


def test_device_route_experts_use_the_selected_f32_kernels_with_the_route_scales():
    """The Q8-dot chain put the opt-in path outside the section 2.11 envelope (2026-11-25)."""
    projection, calls, copies = _routed_projection()
    route = {"ids": 0x3000, "mix": 0x4000, "gate_scales": 0x5000, "down_scales": 0x6000,
             "top_k": 8, "experts": 128, "routes": 8}
    out = projection.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    assert out == 0x9000
    active = 0xA000 + 8 * 2304 * 4
    # Every route reads the one resident hidden row through the shared-input projection: no copy.
    assert copies == []
    assert calls == [
        ("shared", 0x7000, 0x1000, 0xA000, 0x3000, 0x5000, 8, 128, 2304, 2304, 8),
        ("activation", 0xA000, active, 8, 1152, 8.0, 8.0),
        ("selected", active, 0x2000, 0xA000, 0x3000, 0x6000, 8, 128, 1152, 2304),
        ("mix", 0xA000, 0x4000, 0x9000, 8, 2304, {"tokens": 1}),
    ]
    assert projection.device_routes_supported(_visit()) is True


def test_grouped_routes_share_one_bounded_schedule_for_the_banks_with_tiles(monkeypatch):
    from hipengine.loading import inkling2_gguf_device as module
    from hipengine.quant.gguf import GGMLQuantizationType as Q

    owner, calls, copies = _routed_projection()
    owner._tile_library = object()
    owner._runtime = object()
    owner._shared_tiled_launches = {Q.NVFP4: lambda *a, **kw: calls.append(('gate', *a, kw))}
    owner._tiled_launches = {Q.NVFP4: lambda *a: calls.append(('down', *a))}
    monkeypatch.setattr(module, 'launch_route_tiles', lambda *a, **kw: calls.append(('tiles', *a)))
    route = dict(ids=1, ids64=2, mix=3, gate_scales=4, down_scales=5, top_k=8, experts=128, routes=64)
    owner.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    records = 0xA000 + 64 * (2304 + 1152) * 4
    assert calls[0] == ('tiles', 2, 64, 128, 4, None, None, records, records + 64 * 20, 64)
    assert [c[0] for c in calls] == ['tiles', 'gate', 'activation', 'down', 'mix']
    assert calls[1][4:8] == (records, 4, 64, 64)
    assert calls[3][4:8] == (records, 5, 64, 64)
    assert not copies
    owner._tiled_launches.clear()
    calls.clear()
    owner.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    assert [c[0] for c in calls] == ['tiles', 'gate', 'activation', 'selected', 'mix']
    calls.clear()
    monkeypatch.setattr(module, '_TILED_ROUTES', set())  # As for a K quant, whose tiles are slower than its rows.
    owner.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    assert [c[0] for c in calls] == ['shared', 'activation', 'selected', 'mix']


@pytest.mark.parametrize('k', [4, 7, 8, 9])
def test_down_mix_requires_top_eight_and_runs_before_transform(k):
    from hipengine.quant.gguf import GGMLQuantizationType as Q

    owner, calls, _ = _routed_projection()
    owner._down_mix_launches[Q.NVFP4] = lambda *args: calls.append(('down_mix', *args))
    route = dict(ids=1, mix=2, gate_scales=3, down_scales=4, routes=k, top_k=k, experts=128)
    owner.project_experts_device_routes(_visit(), hidden_ptr=5, route=route,
                                        transform_output=lambda *args: calls.append(('transform', *args)))
    assert calls[-1] == ('transform', 0x9000, (2304,))
    if k == 8:
        assert calls[2:-1] == [('down_mix', 0xA000 + k * 2304 * 4, 0x2000, 0x9000, 1, 4, 2, 128)]
    else:
        assert [c[0] for c in calls[2:-1]] == ['selected', 'mix']


def test_small_windows_fuse_gate_up_and_activation_and_keep_wide_fallback():
    from hipengine.quant.gguf import GGMLQuantizationType as Q

    projection, calls, copies = _routed_projection()
    projection._shared_situ_launches = {
        Q.NVFP4: lambda *args, **kw: calls.append(("situ", *args, kw["routes_per_input"]))}
    route = {"ids": 0x3000, "mix": 0x4000, "gate_scales": 0x5000, "down_scales": 0x6000,
             "top_k": 8, "experts": 128, "routes": 8}
    projection.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    active = 0xA000 + 8 * 2304 * 4
    assert copies == []
    assert calls == [
        ("situ", 0x7000, 0x1000, active, 0x3000, 0x5000, 8, 128, 2304, 1152, 8.0, 8.0, 8),
        ("selected", active, 0x2000, 0xA000, 0x3000, 0x6000, 8, 128, 1152, 2304),
        ("mix", 0xA000, 0x4000, 0x9000, 8, 2304, {"tokens": 1}),
    ]
    for rows in (2, 3, 5, 8, 9):
        calls.clear()
        projection.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route={**route, 'routes': 8 * rows})
        expected = ['situ'] if rows <= 8 else ['shared', 'activation']
        assert [call[0] for call in calls] == [*expected, 'selected', 'mix']


def test_device_route_experts_replicate_the_row_in_one_launch_without_a_shared_projection():
    projection, calls, copies = _routed_projection()
    projection._shared_selected_launches = {}
    route = {"ids": 0x3000, "mix": 0x4000, "gate_scales": 0, "down_scales": 0,
             "top_k": 8, "experts": 128, "routes": 8}
    projection.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route=route)
    assert copies == []
    assert calls[0] == ("replicate", 0x7000, 0xB000, 2304, 8)
    assert calls[1] == ("selected", 0xB000, 0x1000, 0xA000, 0x3000, 0, 8, 128, 2304, 2304)
    calls.clear()
    projection.project_experts_device_routes(_visit(), hidden_ptr=0x7000, route={**route, 'routes': 16})
    assert calls[:2] == [('replicate', 0x7000 + i * 2304 * 4, 0xB000 + i * 8 * 2304 * 4, 2304, 8)
                         for i in range(2)]


def test_device_route_experts_copy_per_route_when_nothing_else_is_registered():
    projection, calls, copies = _routed_projection()
    projection._shared_selected_launches = {}
    projection._replicate = None
    row = 2304 * 4
    projection.project_experts_device_routes(
        _visit(), hidden_ptr=0x7000,
        route={"ids": 0x3000, "mix": 0x4000, "gate_scales": 0, "down_scales": 0,
               "top_k": 8, "experts": 128, "routes": 8})
    assert copies == [(0xB000 + index * row, 0x7000, row) for index in range(8)]
    assert calls[0][0] == "selected" and calls[0][1] == 0xB000
    copies.clear()
    projection.project_experts_device_routes(
        _visit(), hidden_ptr=0x7000,
        route={'ids': 0x3000, 'mix': 0x4000, 'top_k': 8, 'experts': 128, 'routes': 16,
               'gate_scales': 0, 'down_scales': 0})
    assert copies == [(0xB000 + i * row, 0x7000 + (i // 8) * row, row) for i in range(16)]


def test_device_route_experts_need_the_selected_kernels_for_every_bank():
    projection, calls, _copies = _routed_projection()
    projection._selected_launches = {}
    with pytest.raises(ValueError, match="does not support"):
        projection.project_experts_device_routes(
            _visit(), hidden_ptr=0x7000,
            route={"ids": 0x3000, "mix": 0x4000, "gate_scales": 0, "down_scales": 0,
                   "top_k": 8, "experts": 128, "routes": 8})
    assert calls == [] and projection.device_routes_supported(_visit()) is False
