from types import SimpleNamespace

import pytest

from hipengine.runtime.nemochonk_residency import ExpertResidency


@pytest.mark.parametrize('rows', [7, 8, 9, 32])
def test_exact_verification_keeps_the_single_row_router_quant(monkeypatch, rows):
    from hipengine.runtime import nemochonk_device as device

    calls = []
    weights = SimpleNamespace(packed_logits=lambda *args: False, lowp_for=lambda ptr: (8, 2, 3),
                              target_arch='gfx1100')
    runner = SimpleNamespace(weights=weights, runtime=None, _exact_arithmetic=True)
    monkeypatch.setattr(device, 'build_nemochonk_lowp', lambda arch: arch)
    monkeypatch.setattr(device, 'nemochonk_lowp_gemv', lambda *a, **kw: calls.append((a, kw)))
    monkeypatch.setattr(device, 'dense_gemv_bf16_f32_out_rowtile4_full',
                        lambda *a, **kw: pytest.fail('verification switched to BF16'))
    monkeypatch.setattr(device, 'dense_gemv_bf16_f32_out_rowtile8_full',
                        lambda *a, **kw: pytest.fail('verification switched to BF16'))
    device.NemochonkDeviceRunner._gemm_f32(runner, 1, 10, 4, rows, 128, 512)
    assert [args[:5] for args, _ in calls] == [
        (1 + i * 128 * 2, 2, 3, 4 + i * 512 * 4, min(8, rows - i)) for i in range(0, rows, 8)
    ]
    assert all(kw['out_f32'] and kw['bits'] == 8 for _, kw in calls)


@pytest.mark.parametrize('rows, limit', [(1, 4), (4, 4), (5, 8), (8, 8), (9, 24), (24, 24), (25, 64), (64, 64), (65, 2048)])
def test_packed_prompt_preserves_projection_width(rows, limit):
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner

    runner = object.__new__(NemochonkDeviceRunner)
    runner._packed_router = True
    runner.max_tokens = 2048
    assert runner.prefill_pack_limit(rows) == limit
    assert runner.verification_rows == 8
    runner._packed_router = False
    assert runner.prefill_pack_limit(rows) == runner.max_tokens
    assert runner.verification_rows == runner.MAX_LOGIT_ROWS


@pytest.mark.parametrize('key, rows, packed, w8', [
    ('b1.qkv', 128, True, False), ('b1.qkv', 160, True, True),
    ('b1.qkv', 96, False, True), ('b1.qkv', 512, True, False),
    ('mtp.qkv', 128, True, True), ('b1.gate_w', 512, True, False),
])
def test_only_allocate_reachable_weight_formats(monkeypatch, key, rows, packed, w8):
    import numpy as np
    from hipengine.runtime import nemochonk_device as device

    weights = object.__new__(device.NemochonkDeviceWeights)
    weights.use_w8_trunk = weights.use_lowp_trunk = True
    weights.target_arch = 'gfx1100'
    only = packed and not w8 and not key.endswith('gate_w')
    weights.ptrs, weights.sizes = ({} if only else {key: 1}), {}
    weights._w8_by_bf16_ptr, weights._lowp_by_bf16_ptr = {}, {}
    weights.w8_trunk_seconds = weights.lowp_trunk_seconds = 0
    weights.allocator = SimpleNamespace(alloc=lambda size, zero=False: size, free=lambda p: None)
    weights.runtime = SimpleNamespace(memcpy=lambda *args: None)
    weights._reader = SimpleNamespace(read_chunk=lambda src, offset, size: bytes(size))
    quantized = []

    def quantize(bits):
        quantized.append(bits.shape)
        return np.zeros(bits.shape, np.int8), np.zeros(len(bits), np.float32)

    weights._quantize_bf16_rows = quantize
    monkeypatch.setattr(device, 'nemochonk_pack_g32', lambda *args, **kwargs: None)
    monkeypatch.setattr(device, 'build_nemochonk_lowp', lambda arch: None)
    src = SimpleNamespace(shape=(rows, 128), dtype='BF16')
    weights._maybe_quantize_bf16(key, [(src, 0)], 128, rows)
    assert bool(quantized) == w8
    assert weights._packed_only(key, [(src, 0)], 128, rows) == only
    handle = weights.ptrs[key]
    assert (handle == weights.ptrs.get(key + '.lowp_codes')) == only
    assert (weights.w8_for(handle) is not None) == w8
    assert (weights.lowp_for(handle) is not None) == packed
    assert (key + '.w8' in weights.ptrs) == (key + '.w8_scale' in weights.ptrs) == w8


class Runtime:
    def __init__(self):
        self.live = set()
        self.events = []

    def host_malloc(self, size):
        self.live.add(size)
        return size

    def host_get_device_pointer(self, ptr):
        return ptr + 100

    def stream_synchronize(self, stream):
        self.events.append(('sync', stream))

    def host_free(self, ptr):
        self.events.append(('free', ptr))
        self.live.remove(ptr)


@pytest.mark.parametrize('budget, cold', [(399, 1), (400, 0), (210, 2)])
def test_bank_fit(budget, cold):
    tier = ExpertResidency(Runtime())
    tier.plan([3, 4, 6, 7], bank_bytes=100, budget=budget)
    assert len(tier.cold) == cold
    assert tier.cold <= {3, 4, 6, 7}


@pytest.mark.parametrize('budget, hot, slots', [
    (40000, 4, 0), (39999, 3, 7), (25000, 1, 3), (25200, 2, 2), (9999, 0, 0), (-1, 0, 0),
    (33853, 3, 2), (33854, 3, 3), (33855, 3, 3),
])
def test_cache_budget_includes_metadata(budget, hot, slots):
    tier = ExpertResidency(Runtime())
    blocks = [3, 4, 6, 7]
    tier.plan(blocks, bank_bytes=10000, budget=budget, experts=8, top_k=2)
    assert tier.cold == set(blocks[hot:])
    assert tier.slots == slots
    if slots:
        cost = lambda n: hot * 10000 + len(tier.cold) * (1250 * n + tier._state_bytes(8, n))
        assert cost(slots) <= budget < cost(slots + 1)


@pytest.mark.parametrize('rows', [9, 10, 11, 36, 64])
def test_grouped_slices_finish_both_projections_before_reusing_slots(rows):
    from hipengine.runtime.nemochonk_device import _stage_grouped_experts

    tier = ExpertResidency(Runtime())
    tier.slots, tier.experts, tier.vectors = 21, 32, 16
    tier.caches[3] = (1, (2, 3, 4, 5), (6, 7, 8, 9))
    ws = dict(router_ids=100, router_weights=200, grouped_hidden=300,
              grouped_accum=400, routed_in=500)
    calls = []
    glue = SimpleNamespace(stream=0, promote_experts=lambda *a: calls.append(('copy', a[0], a[6])),
                           mxfp4_grouped_relu2=lambda *a: calls.append(('up', *a)),
                           mxfp4_grouped_accum=lambda *a: calls.append(('down', *a)))
    weights = SimpleNamespace(residency=tier)
    assert _stage_grouped_experts(weights, 3, ws, glue, rows, 2, 32, 64, 7.) == (rows > 10)
    expected = []
    if rows > 10:
        for start in range(0, rows, 10):
            count = min(10, rows - start)
            ids, hidden = 100 + start * 8, 300 + start * 256
            expected.extend([('copy', ids, count * 2),
                             ('up', 500 + start * 64, 6, 7, ids, hidden, count, 2, 32, 64, 7.),
                             ('down', hidden, 8, 9, ids, 200 + start * 8, 400 + start * 256,
                              count, 2, 64, 32)])
    assert calls == expected
    glue.stream = 1
    assert not _stage_grouped_experts(weights, 3, ws, glue, rows, 2, 32, 64, 7.)
    assert calls == expected


def test_failed_promotion_disables_only_the_affected_bank():
    tier = ExpertResidency(Runtime())
    tier.slots = 2
    tier.experts = 8
    tier.vectors = 64
    src = (1, 2, 3, 4)
    dest = (5, 6, 7, 8)
    tier.caches = {3: (9, src, dest), 4: (10, src, dest)}
    weights = SimpleNamespace(ptr=lambda key: 42)

    def fail(*args):
        raise RuntimeError('copy launch failed')

    glue = SimpleNamespace(stream=1, promote_experts=fail)
    assert tier.banks(weights, 3, 11, 2, glue) == src
    glue.stream = 0
    with pytest.raises(RuntimeError, match='copy launch failed'):
        tier.banks(weights, 3, 11, 2, glue)
    assert tier.banks(weights, 3, 11, 2, glue) == (42,) * 4
    assert set(tier.caches) == {4}


def test_release_after_last_use_and_failed_mapping(monkeypatch):
    rt = Runtime()
    tier = ExpertResidency(rt)
    assert tier.mapped(9) == 109
    monkeypatch.setattr(rt, 'host_get_device_pointer', lambda ptr: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        tier.mapped(10)
    tier.close()
    tier.close()
    assert not rt.live
    assert rt.events == [('sync', 0), ('free', 10), ('free', 9)]
