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


@pytest.mark.parametrize('context', [4096, 250000, 250001, 1048576])
@pytest.mark.parametrize('slots', [1, 4])
def test_runtime_budget_protects_live_pages_before_stored_prefixes(context, slots):
    from hipengine.runtime.nemochonk_residency import RUNTIME_FLOOR, plan_runtime

    # Nano target FP8 pages plus the draft's BF16 K/V and FP8 indexer.
    pages = (context + 15) // 16
    target, draft = 5280 * 16, 1156 * 16
    state = slots * (244 << 20)
    args = dict(context=context, slots=slots, target_page=target, draft_page=draft,
                state_bytes=state, pool_bytes=4 << 30, prefix_contexts=4, bank_bytes=1711276032)
    tight = plan_runtime(**args, spare=0)
    roomy = plan_runtime(**args, spare=64 << 30)
    active = min(slots * pages, max(pages, (4 << 30) // target))
    assert active <= tight.target_pages <= roomy.target_pages
    assert tight.draft_pages >= tight.target_pages
    assert roomy.target_pages == min(max(slots, 4) * pages, max(pages, (4 << 30) // target))
    assert roomy.draft_pages == (slots + 4) * pages
    for plan in (tight, roomy):
        assert plan.reserve >= (9 << 29) + state + plan.target_pages * target + plan.draft_pages * draft
    if context == 4096:
        assert tight.target_pages == roomy.target_pages
    if context == 250000 and slots == 1:
        assert tight.target_pages == tight.draft_pages == pages
        assert tight.reserve > RUNTIME_FLOOR


def test_no_prefix_or_draft_reservation_without_those_features():
    from hipengine.runtime.nemochonk_residency import RUNTIME_FLOOR, plan_runtime

    plan = plan_runtime(context=4097, slots=1, target_page=8192, draft_page=0,
                        state_bytes=0, pool_bytes=4 << 30, prefix_contexts=0,
                        bank_bytes=1024, spare=64 << 30)
    assert (plan.target_pages, plan.draft_pages, plan.reserve) == (257, 0, RUNTIME_FLOOR)


@pytest.mark.parametrize("expert, row, link, steps", [
    (49.0, 12.5, 234.0, (4 / 27, 1 / 27)),  # a Ryzen 9 5950X beside PCIe 4.0 x8
    (49.0, 12.5, 117.0, (8 / 27, 2 / 27)),  # with twice the lanes
    (41.4, 42.5, 234.0, (2 ** 1.75 / 27, 2 ** 1.75 / 27)),  # with four cores
])
def test_measured_costs_split_a_prompt_in_steps(expert, row, link, steps):
    from hipengine.runtime.nemochonk_residency import split_costs

    for noise in (0.95, 1.0, 1.05):
        times = [(n, (expert + row * n) * noise) for n in (1, 4, 16)]
        assert split_costs(link, times) == pytest.approx(steps)
    # Times that grow faster than the rows leave nothing for the expert, which still costs something.
    assert 0 < split_costs(link, [(1, 10.0), (4, 60.0), (16, 400.0)])[0] < 1e-3


def _snapshot_runner(slots, *, packed=True):
    """A runner with two recurrent layers and the allocator's sizes, without a device."""
    from hipengine.runtime.nemochonk_device import DeviceAllocator, NemochonkDeviceRunner

    runner = object.__new__(NemochonkDeviceRunner)
    runner.spec = SimpleNamespace(gdp_conv_kernel=4, gdp_conv_dim=32, gdp_v_heads=2,
                                  gdp_v_head_dim=8, gdp_qk_head_dim=16)
    runner.max_snapshot_tokens = 8
    runner._packed_router = packed
    runner._snapshot_tables = runner._snapshot_rows = 0
    runner._saved = {}
    runner._state_slots = [{'gdp': {1: (1000 * i + 100, 1000 * i + 200), 3: (1000 * i + 300, 1000 * i + 400)}}
                           for i in range(slots)]
    runner.state = runner._state_slots[0]
    runner.freed = []
    runner.allocator = DeviceAllocator(SimpleNamespace(malloc=lambda n: 1 << 20, free=runner.freed.append,
                                                        memset=lambda *args: None))
    return runner


def test_a_failed_snapshot_upload_can_be_retried():
    runner = _snapshot_runner(2)

    def fail(ptr, rows):
        raise RuntimeError('table copy failed')

    runner._memcpy_h2d = fail
    with pytest.raises(RuntimeError, match='table copy failed'):
        runner._make_room_for_snapshots(3)
    assert runner.freed == [1 << 20] and not runner.allocator.total_bytes and not runner._snapshot_rows
    tables = []
    runner._memcpy_h2d = lambda ptr, rows: tables.append(rows.tolist())
    runner._make_room_for_snapshots(3)
    runner._make_room_for_snapshots(8)
    assert len(tables) == 1 and runner._snapshot_rows == 8


@pytest.mark.parametrize("slots, packed, rows", [(1, True, 8), (8, True, 8), (1, False, 8), (3, False, 24), (8, False, 32)])
def test_slots_share_the_snapshots_of_one_pass(slots, packed, rows):
    """Each layer's rows follow each other, and the whole is one allocation that grows when a pass needs more."""
    runner = _snapshot_runner(slots, packed=packed)
    tables = []
    runner._memcpy_h2d = lambda ptr, table: tables.append((ptr, table.tolist()))
    conv, state = 3 * 32 * 2, 2 * 8 * 16 * 4
    for wanted, held in ((2, rows), (rows, rows), (rows + 1, rows + 1)):
        runner._make_room_for_snapshots(wanted)
        base, table = tables[-1]
        assert runner._snapshot_rows == held
        assert [[row[:2] for row in slot] for slot in table] == [
            [list(own) for own in slot['gdp'].values()] for slot in runner._state_slots]
        first = base + slots * 2 * 4 * 8
        for i, block in enumerate((1, 3)):
            start = first + i * held * (conv + state)
            assert all(slot[i][2:] == [start, start + held * conv] for slot in table)
            assert runner._snapshots_from(block, held - 1) == (
                start + (held - 1) * conv, start + held * conv + (held - 1) * state)
        assert runner.allocator.total_bytes == slots * 2 * 4 * 8 + 2 * held * (conv + state)
    assert len(tables) == 2 and runner.freed == [1 << 20]


def test_only_the_states_of_the_last_pass_can_be_restored():
    runner = _snapshot_runner(3)
    runner._memcpy_h2d = lambda ptr, table: None
    restored = []
    runner.glue = SimpleNamespace(gdp_restore=lambda *args: restored.append(args))
    with pytest.raises(ValueError, match="saved 0 GDP snapshots of slot 0, not 1"):
        runner.restore_gdp_snapshot(1)
    runner._make_room_for_snapshots(5)
    runner._saved = {0: (0, 2), 2: (2, 3)}
    runner.restore_gdp_snapshot(2, slot=0)
    runner.restore_gdp_snapshot(3, slot=2)
    assert [(table - (1 << 20), index) for table, _layers, index, *_ in restored] == [(0, 1), (2 * 2 * 4 * 8, 4)]
    for slot, accepted in ((0, 3), (1, 1), (2, 4)):
        with pytest.raises(ValueError, match=f"of slot {slot}, not {accepted}"):
            runner.restore_gdp_snapshot(accepted, slot=slot)
    assert len(restored) == 2


class Runtime:
    def __init__(self):
        self.live = set()
        self.events = []
        self.copies = []

    def host_malloc(self, size):
        self.live.add(size)
        return size

    def host_get_device_pointer(self, ptr):
        return ptr + 100

    def stream_synchronize(self, stream):
        self.events.append(('sync', stream))

    def memcpy(self, dst, src, nbytes, kind):
        self.copies.append((dst, src, nbytes, int(kind)))

    def host_free(self, ptr):
        self.events.append(('free', ptr))
        self.live.remove(ptr)


@pytest.mark.parametrize('budget, cold', [(399, 1), (400, 0), (210, 2)])
def test_bank_fit(budget, cold):
    tier = ExpertResidency(Runtime())
    tier.plan([3, 4, 6, 7], bank_bytes=100, budget=budget)
    assert len(tier.cold) == cold
    assert tier.cold <= {3, 4, 6, 7}


@pytest.mark.parametrize('budget, hot', [
    (280000, 28), (279999, 27), (211600, 14), (162500, 4), (100000, 0), (30000, 0),
])
def test_pool_spills_twice_the_shortfall_within_budget(budget, hot):
    tier, blocks = ExpertResidency(Runtime()), list(range(28))
    tier.plan(blocks, bank_bytes=10000000, budget=budget * 1000, experts=500, top_k=10)
    assert tier.cold == set(blocks[hot:])
    if tier.cold:
        cost = lambda n: hot * 10000000 + 20000 * n + tier._state_bytes(len(blocks) * 500, n)
        assert 10 <= tier.slots <= len(tier.cold) * 500
        assert cost(tier.slots) <= budget * 1000 < cost(tier.slots + 1)


@pytest.mark.parametrize('host, cold', [(None, 14), (200000, 14), (90000, 9), (0, 7)])
def test_host_memory_bounds_the_spill_but_not_below_the_shortfall(host, cold):
    tier = ExpertResidency(Runtime())
    tier.plan(list(range(28)), bank_bytes=10000000, budget=211600000, experts=500, top_k=10,
              host_budget=None if host is None else host * 1000)
    assert len(tier.cold) == cold
    assert tier.slots >= 10


@pytest.mark.parametrize('budget', [0, 40, 130, 270, 279])
def test_pool_grows_by_the_prompt_arrays_it_holds(budget):
    from hipengine.runtime.nemochonk_residency import LEAST_SLOTS, _place, _tails

    bank, experts, blocks = 17 << 19, 256, list(range(28))
    batches = [{'a': 5 << 20, 'b': 3 << 20, 'c': 4097, 'd': 1}, {'a': 1 << 20, 'e': 9000}]
    room, saved = budget * bank // 10, 8 << 20
    plain, tier = ExpertResidency(Runtime()), ExpertResidency(Runtime())
    plain.plan(blocks, bank_bytes=bank, budget=room, experts=experts, top_k=10)
    tier.plan(blocks, bank_bytes=bank, budget=room, experts=experts, top_k=10, batches=batches, saved=saved)
    if not tier.lent:
        assert (tier.slots, tier.cold) == (plain.slots, plain.cold)
        assert budget == 0  # the pool would have no slots of its own
        return
    assert tier.slots >= tier.lent + LEAST_SLOTS
    device = lambda t: (len(blocks) - len(t.cold)) * experts + t.slots
    assert device(plain) < device(tier) <= len(blocks) * experts
    used = (len(blocks) - len(tier.cold)) * bank + tier.slots * (bank // experts + 8)
    assert used + tier._state_bytes(len(blocks) * experts, 0) <= room + saved
    width = bank // experts * 8 // 17
    tails = _tails(4096, width, tier.slots, tier.lent)
    for arrays in batches:
        places = _place(arrays, tails)
        taken = sorted((at, at + arrays[name]) for name, at in places.items())
        assert all(a[1] <= b[0] for a, b in zip(taken, taken[1:]))
        for start, end in taken:
            assert start % 4096 == 0 and any(at <= start and end <= at + size for at, size in tails)


def test_no_lending_while_every_expert_has_a_place():
    tier = ExpertResidency(Runtime())
    tier.plan([1, 2], bank_bytes=1 << 20, budget=2 << 20, experts=256, batches=[{'a': 1 << 18}], saved=1 << 18)
    assert not tier.cold and not tier.slots and not tier.lent


def test_no_pool_when_one_token_does_not_fit():
    tier = ExpertResidency(Runtime())
    for budget in (-1, 0, 2000):
        tier.plan([3, 4], bank_bytes=10000, budget=budget, experts=100, top_k=10)
        assert tier.cold == {3, 4} and tier.slots == 0


@pytest.mark.parametrize('rows', [9, 10, 11, 36, 64])
def test_grouped_slices_finish_both_projections_before_reusing_slots(rows):
    from hipengine.runtime.nemochonk_device import _stage_grouped_experts

    tier = ExpertResidency(Runtime())
    tier.slots, tier.limit, tier.keys, tier.vectors, tier.state = 50, 21, 64, 16, 1
    tier.pool = (6, 7, 8, 9)
    tier._pool_valid = True
    tier.caches[3] = (32, (2, 3, 4, 5))
    ws = dict(router_ids=100, router_weights=200, grouped_hidden=300,
              grouped_accum=400, routed_in=500)
    calls = []
    glue = SimpleNamespace(stream=0, promote_experts=lambda *a, **_: calls.append(('copy', a[0], a[6], a[8])),
                           mxfp4_grouped_relu2=lambda *a: calls.append(('up', *a)),
                           mxfp4_grouped_accum=lambda *a: calls.append(('down', *a)))
    spec = SimpleNamespace(expert_latent_dim=32, expert_hidden_dim=64, num_experts_per_tok=2, activation_clamp_scale=7.)
    weights = SimpleNamespace(residency=tier, spec=spec)
    assert _stage_grouped_experts(weights, 3, ws, glue, rows) == (rows > 10)
    expected = []
    if rows > 10:
        for start in range(0, rows, 10):
            count = min(10, rows - start)
            ids, hidden = 100 + start * 8, 300 + start * 256
            expected.extend([('copy', ids, count * 2, 32),
                             ('up', 500 + start * 64, 6, 7, ids, hidden, count, 2, 32, 64, 7.),
                             ('down', hidden, 8, 9, ids, 200 + start * 8, 400 + start * 256,
                              count, 2, 64, 32)])
    assert calls == expected
    glue.stream = 1
    assert not _stage_grouped_experts(weights, 3, ws, glue, rows)
    assert calls == expected


def test_failed_promotion_disables_the_shared_pool():
    tier = ExpertResidency(Runtime())
    tier.slots = tier.limit = 2
    tier.keys, tier.vectors, tier.state, tier.pool = 16, 64, 9, (5, 6, 7, 8)
    tier._pool_valid = True
    src = (1, 2, 3, 4)
    tier.caches = {3: (0, src), 4: (8, src)}
    weights = SimpleNamespace(ptr=lambda key: 42)

    def fail(*args, **_):
        raise RuntimeError('copy launch failed')

    glue = SimpleNamespace(stream=0, promote_experts=fail)
    assert tier.banks(weights, 3, 11, 3, glue) == (42,) * 4
    with pytest.raises(RuntimeError, match='copy launch failed'):
        tier.banks(weights, 3, 11, 2, glue)
    # Slots are shared, so a partial update may have moved any block's experts.
    assert not tier.caches
    assert tier.banks(weights, 4, 11, 2, glue) == (42,) * 4


def test_sorted_batches_cover_pooled_and_host_experts():
    tier, ws = ExpertResidency(Runtime()), dict(chunk_expert=10, chunk_count=11, chunk_pooled=12, chunk_host=13)
    weights = SimpleNamespace(ptr=lambda key: 42)
    calls = []
    glue = SimpleNamespace(stream=0, split_chunks=lambda *a: calls.append(a))
    assert list(tier.sorted_banks(weights, 4, ws, 7, glue)) == [((42,) * 4, 10)]
    tier.caches, tier.state, tier.pool = {4: (8, (1, 2, 3, 4))}, 100, (5, 6, 7, 8)
    tier._pool_valid = True
    assert list(tier.sorted_banks(weights, 4, ws, 7, glue)) == [((5, 6, 7, 8), 12), ((42,) * 4, 13)]
    assert calls == [(10, 11, 100 + 4 * 9, 12, 13, 7)]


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


def _expert_weights(tier, blocks, sizes=(10, 2, 10, 2)):
    keys = ('w1', 'w1_scale', 'w2', 'w2_scale')
    ptrs, allocator_freed = {}, []
    for block in blocks:
        for i, key in enumerate(keys):
            ptrs[f'b{block}.expert_{key}'] = 1000 * block + i + 1
    weights = SimpleNamespace(
        residency=tier, ptrs=ptrs,
        sizes={f'b{block}.expert_{key}': sizes[i]
               for block in blocks for i, key in enumerate(keys)},
        allocator=SimpleNamespace(free=allocator_freed.append),
    )
    return weights, allocator_freed


def test_demote_moves_one_bank_to_mapped_host_and_keeps_the_rest():
    rt, tier = Runtime(), ExpertResidency(Runtime())
    tier.runtime = rt
    tier.plan([1, 2, 3], bank_bytes=400, budget=800)
    weights, freed = _expert_weights(tier, [1, 2, 3])
    assert tier.next_hot_block() == 2
    assert tier.demote(weights, 2)
    assert tier.cold == {2, 3} and tier.next_hot_block() == 1
    assert freed == [2001, 2002, 2003, 2004]
    assert [weights.ptrs[f'b2.expert_{k}'] for k in ('w1', 'w1_scale', 'w2', 'w2_scale')] == [
        10 + 100, 2 + 100, 10 + 100, 2 + 100]
    assert weights.ptrs['b1.expert_w1'] == 1001
    assert tier.mapped_bytes == 24
    assert [(src, size) for _dst, src, size, _kind in rt.copies] == [
        (2001, 10), (2002, 2), (2003, 10), (2004, 2)]
    assert all(kind == 2 for *_rest, kind in rt.copies)
    assert not tier.demote(weights, 2)


def test_failed_demotion_leaves_the_device_bank_intact():
    rt, tier = Runtime(), ExpertResidency(Runtime())
    tier.runtime = rt
    tier.plan([1, 2, 3], bank_bytes=400, budget=800)
    weights, freed = _expert_weights(tier, [1, 2, 3])
    rt.memcpy = lambda *args: (_ for _ in ()).throw(RuntimeError('copy failed'))
    with pytest.raises(RuntimeError, match='copy failed'):
        tier.demote(weights, 2)
    assert not freed and tier.cold == {3} and tier.next_hot_block() == 2
    assert weights.ptrs['b2.expert_w1'] == 2001
    assert tier.mapped_bytes == 0 and not rt.live


def test_partial_free_failure_publishes_the_host_bank_before_retiring_storage():
    rt, tier = Runtime(), ExpertResidency(Runtime())
    tier.runtime = rt
    tier.plan([1, 2, 3], bank_bytes=400, budget=800)
    weights, _freed = _expert_weights(tier, [1, 2, 3])
    attempted = []
    real_free = weights.allocator.free

    def free(ptr):
        attempted.append(ptr)
        if len(attempted) == 2:
            raise RuntimeError('free failed')
        real_free(ptr)

    weights.allocator.free = free
    with pytest.raises(RuntimeError, match='could not retire old allocation'):
        tier.demote(weights, 2)
    # The pointer table no longer names the freed first allocation, and the
    # moved bank is complete on the host mapping.
    assert [weights.ptrs[f'b2.expert_{k}'] for k in ('w1', 'w1_scale', 'w2', 'w2_scale')] == [
        110, 102, 110, 102]
    assert weights.ptrs['b1.expert_w1'] == 1001 and weights.ptrs['b3.expert_w1'] == 3001
    assert attempted == [2001, 2002, 2003, 2004]
    assert tier.cold == {2, 3} and tier.next_hot_block() == 1 and tier.mapped_bytes == 24
    # The failed allocation is not freed; the others retired normally.
    assert _freed == [2001, 2003, 2004]


def test_demotion_does_not_revive_an_invalidated_promotion_pool():
    tier = ExpertResidency(Runtime())
    tier.runtime = Runtime()
    tier.plan([1, 2, 3], bank_bytes=400, budget=800)
    # Restore a live-looking pool after plan(): the old reactivation condition
    # ``self.pool and self.slots`` would now be true, so only _pool_valid can
    # keep the failed promotion from being joined again.
    tier.slots = tier.limit = 2
    tier.keys, tier.vectors, tier.state, tier.pool = 16, 64, 9, (5, 6, 7, 8)
    tier._pool_valid = True
    weights, _freed = _expert_weights(tier, [1, 2, 3])
    weights.ptr = weights.ptrs.__getitem__
    src = (1, 2, 3, 4)
    tier.caches = {3: (0, src)}
    tier.experts = 2
    tier._next_cache_base = 2

    def fail(*args, **_):
        raise RuntimeError('copy launch failed')

    glue = SimpleNamespace(stream=0, promote_experts=fail)
    with pytest.raises(RuntimeError, match='copy launch failed'):
        tier.banks(weights, 3, 11, 2, glue)
    assert not tier._pool_valid and not tier.caches
    assert tier.demote(weights, 2)
    assert not tier._pool_valid and not tier.caches
    assert tier.banks(weights, 2, 11, 2, glue) == (110, 102, 110, 102)


def test_pool_metadata_budget_accounts_for_every_bank_and_slot():
    tier = ExpertResidency(Runtime())
    blocks = list(range(28))
    budget = 211_600_000
    tier.plan(blocks, bank_bytes=10_000_000, budget=budget, experts=500, top_k=10)
    allocated = (len(blocks) - len(tier.cold)) * 10_000_000 + 20_000 * tier.slots
    allocated += tier._state_bytes(len(blocks) * 500, tier.slots)
    assert allocated <= budget
    # The old cold-only metadata budget would have allowed another slot here.
    assert allocated + 20_000 > budget


def test_reclaimer_spills_a_bank_until_the_host_budget_is_reached(monkeypatch):
    import threading
    from hipengine.runtime import nemochonk_device as device

    tier = ExpertResidency(Runtime())
    tier.plan([1, 2, 3], bank_bytes=400, budget=800)
    base, freed = _expert_weights(tier, [1, 2, 3])
    weights = object.__new__(device.NemochonkDeviceWeights)
    weights.residency, weights.ptrs, weights.sizes = tier, base.ptrs, base.sizes
    weights.allocator = base.allocator
    weights._reclaim_lock = threading.Lock()
    weights._reclaimer = None
    weights.runtime = SimpleNamespace(reclaimers=[])
    fits = [True, False]
    monkeypatch.setattr(device, 'host_spill_fits', lambda nbytes: fits.pop(0))
    weights._register_reclaimer()
    assert weights._reclaimer in weights.runtime.reclaimers
    assert weights._reclaim_expert_bank()
    assert freed == [2001, 2002, 2003, 2004] and tier.cold == {2, 3}
    assert not weights._reclaim_expert_bank()  # host memory holds the second bank
    assert tier.next_hot_block() == 1
    weights._unregister_reclaimer()
    assert weights.runtime.reclaimers == []
