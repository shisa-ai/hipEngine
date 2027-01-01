"""Exercise the mapped MXFP4 path without a large checkpoint."""

import ctypes

import numpy as np
import pytest

from tests._nemochonk_tiny import tiny_params, write_tiny_nemochonk_checkpoint


@pytest.mark.parametrize('n, k, tokens, zeros', [
    (32, 128, 2, 0), (32, 32, 1, .5), (96, 256, 3, .9), (128, 4096, 1, .86), (160, 4128, 2, .86), (768, 4096, 4, .86),
    (768, 4096, 8, 0), (768, 4096, 12, .86), (416, 9216, 3, .5), (64, 512, 2, 1),
])
def test_second_matrices_by_column_give_exact_sums(n, k, tokens, zeros):
    """Small integers make every sum exact, so skipped columns, shared loads and order cannot hide."""
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    runtime, glue, rng = get_hip_runtime(), NemochonkGlue(arch), np.random.default_rng(n + k)
    alloc, experts, top_k = DeviceAllocator(runtime), 7, 5

    def upload(a):
        ptr = alloc.alloc(a.nbytes)
        runtime.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def read(ptr, shape, dtype):
        out = np.empty(shape, dtype)
        runtime.memcpy(out.ctypes.data, ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return out

    def packed(codes):
        return (codes[..., ::2] | codes[..., 1::2] << 4).astype(np.uint8)

    try:
        codes = rng.integers(0, 16, (experts, n, k))
        scales = rng.integers(126, 129, (experts, n, k // 32)).astype(np.uint8)
        weights, units = alloc.alloc(codes.size // 2), alloc.alloc(scales.size)
        glue.repack_mxfp4_weights(upload(packed(codes)), upload(scales), weights, units, experts, n, k, by_column=True)
        runtime.stream_synchronize(0)
        parts = [codes[:, at:at + 256].reshape(experts, -1, k // 32, 32).transpose(0, 2, 3, 1) for at in range(0, n, 256)]
        layout = np.concatenate([packed(part).reshape(experts, k // 32, -1) for part in parts], 2)
        np.testing.assert_array_equal(read(weights, (experts, k // 32, n * 16), np.uint8), layout)
        np.testing.assert_array_equal(read(units, (experts, k // 32, n), np.uint8), scales.swapaxes(1, 2))

        pairs = tokens * top_k
        x = rng.integers(-2, 3, (pairs, k)) * (rng.random((pairs, k)) >= zeros)
        x = np.where(x == 0, rng.choice([0., -0.], x.shape), x).astype(np.float32)
        ids = np.concatenate([rng.permutation(experts)[:top_k] for _ in range(tokens)]).astype(np.int32)
        ids[::6] = -1  # computed on the CPU
        share = rng.integers(1, 5, pairs).astype(np.float32)
        out = upload(np.full((pairs, n), 77, np.float32))
        glue.mxfp4_grouped_accum(upload((x.view(np.uint32) >> 16).astype(np.uint16)), weights, units, upload(ids),
                                 upload(share), out, tokens, top_k, k, n)
        got = read(out, (pairs, n), np.float32)
    finally:
        alloc.free_all()
    mag = np.array([0., .5, 1., 1.5, 2., 3., 4., 6.])
    values = np.concatenate((mag, -mag))
    matrix = values[codes] * np.repeat(np.exp2(scales.astype(np.float64) - 127), 32, 2)
    exact = np.einsum('pnk,pk->pn', matrix[ids], x.astype(np.float64)).astype(np.float32)
    bits = exact.view(np.uint32)
    rounded = ((bits + 0x7fff + (bits >> 16 & 1)) & 0xffff0000).view(np.float32)
    expected = np.where(ids[:, None] < 0, 77, rounded * share[:, None])
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize('slots', [20, 256, 300, 1000])
def test_pool_keeps_ids_weights_and_lookup_consistent(slots):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.runtime.nemochonk_device import DeviceAllocator
    from hipengine.runtime.nemochonk_residency import MAX_POOL_PAIRS, ExpertResidency

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    runtime, rng = get_hip_runtime(), np.random.default_rng(slots)
    alloc, glue = DeviceAllocator(runtime), NemochonkGlue(arch)
    layers, experts, vectors = 5, 300, 16

    def put(ptr, a):
        runtime.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)

    def get(ptr, shape, dtype=np.int32):
        out = np.empty(shape, dtype)
        runtime.memcpy(out.ctypes.data, ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return out

    try:
        # Every byte group names its layer, expert and part.
        names = np.arange(layers * experts, dtype=np.uint32).reshape(layers, experts)
        banks = []
        for layer in range(layers):
            bank = []
            for part, size in enumerate((vectors, 1, vectors, 1)):
                a = np.repeat(names[layer] * 4 + part, size * 4).astype(np.uint32)
                bank.append(alloc.alloc(a.nbytes))
                put(bank[-1], a)
            banks.append(tuple(bank))
        plane = 16 * vectors * slots
        dest = alloc.alloc(2 * plane * 17 // 16)
        keys = layers * experts
        state = alloc.alloc(ExpertResidency._state_bytes(keys, slots), zero=True)
        ids_ptr, chunk, count, pooled, host = (alloc.alloc(4 * max(experts, MAX_POOL_PAIRS)) for _ in range(5))
        used, clock = np.zeros(slots, np.int64), 0
        for step in range(60):
            layer = int(rng.integers(layers))
            pairs = int(rng.choice([1, 2, min(20, slots), min(MAX_POOL_PAIRS, slots)]))
            # Skewed draws repeat experts within and across batches.
            ids = (experts * rng.random(pairs) ** 2).astype(np.int32)
            before = get(state, 1 + keys + 2 * slots)
            put(ids_ptr, ids)
            glue.promote_experts(ids_ptr, state, banks[layer], dest, keys, slots, pairs, vectors, layer * experts)
            got = get(ids_ptr, pairs)
            after = get(state, 1 + keys + 2 * slots)
            clock += 1
            assert after[0] == clock
            lookup, owner = after[1:1 + keys], after[1 + keys:1 + keys + slots]
            assert ((0 <= got) & (got < slots)).all()
            np.testing.assert_array_equal(lookup[layer * experts + ids], got + 1)
            assert len(set(got)) == len(set(ids))
            held = np.flatnonzero(lookup)
            np.testing.assert_array_equal(owner[lookup[held] - 1], held + 1)
            assert len(held) == (owner > 0).sum() == len(set(lookup[held]))
            old = before[1:1 + keys]
            hits = old[layer * experts + ids] > 0
            np.testing.assert_array_equal(old[layer * experts + ids][hits], got[hits] + 1)
            # Evicted slots were used no later than most of those kept.
            new = np.unique(got[~hits])
            kept = np.setdiff1d(np.arange(slots), got)
            if len(new) and len(kept) > 4 * len(new):
                assert np.median(used[new]) <= np.median(used[kept])
            used[got] = clock
            data = get(dest, (2, slots * vectors * 17 // 16, 4), np.uint32)
            for part, block in enumerate(data):
                np.testing.assert_array_equal(
                    block[:slots * vectors].reshape(slots, -1)[got],
                    np.repeat((names[layer][ids] * 4 + 2 * part)[:, None], vectors * 4, 1))
                np.testing.assert_array_equal(
                    block[slots * vectors:].reshape(slots, -1)[got],
                    np.repeat((names[layer][ids] * 4 + 2 * part + 1)[:, None], vectors // 16 * 4, 1))
            order = rng.permutation(experts).astype(np.int32)
            put(chunk, order)
            put(count, np.array([experts - 7], np.int32))
            glue.split_chunks(chunk, count, state + 4 * (1 + layer * experts), pooled, host, experts)
            n, slot = experts - 7, lookup[layer * experts + order]
            np.testing.assert_array_equal(get(pooled, n), slot[:n] - 1)
            np.testing.assert_array_equal(get(host, n), np.where(slot[:n] > 0, -1, order[:n]))
    finally:
        alloc.free_all()


@pytest.fixture
def device():
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from types import SimpleNamespace

    from hipengine.core.hip import HipMemcpyKind, get_hip_runtime
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.hip_gfx1151.nemochonk import NemochonkGlue
    from hipengine.runtime.nemochonk_device import DeviceAllocator

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    runtime = get_hip_runtime()
    alloc = DeviceAllocator(runtime)

    def put(a, ptr=None):
        ptr = ptr or alloc.alloc(a.nbytes)
        runtime.memcpy(ptr, a.ctypes.data, a.nbytes, HipMemcpyKind.HOST_TO_DEVICE)
        return ptr

    def get(ptr, shape, dtype):
        runtime.stream_synchronize(0)
        out = np.empty(shape, dtype)
        runtime.memcpy(out.ctypes.data, ptr, out.nbytes, HipMemcpyKind.DEVICE_TO_HOST)
        return out

    yield SimpleNamespace(runtime=runtime, glue=NemochonkGlue(arch), alloc=alloc.alloc, put=put, get=get)
    alloc.free_all()


@pytest.mark.parametrize('k, n', [(32, 32), (160, 288), (768, 4096)])
@pytest.mark.parametrize('tokens, top_k', [(1, 10), (2, 64), (3, 10), (8, 10), (12, 10), (13, 10), (40, 3)])
def test_first_matrix_gives_the_same_bits_alone_and_shared(device, k, n, tokens, top_k):
    """Pairs with one expert may run together. Each must still give what it gives alone."""
    rng, experts, clamp = np.random.default_rng(k + tokens), 9, 10.0
    codes = rng.integers(0, 256, (experts, k // 32, n, 16), np.uint8)
    units = rng.integers(118, 124, (experts, k // 32, n), np.uint8)
    units[:, 0, ::7] = 0
    x = (rng.normal(size=(tokens, k)).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    ids = rng.integers(-1, experts, (tokens, top_k)).astype(np.int32)  # -1: computed elsewhere
    nibble = np.stack([codes & 15, codes >> 4], axis=-1).reshape(*codes.shape[:3], 32)
    value = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])[nibble & 7] * np.where(nibble & 8, -1, 1)
    weight = value * np.exp2(units.astype(np.float64) - 127)[..., None]
    inputs = (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(tokens, k // 32, 32)
    bank = device.put(codes), device.put(units)
    out = device.alloc(tokens * top_k * n * 2)

    def run(at, count):
        device.put(np.full((count * top_k, n), 7, np.uint16), out)
        device.glue.mxfp4_grouped_relu2(device.put(x[at:at + count]), *bank, device.put(ids[at:at + count]),
                                        out, count, top_k, k, n, clamp)
        return device.get(out, (count, top_k, n), np.uint16)

    together = run(0, tokens)
    assert np.array_equal(together, np.concatenate([run(t, 1) for t in range(tokens)]))
    assert np.all(together[ids < 0] == 7)
    for t, pair in np.argwhere(ids >= 0):
        want = np.maximum(clamp * np.tanh(np.einsum('snc,sc->n', weight[ids[t, pair]], inputs[t]) / clamp), 0) ** 2
        got = (together[t, pair].astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(got, want, rtol=.03, atol=1e-3)


@pytest.mark.parametrize('experts, top_k', [(5, 5), (32, 32), (300, 1), (512, 10), (512, 13), (1000, 12), (1024, 32)])
@pytest.mark.parametrize('softmax, bias_on_logits', [(False, True), (False, False), (True, True)])
def test_router_takes_the_best_experts(device, experts, top_k, softmax, bias_on_logits):
    rng, tokens = np.random.default_rng(experts + top_k), 6
    # Coarse steps give equal keys, of which the lowest index goes first.
    logits = (rng.integers(-24, 24, (tokens, experts)) / 8).astype(np.float32)
    bias = (rng.integers(-4, 5, experts) / 8).astype(np.float32)
    ids, weights = device.alloc(tokens * top_k * 4), device.alloc(tokens * top_k * 4)
    device.glue.router_topk(device.put(logits), device.put(bias), ids, weights, tokens, experts, top_k,
                            int(softmax), 1, int(bias_on_logits), 2.5)
    got = device.get(ids, (tokens, top_k), np.int32)
    wide = logits.astype(np.float64)
    score = np.exp(wide) / np.exp(wide).sum(1, keepdims=True) if softmax else 1 / (1 + np.exp(-wide))
    if bias_on_logits:
        np.testing.assert_array_equal(got, np.argsort(-(logits + bias), axis=1, kind='stable')[:, :top_k])
    else:  # rounding may order keys that are equal here
        key = score + bias
        best = -np.sort(-key, axis=1)[:, :top_k]
        np.testing.assert_allclose(np.take_along_axis(key, got, 1), best, atol=1e-6)
        assert all(len(set(row)) == top_k for row in got)
    chosen = np.take_along_axis(score, got, 1)
    np.testing.assert_allclose(device.get(weights, (tokens, top_k), np.float32),
                               chosen / chosen.sum(1, keepdims=True) * 2.5, rtol=2e-6)


@pytest.mark.parametrize('slots, most', [(3, 2), (200, 2), (446, 1), (5000, 16), (300, 0)])
def test_routes_match_a_scalar_model(device, slots, most):
    """Slots, mail, heat and promotions of every step against the same rules in Python."""
    from hipengine.runtime.nemochonk_residency import MAX_POOL_PAIRS, mail_bytes

    rng, layers, experts, width, top_k = np.random.default_rng(slots), 6, 300, 64, 10
    keys, cooling, margin, floor = layers * experts, 0.01, 1.1, 1.5
    words = 1 + 3 * keys + 2 * slots + MAX_POOL_PAIRS
    state_ptr, ids_ptr, copies_ptr = device.alloc(4 * words, zero=True), device.alloc(4 * 80), device.alloc(4 * 32)
    size = mail_bytes(width, top_k)
    mail = device.runtime.host_malloc(size, coherent=True)
    try:
        ctypes.memset(mail, 0, size)
        lookup, owner, waiting = np.zeros(keys, int), np.zeros(slots, int), np.zeros(keys, bool)
        heat, heated, promoted = np.zeros(keys), np.zeros(keys, int), 0
        for step in range(1, 150):
            base, tokens = int(rng.integers(layers)) * experts, int(rng.choice([1, 2, 8]))
            pairs = tokens * top_k
            ids = np.concatenate([rng.permutation(40 if step % 3 else experts)[:top_k] for _ in range(tokens)]).astype(np.int32)
            share, latent = rng.random(pairs).astype(np.float32), rng.integers(0, 65536, (tokens, width)).astype(np.uint16)
            device.glue.split_routes(
                device.put(ids, ids_ptr), device.put(share), device.put(latent), state_ptr,
                device.runtime.host_get_device_pointer(mail), copies_ptr, keys=keys, slots=slots, pairs=pairs,
                tokens=tokens, width=width, experts=experts, base=base, most=most, sequence=step, cooling=cooling,
                margin=margin, floor=floor)
            slot = device.get(ids_ptr, pairs, np.int32)

            waiting[base:base + experts] = False
            expected = np.where(waiting[base + ids], 0, lookup[base + ids]) - 1
            np.testing.assert_array_equal(slot, expected)
            assert ctypes.c_uint32.from_address(mail).value == step
            np.testing.assert_array_equal((ctypes.c_int32 * pairs).from_address(mail + 64), np.where(slot < 0, ids, -1))
            np.testing.assert_array_equal((ctypes.c_float * pairs).from_address(mail + 64 + 4 * 128), share)
            sent = np.ctypeslib.as_array((ctypes.c_uint16 * latent.size).from_address(mail + 64 + 8 * 128))
            np.testing.assert_array_equal(sent, latent.ravel())

            now = heat * np.exp(-cooling * (step - heated))
            now[base + np.unique(ids)] += 1
            heat[base + ids], heated[base + ids] = now[base + ids], step
            if most:
                _, first = np.unique(ids, return_index=True)
                hot = sorted((-now[base + ids[i]], i) for i in first if slot[i] < 0)[:most]
                offers = []
                for thread in range(min(256, slots)):
                    cold = [(-1. if not owner[i] else now[owner[i] - 1], thread, i) for i in range(thread, slots, 256)
                            if i not in slot and not (owner[i] and waiting[owner[i] - 1])]
                    offers += [min(cold)] if cold else []
                to, moved = np.full(most, -1), np.full(most, -1)
                for n, ((warm, i), (cold, _, victim)) in enumerate(zip(hot, sorted(offers))):
                    if cold < 0 or -warm > margin * cold + floor:
                        to[n], moved[n] = victim, ids[i]
                        if owner[victim]:
                            lookup[owner[victim] - 1] = 0
                        owner[victim] = base + ids[i] + 1
                        lookup[base + ids[i]], waiting[base + ids[i]] = victim + 1, True
                        promoted += 1
                np.testing.assert_array_equal(device.get(copies_ptr, (2, most), np.int32), [to, moved])
            state = device.get(state_ptr, words, np.int32)
            assert state[0] == step
            np.testing.assert_array_equal(state[1:1 + keys], np.where(waiting, -lookup, lookup))
            np.testing.assert_array_equal(state[1 + keys:1 + keys + slots], owner)
        assert promoted > slots // 10 or not most
    finally:
        device.runtime.host_free(mail)


# Only a model wide enough for packed projections runs its routed branch beside
# the mixer; the narrow one covers the path in line.
@pytest.mark.parametrize('params, branched', [
    (dict(pattern='ME', num_experts=32), False),
    (dict(pattern='ME*E', num_experts=128, dim=256, expert_latent_dim=128, expert_hidden_dim=256), True),
])
def test_mapped_experts_match_resident(tmp_path, monkeypatch, params, branched):
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner, NemochonkDeviceWeights
    from hipengine.runtime.nemochonk_residency import ExpertResidency

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    path, _, _ = write_tiny_nemochonk_checkpoint(tmp_path / 'model', params=tiny_params(**params))
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)

    start_branch = NemochonkDeviceRunner._start_routed_branch

    def forward(spill, cached=False, branch=True):
        ran = []

        def record(self, block, tokens):
            ran.append((tokens, branch and start_branch(self, block, tokens)))
            return ran[-1][1]

        monkeypatch.setattr(NemochonkDeviceRunner, '_start_routed_branch', record)
        weights = NemochonkDeviceWeights(spec, index, target_arch=arch, use_w8_trunk=branched, use_lowp_trunk=branched)
        try:
            assert bool(weights.residency.cold) == spill
            if cached:
                assert weights.residency.caches
            else:
                weights.residency.caches.clear()
            runner = NemochonkDeviceRunner(spec, weights, context_length=128)
            try:
                results = []
                for rows, start in ((1, 1), (2, 2), (4, 5), (4, 5), (5, 9), (65, 1), (1, 1), (9, 3), (65, 2)):
                    runner.reset()
                    results.append(runner.forward(list(range(start, start + rows))).copy())
                assert all(on == (branch and branched and tokens <= 8) for tokens, on in ran)
                return results
            finally:
                runner.close()
        finally:
            weights.free()

    expected = forward(False, branch=False)
    for got, reference in zip(forward(False), expected, strict=True):
        np.testing.assert_array_equal(got, reference)
    plan = ExpertResidency.plan
    def spill_with_cache(self, blocks, *, budget, bank_bytes, **kwargs):
        plan(self, blocks, bank_bytes=bank_bytes, budget=bank_bytes // 2, **kwargs)

    monkeypatch.setattr(ExpertResidency, 'plan', spill_with_cache)
    for cached in (False, True):
        for got, reference in zip(forward(True, cached), expected, strict=True):
            np.testing.assert_array_equal(got, reference)


@pytest.mark.parametrize('cpu, lend', [(False, False), (True, False), (False, True), (True, True)])
def test_shared_and_staged_experts_match_resident(tmp_path, monkeypatch, cpu, lend):
    """The same bits wherever an expert runs: resident, pooled, on the CPU, or streamed ahead of a prompt."""
    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    from hipengine.core.hip import HipMemcpyKind
    from hipengine.kernels.backends import hip_target_arch_for_backend, resolve_backend
    from hipengine.kernels.host_x86.mxfp4_experts import supports_experts
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime import nemochonk_residency as residency
    from hipengine.runtime.nemochonk_device import NemochonkDeviceRunner, NemochonkDeviceWeights

    arch = hip_target_arch_for_backend(resolve_backend('auto'))
    if arch not in ('gfx1100', 'gfx1151'):
        pytest.skip('requires a supported Radeon')
    path, _, _ = write_tiny_nemochonk_checkpoint(tmp_path / 'model', params=tiny_params(
        pattern='ME*EME', num_experts=256 if lend else 128, experts_per_tok=10, dim=256, expert_latent_dim=128, expert_hidden_dim=256))
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    if not cpu:
        monkeypatch.setattr(residency, 'supports_experts', lambda *_: False)
    elif not supports_experts(128, 256, spec.num_experts_per_tok):
        pytest.skip('requires AVX2')
    if lend:
        monkeypatch.setattr(residency, 'PROMOTE_MOST', 16)  # to fill the pool in a few steps
    measured = []
    measure, link = residency.ExpertResidency._measure_cpu, residency.ExpertResidency._measure_link

    def measure_cpu(self):
        measured.append((measure(self), self.cpu.engine.stats()))
        return [(1, 90.0), (4, 135.0), (16, 315.0)]  # the split below must not depend on the host

    def measure_link(self, glue):
        assert 0 < link(self, glue) < 1e4
        return 232.0

    monkeypatch.setattr(residency.ExpertResidency, '_measure_cpu', measure_cpu)
    monkeypatch.setattr(residency.ExpertResidency, '_measure_link', measure_link)
    sent, ran, held = [], [], []
    steps = ((1, 1), (80, 2), (2, 3), (200, 1), (20, 4), (200, 7), *((1, i) for i in range(6)), (200, 7), (80, 2), (1, 9),
             (65, 2), (64, 1), (33, 5), *((n, 5 * n) for n in range(1, 9)), (100, 3), (20, 2), (1, 1))

    def forward(spill):
        weights = NemochonkDeviceWeights(spec, index, target_arch=arch, use_w8_trunk=True, use_lowp_trunk=True,
                                         context_length=256 if lend else None)
        tier = weights.residency
        try:
            assert bool(tier.lent) == (spill and lend)
            assert bool(tier._stage_tables) == spill and bool(tier.cpu) == (spill and cpu)
            runner = NemochonkDeviceRunner(spec, weights, context_length=256)
            try:
                assert (len(runner._batch_arrays) > 1) == (spill and lend)
                results = []
                for step, (rows, start) in enumerate(steps):
                    runner.reset()
                    results.append(runner.forward(list(range(start, start + rows))).copy())
                    if tier._staged:
                        sent.append(tier._staged.sent)
                    if tier.lent and tier._pool_valid:
                        owner = np.empty(tier.slots, np.int32)
                        tier.runtime.memcpy(owner.ctypes.data, tier.state + 4 * (1 + tier.keys), owner.nbytes,
                                            HipMemcpyKind.DEVICE_TO_HOST)
                        lent = next(n for size, (_, n) in runner._batch_arrays.items() if rows <= size)
                        held.append((rows, lent, int((owner[tier.slots - (lent or tier.lent):] > 0).sum())))
                    if spill and step == 14:
                        assert tier.demote(weights, tier.next_hot_block())
                    if spill and step == 25:
                        ran.append(tier.cpu and tier.cpu.engine.stats())
                        tier._invalidate()
                return results
            finally:
                runner.close()
        finally:
            weights.free()

    expected = forward(False)
    plan = residency.ExpertResidency.plan

    def spill_all(self, blocks, *, budget, bank_bytes, host_budget, **kwargs):
        plan(self, blocks, bank_bytes=bank_bytes, budget=int(bank_bytes * (2.7 if lend else 2.4)), host_budget=2 * bank_bytes, **kwargs)
        assert self.next_hot_block() is not None and self.cold

    monkeypatch.setattr(residency.ExpertResidency, 'plan', spill_all)
    results = forward(True)
    for step, (got, reference) in enumerate(zip(results, expected, strict=True)):
        if cpu and steps[step][0] > 64 and step < 26:
            # The CPU keeps decoding's arithmetic in prompts, so they agree only closely.
            np.testing.assert_allclose(got, reference, atol=.02 * np.abs(reference).max())
        else:
            np.testing.assert_array_equal(got, reference)
    # A prompt gives the same bits again after other requests changed the pool.
    for first, again in ((1, 13), (5, 12)):
        np.testing.assert_array_equal(results[first], results[again])
    assert max(sent) > residency.STAGE_PARTS  # the slots went around
    if lend:  # decoding fills the lent slots, and each prompt finds them empty
        assert max(n for *_, n in held) > 0 and not any(n for rows, _, n in held if rows > 64)
        assert all((lent > 0) == (rows > 64) for rows, lent, _ in held) and len({lent for _, lent, _ in held}) == 3
    if cpu:
        (times, probe), = measured
        assert [rows for rows, _ in times] == [1, 4, 16] and all(0 < us < 1e5 for _, us in times)
        assert probe['requests'] >= 6 and not probe['requests'] % 3
        assert ran[0]['experts'] > 500 + probe['experts']


@pytest.mark.parametrize('read', ['whole', 'greedy', 'draw'])
@pytest.mark.parametrize('rows', [1, 20, 100])
def test_an_expert_that_never_comes_ends_every_use(device, tmp_path, monkeypatch, rows, read):
    """The pass it happens in reports it, whether it reads a prompt or generates, and so does all that follows."""
    import time

    from hipengine.core.failure import DeviceWorkFailed, is_device_fault
    from hipengine.kernels.host_x86.mxfp4_experts import supports_experts
    from hipengine.loading.nemochonk import load_nemochonk_spec
    from hipengine.loading.safetensors import load_weight_index
    from hipengine.runtime import nemochonk_device, nemochonk_residency as residency

    path, _, _ = write_tiny_nemochonk_checkpoint(tmp_path / 'model', params=tiny_params(
        pattern='ME*EME', num_experts=128, experts_per_tok=10, dim=256, expert_latent_dim=128, expert_hidden_dim=256))
    index = load_weight_index(path)
    spec = load_nemochonk_spec(index)
    if not supports_experts(128, 256, spec.num_experts_per_tok):
        pytest.skip('requires AVX2')
    plan = residency.ExpertResidency.plan
    monkeypatch.setattr(residency.ExpertResidency, 'plan', lambda self, blocks, *, budget, bank_bytes, host_budget, **kw: plan(
        self, blocks, bank_bytes=bank_bytes, budget=int(2.4 * bank_bytes), host_budget=2 * bank_bytes, **kw))
    monkeypatch.setattr(residency.ExpertResidency, '_measure_cpu', lambda self: [(1, 9.0), (4, 13.5), (16, 31.5)])
    for module in (nemochonk_device, residency):
        monkeypatch.setattr(module, 'CPU_PATIENCE', 200)
    weights = nemochonk_device.NemochonkDeviceWeights(
        spec, index, target_arch=device.glue.target_arch, use_w8_trunk=True, use_lowp_trunk=True)
    try:
        tier = weights.residency
        assert tier.cpu and not any(tier._ahead.values())
        runner = nemochonk_device.NemochonkDeviceRunner(spec, weights, context_length=256)
        try:
            tokens = list(range(1, rows + 1))
            assert np.isfinite(runner.forward(tokens)).all()

            def run(tokens):
                if read == 'whole':
                    return runner.forward(tokens)
                if read == 'greedy':
                    return runner.argmax_logits(runner.forward_device(tokens, argmax_only=True)[0], 1)
                return runner.copy_logits_row(runner.forward_device(tokens, temperatures=[1.0])[0], 0, 1)

            with monkeypatch.context() as patch:
                for name in ('submit', 'submit_pairs'):
                    patch.setattr(tier.cpu.engine, name, lambda *_: None)
                runner.reset()
                start = time.perf_counter()
                with pytest.raises(DeviceWorkFailed) as caught:
                    run([token + 130 for token in tokens])
                assert time.perf_counter() - start < 1  # the waits after the first one are short
                assert is_device_fault(caught.value)
            for again in range(2):
                runner.reset()
                with pytest.raises(DeviceWorkFailed):
                    run(tokens)
                tier._invalidate()  # as a failed launch does; the CPU's part is gone then
        finally:
            runner.close()
    finally:
        weights.free()


@pytest.mark.parametrize('arch', ['gfx1100', 'gfx1151'])
def test_no_kernel_uses_scratch_memory(arch):
    """The runtime stops the queue around a launch with scratch, for 180 us on a W7900."""
    from pathlib import Path

    from hipengine.core.pm4 import extract_elf_section, parse_amdgpu_kernels, select_amdgpu_code_object
    from hipengine.kernels.hip_gfx1151.nemochonk import build_nemochonk_glue
    from hipengine.kernels.hip_gfx1151.nemochonk_lowp import build_nemochonk_lowp

    try:
        ctypes.CDLL('libamdhip64.so')
    except OSError:
        pytest.skip('HIP unavailable')
    for build in (build_nemochonk_glue, build_nemochonk_lowp):
        binary = Path(build(arch)._name).read_bytes()
        image = select_amdgpu_code_object(extract_elf_section(binary, '.hip_fatbin'), arch).image
        kernels = parse_amdgpu_kernels(image)
        assert kernels
        # Nothing launches prefill64 outside of its test.
        assert {name for name, k in kernels.items() if k.private_segment_size and 'lowp_prefill64' not in name} == set()
