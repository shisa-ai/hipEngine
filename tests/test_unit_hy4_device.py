"""Hy4 generation picks the device-resident session by request shape and kernel capability."""
from __future__ import annotations

from threading import RLock
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.generation import hy4_gguf
from hipengine.generation.registry import GenerationRequest
from hipengine.kvcache.prompt_reuse import PromptReuse


@pytest.mark.parametrize('pos, compact', [(6143, False), (6144, True), (132096, True)])
def test_sparse_prefill_crossover(monkeypatch, pos, compact):
    from hipengine.kernels.hip_gfx1151.attention import hy4_value
    from hipengine.runtime import hy4_attention

    calls = []
    monkeypatch.setattr(hy4_value, 'wmma_scores', lambda *a, **kw: calls.append('dense'))
    monkeypatch.setattr(hy4_value, 'half_values', lambda *a, **kw: True)
    monkeypatch.setattr(hy4_value, 'sparse_products', lambda *a, **kw: calls.append('compact'))
    monkeypatch.setattr(hy4_attention, 'hy4_sparse_mask', lambda *a, **kw: calls.append('mask'))
    monkeypatch.setattr(hy4_attention, 'hy4_sink_softmax_rows', lambda *a, **kw: calls.append(a[4]))
    hy4_attention.strided_attention(None, 1, 2, 3, 4, 5, 32, 32, 576, 512, pos + 32, pos, 0, 0, 1 / 16,
                                    active=6, score_product=hy4_value.wmma_scores, value_product=hy4_value.half_values)
    assert calls == (['compact', 2048, 'compact'] if compact else ['dense', 'mask', pos + 32])


def test_hy4_default_selects_qualified_prefill_and_decode_without_strict_fallback():
    from hipengine.execution_profiles import ExecutionProfile, resolve_default_execution_profile, resolve_runtime_profile
    from hipengine.generation import register_builtin_generators

    register_builtin_generators()
    key = dict(model='hy4_gguf', backend='hip_gfx1151', quant='gguf_q4_k_m')
    assert resolve_default_execution_profile(**key) is ExecutionProfile.PRODUCTION
    production = resolve_runtime_profile(**key, profile='production')
    fast = resolve_runtime_profile(**key, profile='fast')
    strict = resolve_runtime_profile(**key, profile='strict')
    assert not production.fell_back_to_strict
    assert production.binder is fast.binder and production.binder is not None
    assert production.factory is fast.factory
    assert not fast.fell_back_to_strict
    for plan in (production, fast, strict):
        decode, = [s for s in plan.manifest['selections'] if s['scope'] == 'dense_decode']
        expected = 'dense_panel_dot4_group16_decode_f32' if plan is not strict else 'pack8_gemv_f32_f32_out'
        assert decode['selected_variant'] == expected
        expert, = [s for s in plan.manifest['selections'] if s['scope'] == 'expert_decode']
        expected = 'selected_dot4_decode_f32' if plan is not strict else 'selected_wavecol_uniform_fixed_gemv_f32_f32_out'
        assert expert['selected_variant'] == expected
        value, = [s for s in plan.manifest['selections'] if s['layer'] == 'attention_value']
        assert value['selected_variant'] == ('full_strided_solution' if plan is strict else 'wmma_fp16_acc32')
        score, = [s for s in plan.manifest['selections'] if s['layer'] == 'attention_score']
        assert score['selected_variant'] == ('strided_fp32' if plan is strict else 'wmma_score_fp16_acc32')
    assert production.manifest['selections'] == fast.manifest['selections']
    assert production.strict_manifest_sha256 == strict.manifest_sha256
    assert strict.binder is None and strict.manifest['selections'] != production.manifest['selections']


class FakeSession:
    """Records construction and release; yields a fixed token."""

    built = []
    closed = 0
    fail_after = None

    def __init__(self, cfg, weights, engram, needed, *, prompt_length=None, rows=512, make_room=None):
        self.kind = type(self).__name__
        self.needed, self.prompt_length = needed, prompt_length
        self.steps = 0
        FakeSession.built.append(self)

    def prefill_chunk(self, tokens, *, logits=True, check=None):
        return np.array([0., 1., 2., 3.]) if logits else None

    def step(self, token, *, logits=True):
        self.steps += 1
        if FakeSession.fail_after is not None and self.steps > FakeSession.fail_after:
            raise TimeoutError('deadline')
        return np.array([0., 1., 2., 3.]) if logits else None

    def close(self):
        FakeSession.closed += 1


class FakeDevice(FakeSession):
    pass


class FakeWeights:
    prefill_rows = 32  # the production chunk width: prompts go through prefill_chunk


def generator(monkeypatch, *, limit=8):
    FakeSession.built, FakeSession.closed, FakeSession.fail_after = [], 0, None
    monkeypatch.setattr(hy4_gguf, 'Hy4Session', FakeSession)
    monkeypatch.setattr(hy4_gguf, 'Hy4DeviceSession', FakeDevice)
    monkeypatch.setattr(hy4_gguf, 'Hy4Weights', FakeWeights)
    monkeypatch.setattr(hy4_gguf, 'sparse_limit', lambda cfg: limit)
    monkeypatch.setattr(hy4_gguf, 'missing_capability', lambda weights, cfg: None)
    g = object.__new__(hy4_gguf.Hy4GGUFGenerator)
    g.reuse = PromptReuse(64)
    g.model = SimpleNamespace(config=SimpleNamespace(vocab=4))
    g.weights = FakeWeights()
    g.engram = None
    g._lock = RLock()
    g.max_sequence_length = 64
    g.prepare = lambda: None
    g.tokenizer = SimpleNamespace(eos_token_id=3, decode=lambda ids, **_: str(tuple(ids)),
                                  incremental_decoder=lambda: SimpleNamespace(feed=lambda _: ''))
    return g


def request(tokens=2, max_tokens=1):
    # Greedy always picks token 3; ignore_eos keeps the decode loop running.
    return GenerationRequest(((1,) * tokens,), max_tokens, 0., 1., True)


def test_device_session_covers_the_dense_range(monkeypatch):
    g = generator(monkeypatch)
    out, = g.generate_detailed(request(tokens=2, max_tokens=3))
    # 2 prompt tokens + 2 further evaluated tokens = 4 positions, below the 8-position limit.
    assert [type(s).__name__ for s in FakeSession.built] == ['FakeDevice']
    assert FakeSession.built[0].needed == 4 and FakeSession.built[0].prompt_length == 2
    assert FakeSession.closed == 1
    assert out.generated_token_ids == (3, 3, 3)
    assert FakeSession.built[0].steps == 2  # the last sampled token is not evaluated


def test_sparse_device_capacity_tracks_supported_geometry():
    from hipengine.runtime.hy4_device import sparse_limit

    cfg = SimpleNamespace(context=65536, index_top_k=2048, pool=4, index_heads=16, index_key=128,
                          kv_rank=512, rope=64, indexed=(True, False), sliding=(False, True), window=512)
    assert sparse_limit(cfg) == 65536
    cfg.context = 1 << 20
    assert sparse_limit(cfg) == 1 << 20
    cfg.context = 8704
    assert sparse_limit(cfg) == 8704
    cfg.pool = 2
    assert sparse_limit(cfg) == 2048


def test_beyond_device_capacity_uses_the_host_session(monkeypatch):
    g = generator(monkeypatch)
    g.generate_detailed(request(tokens=2, max_tokens=3))
    g.generate_detailed(request(tokens=7, max_tokens=2))  # 8 positions: still dense
    g.generate_detailed(request(tokens=7, max_tokens=3))  # 9 positions: the sparse indexer takes over
    assert [type(s).__name__ for s in FakeSession.built] == ['FakeDevice', 'FakeDevice', 'FakeSession']
    assert [s.needed for s in FakeSession.built] == [4, 8, 9]
    assert FakeSession.closed == 3


def test_missing_kernel_uses_the_host_session(monkeypatch):
    g = generator(monkeypatch)
    monkeypatch.setattr(hy4_gguf, 'missing_capability', lambda weights, cfg: 'hy4_routed_sum')
    g.generate_detailed(request())
    assert [type(s).__name__ for s in FakeSession.built] == ['FakeSession']


def test_plain_weights_use_the_host_session(monkeypatch):
    g = generator(monkeypatch)
    g.weights = SimpleNamespace(prefill_rows=1)  # the NumPy test double is not a resident weight set
    g.generate_detailed(request())
    assert [type(s).__name__ for s in FakeSession.built] == ['FakeSession']


@pytest.mark.parametrize('short_on_memory', [True, False])
@pytest.mark.parametrize('per_head', [False, True])
def test_optional_weight_panels_preserve_raw_weights_on_allocation_failure(short_on_memory, per_head):
    from hipengine.core.hip import HipError
    from hipengine.runtime.hy4_weights import Hy4Weights, Q

    # Two eligible large matrices require separate owners. If allocation races
    # the capacity check, the first owner must be freed before raw fallback.
    shape = (16384, 4096)
    size = shape[0] * (shape[1] // 32) * 34
    if per_head:
        shape = (32, 512, 4096)
    raw = {f'blk.{i}.attn_k_b.weight': (ptr, shape, Q.Q8_0, size) for i, ptr in enumerate((128, 256))}
    calls = []

    def malloc(nbytes):
        calls.append(('malloc', nbytes))
        if len(calls) == 2:
            raise HipError(2, 'out of memory')
        return 4096

    runtime = SimpleNamespace(mem_get_info=lambda: (0 if short_on_memory else 16 << 30, 32 << 30),
                              malloc=malloc, free=lambda ptr: calls.append(('free', ptr)))
    dense = {512: 1024} if per_head else {}
    w = SimpleNamespace(runtime=runtime, _device=raw.copy(), _dense_panels=dense.copy(), _head_panels={},
                        resident_bytes=2 * size)
    Hy4Weights._prepare_weight_panels(w, per_head=per_head)
    assert calls == ([] if short_on_memory else [('malloc', size), ('malloc', size), ('free', 4096)])
    assert w._dense_panels == dense and not w._head_panels
    assert w._device == raw and w.resident_bytes == 2 * size


def test_session_is_released_when_generation_fails(monkeypatch):
    g = generator(monkeypatch)
    FakeSession.fail_after = 0
    with pytest.raises(TimeoutError, match='deadline'):
        g.generate_detailed(request(tokens=2, max_tokens=3))
    assert FakeSession.closed == 1
