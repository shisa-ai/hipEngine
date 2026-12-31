"""Budget, overrides and ownership for Muse's resident decode graph."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from hipengine.core.pm4 import transport
from hipengine.core.pm4.errors import Pm4InspectionError
from hipengine.execution_profiles import resolve_default_execution_profile, resolve_runtime_profile
from hipengine.generation import register_builtin_generators
from hipengine.runtime.muse_glimmer import MuseGlimmerResidentSession as Session


@pytest.mark.parametrize('backend,policies,integer,sampled', [
    ('hip_gfx1100', ('hipgraph', 'pm4_tree16', 'pm4_tree16'), ('production', 'fast'), ('fast',)),
    ('hip_gfx1151', ('hipgraph', 'pm4_min32_tree16', 'pm4_min32_tree16'), ('production', 'fast'), ('production', 'fast')),
])
def test_muse_plans_scope_integer_verification(backend, policies, integer, sampled):
    register_builtin_generators()
    identity = dict(model='muse_glimmer_gguf', backend=backend, quant='gguf_q4_k_m')
    assert resolve_default_execution_profile(**identity).value == 'production'
    strict = resolve_runtime_profile(**identity, profile='strict')
    for profile, policy in zip(('strict', 'production', 'fast'), policies, strict=True):
        plan = resolve_runtime_profile(**identity, profile=profile)
        assert not plan.fell_back_to_strict
        assert plan.strict_manifest_sha256 == strict.manifest_sha256
        assert plan.manifest['graph_policy'] == policy
        owner = SimpleNamespace(uniform_verify_variant=None, sampled_verify_variant=None)
        plan._bind_generator(owner)
        assert owner.uniform_verify_variant == ('uniform_int8_bf16' if profile in integer else None)
        assert owner.sampled_verify_variant == ('uniform_int8_bf16' if profile in sampled else None)
        choices = {item['scope']: item for item in plan.manifest['selections']}
        if backend == 'hip_gfx1151':
            assert choices.pop('resident_ar')['selected_variant'] == 'muse_glimmer_shared'
        draws = choices.pop('dflash_sampled_verify')
        assert (draws['selected_variant'] == 'uniform_int8_bf16') == (profile in sampled)
        assert set(choices) == {'dflash_uniform_verify', 'dflash_uniform_t16_verify', 'dflash_t16_verify'}
        selection, standard = choices['dflash_uniform_verify'], choices['dflash_t16_verify']
        assert selection['registry_quant'] == 'gguf_q4_k_uniform_20_v1'
        wide = choices['dflash_uniform_t16_verify']
        assert wide['registry_quant'] == standard['registry_quant']
        assert wide['selected_variant'] == selection['selected_variant']
        assert standard['registry_quant'] == 'gguf_q4_k_t16_v1'
        assert standard['selected_variant'] == 'dense_rowtile_gemv_bf16_bf16_out'
        assert selection['selected_variant'] == (
            'uniform_int8_bf16' if profile in integer else 'dense_rowtile_gemv_bf16_bf16_out')


def test_gfx1151_glimmer_operators_register_before_generator_import():
    # conftest imports every operator before refreshing aliases. Check a
    # fresh process too: regular users don't get that second registration.
    import subprocess
    import sys

    subprocess.run([sys.executable, '-c', """
from hipengine.kernels.backends import load_backend_kernel_package
from hipengine.kernels.registry import resolve
load_backend_kernel_package('hip_gfx1151')
for layer, variant in (('attention_decode', 'muse_glimmer_gated_int8'),
                       ('dflash_head_rmsnorm_rotary', 'muse_glimmer_draft_keys'),
                       ('dense_gemv', 'wmma16_split_k_bf16_out')):
    resolve(backend='hip_gfx1151', layer=layer, quant='bf16', variant=variant)
"""], check=True)


@pytest.mark.parametrize('size,registered,staged', [
    (15, True, ()), (16, True, (2,)), (31, True, (2,)), (32, True, (4, 2)),
    (512, True, (4, 2)), (512, False, ()),
])
def test_prompt_taps_stage_only_fitting_chunks(monkeypatch, size, registered, staged):
    from hipengine.runtime import muse_glimmer as module

    s = object.__new__(Session)
    s._closed, s.backend, s.runtime = False, 'hip_gfx1100', Mock()
    s.prefill_chunk, s.max_context = 4, 16
    s._begin_prefill = Mock()
    s.config = SimpleNamespace(n_layers=3, n_embd=2)
    s._f16_staging = SimpleNamespace(ptr=7, nbytes=32)
    s._prefill_fullgemm_workspace = None
    copy = Mock()
    monkeypatch.setattr(module, 'is_registered', lambda key: registered)
    monkeypatch.setattr(module, 'resolve', Mock(return_value=copy))
    events = []

    def forward(ids, *, position_offset, tap_layers, tap_writer=None):
        events.append(('forward', position_offset))
        if tap_writer is not None:
            tap_writer(100, 1)
            tap_writer(101, 0)
            return np.array([position_offset]), None
        return np.array([position_offset]), np.zeros((len(ids), 2, 2))

    s._forward_block = forward
    destination = SimpleNamespace(ptr=200, nbytes=size)
    def consume(count, pos):
        events.append(('device', pos, count))
    logits, taps = s.prefill_with_taps(
        list(range(10)), (2, 0), start=4, staged_sink=(destination, consume),
        tap_sink=lambda a, pos: events.append(('host', pos, len(a))),
    )
    assert events == [('forward', 4), ('device' if 4 in staged else 'host', 4, 4),
                      ('forward', 8), ('device' if 2 in staged else 'host', 8, 2)]
    assert [c.args for c in copy.call_args_list] == [
        (ptr, 200, rows, 2, 4, offset) for rows in staged for ptr, offset in ((100, 2), (101, 0))]
    assert all(c.kwargs == {'runtime': s.runtime} for c in copy.call_args_list)
    assert logits.tolist() == [8] and taps.shape == (0, 2, 2)


@pytest.mark.parametrize('layers', [(1, 1), (-1,), (3,)])
def test_prompt_taps_reject_unwritten_slots_before_prefill(layers):
    s = object.__new__(Session)
    s._closed, s.max_context = False, 16
    s.config = SimpleNamespace(n_layers=3, n_embd=2)
    s._begin_prefill = Mock()
    with pytest.raises(ValueError, match='tap layers'):
        s.prefill_with_taps([1], layers)
    s._begin_prefill.assert_not_called()


def test_uniform_verifier_rejects_oversized_eager_blocks_before_launch():
    session = object.__new__(Session)
    session._closed = False
    session._int8_verify = Mock()
    session.max_context = session.prefill_chunk = 1024
    session._length = 0
    session._cross_attn_split_threshold = Mock()
    session._ensure_verify_graph = Mock(return_value=None)
    session._images = None
    with pytest.raises(ValueError, match='verification workspace'):
        session.verify_with_taps([1] * (session._MAX_VERIFY_ROWS + 1), [0])
    session._ensure_verify_graph.assert_not_called()


@pytest.mark.parametrize('m,k,n,uniform,expected', [
    (16, 512, 128, True, True), (8, 256, 32, True, True), (17, 512, 128, True, False),
    (16, 768, 128, True, False), (16, 512, 144, True, False), (8, 256, 32, False, False),
])
def test_draft_only_borrows_compatible_verifier_buffers(monkeypatch, m, k, n, uniform, expected):
    from hipengine.runtime import muse_glimmer_dflash as draft
    from hipengine.runtime.muse_glimmer import UniformVerifier

    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.runtime, d.backend = Mock(), 'hip_gfx1100'
    d._weights = {'proj': SimpleNamespace(spec=SimpleNamespace(uniform_t16=uniform))}
    verifier = UniformVerifier(Mock(), Mock(), 11, 16, 512, 128)
    integer, exact = Mock(), Mock()
    monkeypatch.setattr(UniformVerifier, 'linear', integer)
    monkeypatch.setattr(draft, 'launch_gguf_linear_exact_rows', exact)
    d._linear(1, 'proj', 2, m, k, n, verifier=verifier)
    assert integer.called is expected and exact.called is not expected


@pytest.mark.parametrize('rows,k,n,variant', [
    (1, 256, 128, None), (7, 256, 128, None), (8, 256, 128, None), (15, 256, 128, None),
    (16, 256, 128, 'wmma16_split_k_bf16_out'), (16, 6656, 1664, 'wmma16_split_k_bf16_out'),
    (16, 288, 128, 'prefill_wmma32x64_bf16_out'), (16, 256, 129, 'prefill_wmma32x64_bf16_out'),
    (17, 256, 128, None), (16, 272, 128, None), (33, 256, 128, None), (4096, 256, 128, None),
])
def test_draft_conv_small_tile_dispatch(monkeypatch, rows, k, n, variant):
    from hipengine.runtime import muse_glimmer_dflash as draft

    register_builtin_generators()
    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.runtime, d.backend = Mock(), 'hip_gfx1100'
    d._weights = {'conv': SimpleNamespace(spec=SimpleNamespace(quant_key='bf16'),
                                          allocation=lambda: SimpleNamespace(tensor=SimpleNamespace(ptr=9)))}
    small, fallback = Mock(), Mock()
    monkeypatch.setattr(draft, 'resolve', Mock(return_value=small))
    monkeypatch.setattr(draft, 'launch_gguf_linear', fallback)
    d._linear_bf16_dense(1, 'conv', 2, rows, k, n, verifier=Mock())
    assert small.called == bool(variant) and fallback.called != bool(variant)
    if variant:
        assert draft.resolve.call_args.kwargs['variant'] == variant
        small.assert_called_once_with(1, 9, 2, rows, k, n, runtime=d.runtime)
    fallback.reset_mock()
    d._linear_bf16_dense(1, 'conv', 2, rows, k, n)
    fallback.assert_called_once()


@pytest.mark.parametrize('extra,uniform,used', [(-1, True, False), (0, True, True),
                                               (4096, True, True), (0, False, False)])
def test_generated_feature_scratch_capacity(extra, uniform, used):
    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter
    from hipengine.runtime.muse_glimmer import UniformVerifier
    from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_uniform import workspace_bytes

    d = object.__new__(MuseGlimmerDFlashDrafter)
    d.runtime = Mock()
    d._inj_feat, d._inj_hidden = SimpleNamespace(ptr=1), SimpleNamespace(ptr=2)
    d._inj_normed = SimpleNamespace(ptr=3, nbytes=workspace_bytes(4, 1280) + extra)
    weight = Mock()
    weight.spec.uniform_t16 = uniform
    d._weights = {'fc.weight': weight}
    d._inject_linear = Mock()
    v = UniformVerifier(Mock(), Mock(), 7, 16, 512, 512)
    d._inject_features(4, 1280, 256, v)
    assert v.project.called is used and d._inject_linear.called is not used
    if used:
        assert v.prepare.call_args.args[:2] == (1, 3)
    d._inject_features(4, 1280, 256, None)
    assert d._inject_linear.called


@pytest.mark.parametrize('rows,layers,width,short,mixed,expected', [
    (1, 1, 16, False, False, True), (8, 5, 1024, False, False, True),
    (16, 8, 128, False, False, True), (17, 5, 128, False, False, False),
    (7, 9, 128, False, False, False), (4, 2, 1040, False, False, False),
    (4, 2, 128, True, False, False), (3, 5, 1024, False, True, False),
])
def test_generated_kv_checks_every_layer_before_writing(monkeypatch, rows, layers, width, short, mixed, expected):
    from hipengine.runtime.muse_glimmer import UniformVerifier
    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

    d = object.__new__(MuseGlimmerDFlashDrafter)
    d.runtime, d.max_context = Mock(), 4096
    d.config = SimpleNamespace(n_layers=layers, n_embd=256, n_kv_heads=1, head_dim=width, rms_eps=1e-6)
    stride = rows * width * 2
    d._inj_k_bf16 = SimpleNamespace(ptr=300, nbytes=stride * layers - short)
    d._inj_normed, d.cos_table, d.sin_table = (SimpleNamespace(ptr=p) for p in (4, 5, 6))
    d._kv = [(SimpleNamespace(ptr=1000000 + 2*i), SimpleNamespace(ptr=1000001 + 2*i)) for i in range(layers)]
    d._ptr = lambda name: 100 + int(name.split('.')[1])
    d._weights = {}
    for i in range(2 * layers):
        w = Mock()
        w.spec.uniform_t16 = True
        w.allocation.return_value.tensor.ptr = 20 + i
        d._weights[f"blk.{i // 2}.attn_{'kv'[i % 2]}.weight"] = w
    v = UniformVerifier(Mock(), Mock(), 7, 32, 256, 2048, project_narrow=Mock(), append_keys=Mock())
    monkeypatch.setattr(UniformVerifier, 'project_for', lambda self, t: Mock() if mixed and t is w else v.project)
    assert d._inject_batch(v, rows, 2048, 128) is expected
    if not expected:
        v.prepare.assert_not_called()
        v.project_narrow.assert_not_called()
        v.append_keys.assert_not_called()
        return
    segments, keys = [], []
    for i, (k, val) in enumerate(d._kv):
        segments.extend([(20 + 2*i, 300 + stride*i), (21 + 2*i, val.ptr + 128)])
        keys.append((100 + i, k.ptr + 128))
    v.prepare.assert_called_once_with(4, 7, rows, 256, runtime=d.runtime)
    v.project_narrow.assert_called_once_with(7, segments, rows, 256, width, runtime=d.runtime)
    v.append_keys.assert_called_once_with(300, keys, 5, 6, eps=1e-6, n_kv_heads=1, head_dim=width,
                                         position_offset=2048, max_positions=4096, tokens=rows, runtime=d.runtime)


def test_draft_key_batch_rejects_bad_extents_and_reused_slices():
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import muse_glimmer_draft_key_batch

    valid = dict(planes=[(2, 3), (4, 5)], tokens=16, n_kv_heads=8, head_dim=128,
                 position_offset=4096, max_positions=4112, eps=1e-6)
    for change in (dict(planes=[]), dict(planes=[(2, 10 + i) for i in range(9)]),
                   dict(planes=[(2, 3), (4, 3)]), dict(planes=[(2, 1)]), dict(planes=[(2, 4), (4, 5)]),
                   dict(tokens=0), dict(tokens=17, position_offset=0), dict(n_kv_heads=9),
                   dict(head_dim=63), dict(position_offset=-1), dict(position_offset=4097)):
        with pytest.raises(ValueError):
            muse_glimmer_draft_key_batch(1, cos=6, sin=7, **(valid | change))


def test_draft_candidates_reject_bad_offsets_and_scratch_aliases():
    from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_bf16_candidates

    valid = dict(rows=15, vocab=202048, width=6656, rank=256, scratch=7)
    for change in (dict(rows=0), dict(rows=65536, vocab=4096), dict(rows=8192, vocab=262144),
                   dict(vocab=4095), dict(vocab=262145), dict(width=0), dict(rank=0), dict(rank=257),
                   *(dict(scratch=p) for p in range(7))):
        with pytest.raises(ValueError):
            dflash2_bf16_candidates(1, 2, 3, 4, 5, 6, **(valid | change))


@pytest.mark.parametrize('vocab,k,scale,cap,raw', [
    (4095, 16, 0., 0., False), (4096, 16, 0., 0., True), (202048, 16, 1., 0., True),
    (262144, 16, 1., 0., True), (262145, 16, 1., 0., False), (8192, 8, 1., 0., False),
    (8192, 16, .5, 0., False), (8192, 16, 1., 30., False),
])
def test_only_raw_tree_rows_borrow_draft_logits(monkeypatch, vocab, k, scale, cap, raw):
    from hipengine.runtime import muse_glimmer_dflash as draft

    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.config = SimpleNamespace(n_embd=256, selector_rank=16, selector_top_k=k, logit_scale=scale,
                               final_logit_softcapping=cap)
    d.backend, d.vocab_size, d.runtime = 'hip_gfx1100', vocab, Mock()
    d._ptr = lambda name: 9
    d._draft_forward, d._run_selector = Mock(return_value=4), Mock()
    d.logits_bf16, d.logits_f32, d.normed, d.topk_ids, d.topk_vals, d.selector_h, d.token_ids = (
        SimpleNamespace(ptr=i) for i in range(1, 8))
    v = SimpleNamespace(draft_candidates=Mock())
    monkeypatch.setattr(draft, 'resolve', Mock(return_value=Mock()))
    monkeypatch.setattr(draft, 'copy_device_to_host', Mock())
    d.draft_block_edges(np.arange(4), verifier=v)
    assert d._draft_forward.call_args.kwargs['raw_logits'] is raw
    assert d._run_selector.called is not raw
    assert v.draft_candidates.called is raw
    if raw:
        v.draft_candidates.assert_called_once_with(1 + 2*vocab, 3 + 512, 9, 4, 5, 6, 2,
                                                   3, vocab, 256, 16, runtime=d.runtime)


@pytest.mark.parametrize('layers', [0, 1, 5])
def test_draft_norm_schedule_ends_at_the_head(layers):
    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

    d = object.__new__(MuseGlimmerDFlashDrafter)
    d.config = SimpleNamespace(n_layers=layers)
    d._ptr = lambda name: name
    assert [d._next_norm(i) for i in range(layers + 1)] == [
        *(f'blk.{i}.attn_norm.weight' for i in range(layers)), 'output_norm.weight',
    ]


@pytest.mark.parametrize('rows,k,group,taps,registered,mixed,pre,post', [
    (16, 6656, 16, 2, True, False, True, True), (5, 256, 16, 2, True, False, True, True),
    (15, 7936, 16, 2, True, True, False, True), (17, 8192, 16, 2, True, False, True, True),
    (16, 8448, 16, 2, True, False, True, False), (16, 6656, 32, 2, True, False, False, False),
    (16, 6656, 16, 3, True, False, False, False), (16, 512, 16, 1, True, False, False, False),
    (16, 512, 16, 2, False, False, False, False), (16, 512, 0, 0, True, False, False, False),
])
def test_draft_conv_boundaries(monkeypatch, rows, k, group, taps, registered, mixed, pre, post):
    from hipengine.runtime import muse_glimmer_dflash as draft

    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.runtime, d.backend = Mock(), 'hip_gfx1100'
    d.config = SimpleNamespace(n_embd=k, conv_group_size=group, conv_kernel_size=taps, rms_eps=1e-6)
    d.conv_dyn, d.conv_out, d.normed = [SimpleNamespace(ptr=i) for i in (11, 12, 13)]
    d._conv_features = 2 * taps * (k // group) if group else 0
    d._weights = {name: Mock() for name in ('q', 'k', 'v', 'attn_conv_base')}
    for name, w in d._weights.items():
        w.spec.uniform_t16 = name != 'k' or not mixed
    d._weights['attn_conv_base'].allocation.return_value.tensor.ptr = 101
    d._linear_bf16_dense = Mock()
    prefix = 'attn_' if group else None
    conv, exact, add, norm = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(draft, 'dflash2_grouped_conv_f32base', conv)
    monkeypatch.setattr(draft, 'launch_gguf_linear_exact_rows', exact)
    monkeypatch.setattr(draft, 'gguf_bf16_add', add)
    monkeypatch.setattr(draft, 'gemma4_rmsnorm_f32w_bf16', norm)
    v = draft.UniformVerifier(Mock(), Mock(), 7, 32, 8448, 512, project_group=Mock(),
                              prepare_conv=Mock() if registered else None,
                              conv_add_norm=Mock() if registered else None)
    kw = dict(runtime=d.runtime)
    d._linear_group(13, rows, k, [('q', 21, 512), ('k', 22, 128), ('v', 23, 128)], v, conv_prefix=prefix)
    assert d._linear_bf16_dense.called == bool(group)
    assert conv.called == (bool(group) and not pre)
    if pre:
        v.prepare_conv.assert_called_once_with(13, 11, 101, 7, rows, k, **kw)
        v.prepare.assert_not_called()
    else:
        if registered:
            v.prepare_conv.assert_not_called()
        assert v.prepare.call_count == (2 if mixed else 1)
        assert v.prepare.call_args.args == (12 if group else 13, 7, rows, k)
    if mixed:
        assert exact.call_args.args[1:3] == (12, 22)
    assert v.project_group.called == (rows == 16 and not mixed)
    assert v.project.call_count + v.project_group.call_count * 3 + exact.call_count == 3
    conv.reset_mock()
    d._finish_branch(14, 15, 16, 17, rows, v, conv_prefix=prefix)
    if post:
        v.conv_add_norm.assert_called_once_with(14, 11, 101 + taps * k * 4, 15, 17, 16, 13, rows, k, 1e-6, **kw)
        assert not (conv.called or add.called or norm.called)
    else:
        if registered:
            v.conv_add_norm.assert_not_called()
        assert conv.called == bool(group)
        if group:
            assert conv.call_args.args[:4] == (14, 11, 101 + taps * k * 4, 12)
            assert conv.call_args.kwargs['dyn_offset'] == d._conv_features // 2
        add.assert_called_once_with(15, 12 if group else 14, 16, rows * k, **kw)
        norm.assert_called_once_with(16, 17, 13, rows, k, 1e-6, **kw)


def test_draft_preparation_is_local_to_matching_projection_group(monkeypatch):
    from hipengine.runtime import muse_glimmer_dflash as draft

    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.runtime, d.backend = Mock(), 'hip_gfx1100'
    d._weights = {name: Mock() for name in ('q', 'k', 'v')}
    verifier = draft.UniformVerifier(Mock(), Mock(), 123, 16, 512, 128, project_group=Mock())
    fallback = Mock()
    monkeypatch.setattr(draft, 'launch_gguf_linear_exact_rows', fallback)
    for missing in ('k', 'q'):
        for name, weight in d._weights.items():
            weight.spec.uniform_t16 = name != missing
        d._linear_group(1, 16, 512, [('q', 2, 128), ('k', 3, 32), ('v', 4, 32)], verifier)
        assert verifier.prepare.call_count == (2 if missing == 'k' else 1)
        verifier.prepare.reset_mock()
    verifier.project_group.assert_not_called()
    assert [call.args[2] for call in verifier.project.call_args_list] == [2, 4, 3, 4]
    assert [call.args[2] for call in fallback.call_args_list] == [3, 2]


@pytest.mark.parametrize('rows,widths,paired,expected', [
    (16, (4096, 1024, 1024), False, 'group'), (16, (19968, 19968), True, 'product'),
    (15, (19968, 19968), True, 'single'), (17, (4096, 1024, 1024), False, 'single'),
    (16, (1024, 1024), True, 'group'), (16, (1040, 1040), True, 'product'),
    (16, (2048, 2048), False, 'group'), (16, (2048, 4096), True, 'group'),
])
def test_draft_full_tile_handoff(rows, widths, paired, expected):
    from hipengine.runtime import muse_glimmer_dflash as draft

    d = object.__new__(draft.MuseGlimmerDFlashDrafter)
    d.runtime, d._weights = Mock(), {}
    verifier = draft.UniformVerifier(Mock(), Mock(), 123, 32, 6656, 19968, project_group=Mock(),
                                     project_swiglu=Mock() if paired else None)
    items, segments = [], []
    for i, width in enumerate(widths):
        weight = d._weights[str(i)] = Mock()
        weight.spec.uniform_t16 = True
        weight.allocation.return_value.tensor.ptr = 21 + i
        items.append((str(i), 31 + i, width))
        segments.append((21 + i, 31 + i, width))
    result = d._linear_group(1, rows, 6656, items, verifier, swiglu_out=41 if len(items) == 2 else None)
    assert result == (41 if expected == 'product' else None)
    assert verifier.prepare.call_count == 1 and verifier.prepare.call_args.args == (1, 123, rows, 6656)
    assert verifier.project.call_count == (len(items) if expected == 'single' else 0)
    if expected == 'group':
        verifier.project_group.assert_called_once_with(123, segments, rows, 6656, runtime=d.runtime)
    else:
        verifier.project_group.assert_not_called()
    if expected == 'product':
        verifier.project_swiglu.assert_called_once_with(123, 21, 22, 41, rows, 6656, widths[0], runtime=d.runtime)
    elif paired:
        verifier.project_swiglu.assert_not_called()


@pytest.mark.parametrize('rows,count,enabled', [
    (1, 4, False), (15, 4, False), (16, 1, False), (16, 2, True),
    (16, 3, True), (16, 4, True), (16, 5, False), (17, 2, False), (32, 2, False),
])
def test_uniform_verifier_groups_full_tiles_only(rows, count, enabled):
    from hipengine.runtime.muse_glimmer import UniformVerifier

    s = object.__new__(Session)
    s._exact_multirow = True
    s.backend = 'hip_gfx1100'
    prep, project, group = Mock(), Mock(), Mock()
    s._int8_verify = UniformVerifier(prep, project, 123, 32, 256, 4096, group)
    items = []
    for i in range(count):
        w = Mock()
        w.spec.uniform_t16 = True
        w.allocation.return_value.tensor.ptr = 11 + i
        items.append((w, 21 + i, 16 << i))
    kw = {'stream': 42, 'runtime': Mock()}
    s._block_linears(7, 256, items, rows=rows, kw=kw)
    prep.assert_called_once_with(7, 123, rows, 256, **kw)
    if enabled:
        group.assert_called_once_with(123, [(11 + i, 21 + i, 16 << i) for i in range(count)], rows, 256, **kw)
        project.assert_not_called()
    else:
        group.assert_not_called()
        assert project.call_count == count


@pytest.mark.parametrize('rows,width,uniform,registered,fused', [
    (15, 19968, True, True, False), (16, 19968, True, True, True), (17, 19968, True, True, False),
    (16, 1008, True, True, False), (16, 1024, True, True, False), (16, 1040, True, True, True),
    (16, 2048, False, True, False), (16, 2048, True, False, False),
])
def test_verify_swiglu_owns_the_product_only_for_full_uniform_pairs(
    monkeypatch, rows, width, uniform, registered, fused,
):
    from hipengine.kernels.hip_gfx1100.attention import muse_glimmer_decode_attention as mod
    from hipengine.runtime.muse_glimmer import UniformVerifier

    monkeypatch.setattr(mod, 'muse_glimmer_add_rmsnorm_rmsnorm', Mock())

    s = object.__new__(Session)
    s.config = SimpleNamespace(n_embd=256, n_ff=width, post_norm_eps=1e-6, rms_eps=1e-5)
    s.normed, s.ff_gate, s.ff_up, s.ff_act = [SimpleNamespace(ptr=i) for i in range(1, 5)]
    s._exact_multirow = True
    s.backend, s._linear = 'hip_gfx1100', Mock()
    weights = {}
    for name, ptr in [('ffn_gate.weight', 21), ('ffn_up.weight', 22)]:
        w = weights[name] = Mock()
        w.allocation.return_value.tensor.ptr = ptr
        w.spec.uniform_t16 = name == 'ffn_gate.weight' or uniform
    s.loaded = SimpleNamespace(weight=weights.__getitem__)
    swiglu = Mock()
    v = s._int8_verify = UniformVerifier(Mock(), Mock(), 123, 32, 256, 19968, Mock(),
                                        project_swiglu=swiglu if registered else None)
    kw = dict(runtime=Mock(), stream=35)
    product = s._ffn_linears('', rows, kw, boundary=(5, 6, 7, 8, 9))
    v.prepare.assert_called_once_with(1, 123, rows, 256, **kw)
    assert product == (s.ff_act.ptr if fused else None)
    if fused:
        swiglu.assert_called_once_with(123, 21, 22, 4, 16, 256, width, **kw)
        v.project_group.assert_not_called()
        v.project.assert_not_called()
    else:
        swiglu.assert_not_called()
        assert v.project_group.call_count * 2 + v.project.call_count + s._linear.call_count == 2
    assert s._linear.called is not uniform


@pytest.mark.parametrize('rows,k,uniform,registered,fused', [
    (1, 256, True, True, True), (16, 19968, True, True, True), (17, 256, True, True, False),
    (7, 256, False, True, False), (16, 512, True, False, False), (3, 20224, True, True, False),
])
def test_silu_projects_only_when_down_can_consume_scratch(rows, k, uniform, registered, fused):
    from hipengine.runtime.muse_glimmer import UniformVerifier

    weight = Mock()
    weight.spec.uniform_t16 = uniform
    weight.allocation.return_value.tensor.ptr = 20
    act = Mock()
    v = UniformVerifier(Mock(), Mock(), 11, 16, 19968, 512, prepare_silu=act if registered else None)
    kw = dict(stream=52, runtime=Mock())
    assert v.silu_down(weight, 1, 2, 3, rows, k, 512, **kw) is fused
    v.prepare.assert_not_called()
    if fused:
        act.assert_called_once_with(1, 2, 11, rows, k, **kw)
        v.project.assert_called_once_with(11, 20, 3, rows, k, 512, **kw)
    else:
        act.assert_not_called()
        v.project.assert_not_called()


@pytest.mark.parametrize('k,rows,uniform,enabled,fused', [
    (6656, 16, [True, True, True, True], True, True), (7936, 15, [True, True], True, True),
    (8192, 17, [True], True, True), (8448, 16, [True, True], True, False),
    (256, 4, [True, False, True], True, False), (512, 16, [True, True], False, False),
])
def test_verify_residual_preserves_bf16_for_mixed_consumers(monkeypatch, k, rows, uniform, enabled, fused):
    from hipengine.kernels.hip_gfx1100.attention import muse_glimmer_decode_attention as mod
    from hipengine.runtime.muse_glimmer import UniformVerifier

    session = object.__new__(Session)
    session.backend = 'hip_gfx1100'
    session.config = SimpleNamespace(rms_eps=1e-5, post_norm_eps=1e-6)
    session._exact_multirow = True
    session._linear = Mock()
    norm, basic = Mock(), Mock()
    monkeypatch.setattr(mod, 'muse_glimmer_add_rmsnorm_rmsnorm', basic)
    v = session._int8_verify = UniformVerifier(Mock(), Mock(), 123, 32, 8448, 512, Mock(),
                                              prepare_norm=norm if enabled else None)
    kw = dict(stream=71, runtime=Mock())
    items = []
    for i, valid in enumerate(uniform):
        w = Mock()
        w.spec.uniform_t16 = valid
        w.allocation.return_value.tensor.ptr = 100 + i
        items.append((w, 21 + i, 64))
    boundary = (1, 2, 3, 4, 5)
    session._block_linears(7, k, items, rows=rows, kw=kw, boundary=boundary)
    if fused:
        norm.assert_called_once_with(*boundary, 123, rows, k, 1e-6, 1e-5, **kw)
        basic.assert_not_called()
        v.prepare.assert_not_called()
    else:
        norm.assert_not_called()
        basic.assert_called_once_with(*boundary, 7, rows=rows, hidden_size=k, post_eps=1e-6, pre_eps=1e-5, **kw)
        v.prepare.assert_called_once_with(7, 123, rows, k, **kw)
    assert session._linear.call_count == uniform.count(False)
    assert v.project.call_count + v.project_group.call_count * len(items) == sum(uniform)
    if v.project.called:
        assert all(c.args[0] == 123 and c.kwargs == kw for c in v.project.call_args_list)
    else:
        assert v.project_group.call_args.args[0] == 123 and v.project_group.call_args.kwargs == kw


@pytest.mark.parametrize('tokens,gate,scratch', [(16, 0, 12), (16, 1, 0), (16, 1, 13), (524288, 1, 12)])
def test_gated_int8_rejects_missing_or_invalid_workspace_before_launch(tokens, gate, scratch):
    from hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention import muse_glimmer_attention_int8

    with pytest.raises(ValueError):
        muse_glimmer_attention_int8(2, 3, 4, scratch, 5, n_q_heads=32, n_kv_heads=2,
                                    key_begin=0, key_end=tokens, split_keys=64, n_blocks=16,
                                    tokens=tokens, scale=128**-0.5, gate_ptr=gate)


@pytest.mark.parametrize('rows,uniform,registered,tree,fused', [
    (1, True, True, False, True), (15, True, True, False, True), (16, True, True, True, True),
    (17, False, True, True, False), (16, True, False, False, False), (8, True, None, True, False),
])
def test_verify_attention_only_skips_bf16_for_a_prepared_projection(
    monkeypatch, rows, uniform, registered, tree, fused,
):
    from hipengine.kernels.hip_gfx1100.attention import muse_glimmer_decode_attention as mod
    from hipengine.runtime.muse_glimmer import UniformVerifier

    session = object.__new__(Session)
    session.backend, session.runtime = 'hip_gfx1100', Mock()
    session.config = SimpleNamespace(n_heads=32, n_kv_heads=2, head_dim=128, qkv_dim=4096, n_embd=6656)
    session._attn_split_config = lambda: (64, 16)
    session._attn_partial_rows = session._DECODE_ATTN_BLOCKS * session._MAX_VERIFY_ROWS
    session._exact_multirow = True
    session.q_rot_f32, session.gate_bf16, session.attn_partials, session.attn_out, session.attn_proj = (
        SimpleNamespace(ptr=i) for i in range(1, 6)
    )
    session._linear = Mock()
    weight, basic, direct = Mock(), Mock(), Mock()
    weight.spec.uniform_t16 = uniform
    weight.allocation.return_value.tensor.ptr = 11
    monkeypatch.setattr(mod, 'muse_glimmer_decode_attention_shared', basic)
    attention_output = Mock() if tree else None
    v = UniformVerifier(Mock(), Mock(), 12, 32, 4096, 6656, prepare_attention=direct if registered else None,
                        project_attention=attention_output)
    session._int8_verify = v if registered is not None else None
    end, paths, stream = (8, 9, 10) if tree else (0, 0, 0)
    session._verify_attention(weight, 6, 7, rows, 4096, 2048, key_end_dev=end, paths_ptr=paths, stream=stream)
    kw = dict(stream=stream, runtime=session.runtime)
    (direct if fused else basic).assert_called_once_with(
        1, 6, 7, 12 if fused else 4, 3, n_q_heads=32, n_kv_heads=2, key_begin=0, key_end=4096,
        split_keys=64, n_blocks=16, tokens=rows, window=2048, scale=128**-0.5,
        gate_ptr=2, key_end_dev=end, paths_ptr=paths, **kw,
    )
    (basic if fused else direct).assert_not_called()
    v.prepare.assert_not_called()
    if fused:
        (attention_output or v.project).assert_called_once_with(12, 11, 5, rows, 4096, 6656, **kw)
        if attention_output is not None:
            v.project.assert_not_called()
        session._linear.assert_not_called()
    else:
        if attention_output is not None:
            attention_output.assert_not_called()
        v.project.assert_not_called()
        session._linear.assert_called_once_with(weight, 4, 5, rows, 4096, 6656, backend=session.backend, **kw)


@pytest.mark.parametrize('first_wide', [False, True])
def test_uniform_wide_products_use_t16_int8_without_mixing_readers(monkeypatch, first_wide):
    from hipengine.kernels.hip_gfx1100.quant import gguf_q4_k_uniform as kernel
    from hipengine.quant.gguf_q4_k_uniform import UNIFORM_WMMA
    from hipengine.runtime import muse_glimmer as module
    from hipengine.runtime.muse_glimmer_dflash import MuseGlimmerDFlashDrafter

    s = object.__new__(Session)
    s._closed, s._exact_multirow, s.backend, s.runtime = False, True, 'hip_gfx1100', Mock()
    s._scratch = Mock()
    s._scratch.alloc.return_value.ptr = 123
    s.config = SimpleNamespace(n_embd=256, qkv_dim=512, n_ff=2048, kv_dim=128, vocab_size=4096)
    compact, wide = Mock(), Mock()
    calls = {UNIFORM_WMMA: compact, 'gguf_q4_k_t16_v1': wide}
    actual = module.resolve
    monkeypatch.setattr(module, 'resolve', lambda **kw: calls[kw['quant']] if kw['layer'] == 'linear'
                        else actual(**kw))
    weights = []
    for ptr, quant in enumerate(calls, 11):
        w = Mock()
        w.spec.uniform_t16, w.spec.quant_key = True, quant
        w.allocation.return_value.tensor.ptr = ptr
        weights.append(w)
    if first_wide:
        weights.reverse()
    s.loaded = SimpleNamespace(compact_uniform=True, weights=dict(enumerate(weights)), weight=lambda _: weights[0])
    kw = dict(runtime=s.runtime, stream=7)
    with s.uniform_verification(kernel.RESIDENT_VARIANT):
        from dataclasses import replace

        v = s._int8_verify = replace(s._int8_verify, prepare=Mock(), prepare_silu=Mock(),
                                    project_swiglu=Mock(), project_group=Mock())
        assert v.project is compact
        assert v.project_attention is kernel.project_attention_bf16
        items = [(w, 21 + i, 2048) for i, w in enumerate(weights)]
        assert s._block_linears(7, 256, items, rows=16, kw=kw, swiglu_out=31) is None
        v.prepare.assert_called_once_with(7, 123, 16, 256, **kw)
        v.project_group.assert_not_called()
        v.project_swiglu.assert_not_called()
        for w, out, n in items:
            calls[w.spec.quant_key].assert_called_once_with(123, w.allocation('tiles').tensor.ptr,
                                                          out, 16, 256, n, **kw)
        large = weights[0 if first_wide else 1]
        # A prepared attention output can be a T16 outlier. Never stream
        # compact words through the wrong weight reader.
        v.linear(large, 123, 5, 16, 256, 2048, prepared=True, attention_output=True, **kw)
        wide.assert_called_with(123, 12, 5, 16, 256, 2048, **kw)
        assert v.silu_down(large, 1, 2, 3, 16, 2048, 256, **kw)
        wide.assert_called_with(123, 12, 3, 16, 2048, 256, **kw)
        d = object.__new__(MuseGlimmerDFlashDrafter)
        d.runtime, d._weights = s.runtime, {'fc.weight': large, 'gate': weights[0], 'up': weights[1]}
        v.prepare.reset_mock()
        assert d._linear_group(1, 16, 256, [('gate', 4, 2048), ('up', 5, 2048)], v, swiglu_out=6) is None
        v.project_group.assert_not_called()
        v.project_swiglu.assert_not_called()
        v.prepare.assert_called_once()
        for i, w in enumerate(weights):
            calls[w.spec.quant_key].assert_called_with(123, w.allocation('tiles').tensor.ptr, 4 + i,
                                                       16, 256, 2048, stream=0, runtime=s.runtime)
        d._inj_feat, d._inj_hidden = SimpleNamespace(ptr=1), SimpleNamespace(ptr=2)
        d._inj_normed = SimpleNamespace(ptr=4, nbytes=32768)
        d._inject_features(4, 3328, 256, v)
        wide.assert_called_with(4, 12, 2, 4, 3328, 256, stream=0, runtime=s.runtime)


def test_uniform_verifier_uses_existing_tiles_and_prepares_once_per_group(monkeypatch):
    from hipengine.runtime import muse_glimmer as module
    from hipengine.loading.muse_glimmer_gguf import MuseGlimmerWeightSpec

    session = object.__new__(Session)
    session.backend = 'hip_gfx1100'
    session.runtime = Mock()
    session._exact_multirow = True
    prep, project, cast, exact = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(module, 'launch_gguf_linear_exact_rows', exact)
    monkeypatch.setattr('hipengine.kernels.hip_gfx1100.convert.cast.f32_to_bf16', cast)
    group = Mock()
    session._int8_verify = module.UniformVerifier(prep, project, 123, 32, 256, 16, group)
    def weight(uniform, ptr):
        return SimpleNamespace(spec=MuseGlimmerWeightSpec('gguf_q4_k_t16_v1', 'gguf_q4_k_t16_v1', uniform),
                               allocation=lambda name: SimpleNamespace(tensor=SimpleNamespace(ptr=ptr)))
    items = [(weight(True, 11), 21, 16), (weight(False, 12), 22, 16), (weight(True, 13), 23, 16)]
    for _ in range(2):
        session._block_linears(7, 256, items, rows=16, kw={'stream': 42, 'runtime': session.runtime})
    group.assert_not_called()
    assert prep.call_count == 2  # Same scratch address, new activations in the next group.
    assert [c.args[1] for c in project.call_args_list] == [11, 13, 11, 13]
    assert all(c.kwargs['stream'] == 42 for c in project.call_args_list)
    cast.assert_not_called()
    assert [c.args[2] for c in project.call_args_list] == [21, 23, 21, 23]
    assert exact.call_count == 2 and exact.call_args.args[0] is items[1][0]


def _session(monkeypatch, *, override=None, policy='pm4_min32'):
    if override is None:
        monkeypatch.delenv('HIPENGINE_SUBMISSION_TRANSPORT', raising=False)
    else:
        monkeypatch.setenv('HIPENGINE_SUBMISSION_TRANSPORT', override)
    s = object.__new__(Session)
    s.backend = 'hip_gfx1151'
    s.runtime = Mock()
    s.runtime.graph_instantiate.return_value = 19
    s._length = 1024
    s._graph_stream = 1
    s._attn_split_cfg = (64, 16)
    s._configure_decode_graph(policy)
    return s


@pytest.mark.parametrize('length,steps,native', [
    (50, 31, False), (50, 32, True), (50, 127, True),
    (2018, 80, False), (2017, 80, True), (2048, 32, False),
])
def test_budget_ends_at_split_change(monkeypatch, length, steps, native):
    s = _session(monkeypatch)
    s._length = length
    assert s._want_native(steps) is native
    s._attn_split_cfg = (64, 64)  # full mode stays sticky across shorter prompts
    assert s._want_native(steps) is (steps >= 32)


@pytest.mark.parametrize('override,expected', [(None, 'pm4'), ('hipgraph', 'hipgraph'), ('aql', 'aql')])
def test_fast_plan_preserves_ordinary_replay_and_tree_selection(monkeypatch, override, expected):
    session = _session(monkeypatch, override=override, policy='pm4_min32_tree16')
    assert session._transport == session._tree_transport == expected
    assert session._auto_native == session._auto_tree == (override is None)
    assert session._want_native(32) == (expected != 'hipgraph')
    assert session._want_native(31) == (override == 'aql')


def test_upgrade_keeps_capture_and_queue_until_session_close(monkeypatch):
    s = _session(monkeypatch)
    context = Mock()
    native = SimpleNamespace(name='pm4', close=Mock())
    context.instantiate.return_value = native
    factory = Mock(return_value=context)
    monkeypatch.setattr(transport, 'create_graph_submission_context', factory)
    s._bind_decode_graph(17, 8)
    hip = s._graph_exec
    assert hip.name == 'hipgraph' and not factory.called and not s.runtime.graph_destroy.called
    assert s._ensure_decode_graph(10) is hip
    assert s._ensure_decode_graph(33) is native
    assert hip.closed and s._ensure_decode_graph(1) is native
    s.runtime.graph_destroy.assert_called_once_with(17)
    s._length = 2049
    s._cross_attn_split_threshold()
    native.close.assert_called_once()
    assert not context.close.called and not s._graph_exec
    s._bind_decode_graph(27, 64)
    assert context.instantiate.call_count == 2 and factory.call_count == 1
    assert s._graph_exec is native


def test_hip_instantiate_failure_releases_capture_and_records_eager_fallback(monkeypatch):
    s = _session(monkeypatch)
    s.runtime.graph_instantiate.side_effect = RuntimeError('capture not supported')
    s._bind_decode_graph(17, 8)
    assert s._graph_failed and s._graph_fallback == 'capture not supported'
    assert not s._pending_graph and s._ensure_decode_graph(33) is None
    s.runtime.graph_destroy.assert_called_once_with(17)


def _tree_session(monkeypatch, override=None):
    s = _session(monkeypatch, override=override, policy='hipgraph')
    s.backend = 'hip_gfx1100'
    s._configure_decode_graph('pm4_tree16')
    s._int8_verify = Mock()
    s._closed = s._exact_multirow = False
    s._images = None
    s.max_context = 4096
    s.prefill_chunk = 1024
    s.config = SimpleNamespace(n_embd=256)
    s._vg_stream = 3
    s._vg_tap_buf = object()
    s._vg_tap_layers = (0,)
    s._ensure_vg_inputs = s._vg_stage_inputs = s._verify_graph_body = Mock()
    s.runtime.stream_end_capture.return_value = 31
    return s


@pytest.mark.parametrize('override,integer,tree,rows,expected', [
    ('pm4', True, True, 16, 'pm4'), ('aql', True, True, 16, 'aql'),
    ('hipgraph', True, True, 16, 'hipgraph'), ('pm4', False, True, 16, 'hipgraph'),
    ('pm4', True, False, 16, 'hipgraph'), ('pm4', True, True, 15, 'hipgraph'),
    ('pm4', True, True, 17, 'hipgraph'), ('pm4', True, True, 8, 'hipgraph'),
])
def test_fast_transport_only_binds_full_integer_trees(monkeypatch, override, integer, tree, rows, expected):
    s = _tree_session(monkeypatch, override)
    if not integer:
        s._int8_verify = None
    ctx = Mock()
    ctx.instantiate.return_value = SimpleNamespace(name=expected)
    factory = Mock(return_value=ctx)
    monkeypatch.setattr(transport, 'create_graph_submission_context', factory)
    graph = s._ensure_verify_graph(rows, (0,), tree=tree)
    assert s._transport == 'hipgraph' and graph.name == expected
    assert factory.called == (expected != 'hipgraph')
    if factory.called:
        request, selected = ctx.instantiate.call_args.args
        assert (request.graph, request.capture_stream, selected) == (31, 3, expected)
    assert s._ensure_verify_graph(rows, (0,), tree=tree) is graph
    s.runtime.graph_destroy.assert_called_once_with(31)


def test_tree_upgrade_keeps_cold_hip_and_owns_one_queue_through_recapture(monkeypatch):
    s = _tree_session(monkeypatch)
    factory = Mock()
    first, second = Mock(), Mock()
    factory.return_value.instantiate.side_effect = [first, second]
    monkeypatch.setattr(transport, 'create_graph_submission_context', factory)
    tree = s._ensure_verify_graph(16, (0,), tree=True)
    assert tree.name == 'hipgraph' and not factory.called
    for launches in (1, 255):
        tree.launches = launches
        assert s._ensure_verify_graph(16, (0,), tree=True) is tree
        assert not factory.called and not s.runtime.graph_destroy.called
    tree.launches = 256
    s.runtime.stream_end_capture.return_value = 32
    chain = s._ensure_verify_graph(16, (0,))
    assert chain.name == 'hipgraph' and not factory.called
    s.runtime.graph_destroy.assert_called_once_with(32)
    assert s._ensure_verify_graph(16, (0,), tree=True) is first
    assert tree.closed and not chain.closed and s.runtime.graph_destroy.call_args.args == (31,)
    assert s.runtime.stream_end_capture.call_count == 2
    s._length = 2049
    s._cross_attn_split_threshold()
    assert chain.closed and not s._verify_graph_exec
    first.close.assert_called_once()
    factory.return_value.close.assert_not_called()
    s.runtime.stream_end_capture.return_value = 33
    assert s._ensure_verify_graph(16, (0,), tree=True) is second
    factory.assert_called_once()
    assert factory.return_value.instantiate.call_count == 2


def test_cold_tree_releases_unspent_capture_on_mode_change(monkeypatch):
    s = _tree_session(monkeypatch)
    graph = s._ensure_verify_graph(16, (0,), tree=True)
    s._length = 2049
    s._cross_attn_split_threshold()
    s.runtime.graph_destroy.assert_called_once_with(31)
    assert graph.closed and not s._verify_graph_exec and s._graph_context is None


@pytest.mark.parametrize('explicit', [False, True])
def test_tree_inspection_fallback_is_recorded_only_for_automatic_selection(monkeypatch, explicit):
    s = _tree_session(monkeypatch, 'pm4' if explicit else None)
    ctx = Mock()
    ctx.instantiate.side_effect = Pm4InspectionError('private scratch')
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=ctx))
    if explicit:
        with pytest.raises(Pm4InspectionError, match='private scratch'):
            s._ensure_verify_graph(16, (0,), tree=True)
        assert not s._verify_graph_exec and not s.runtime.graph_instantiate.called
        assert s.can_verify_tree((0,), 16)  # no silent chain on the next request
    else:
        graph = s._ensure_verify_graph(16, (0,), tree=True)
        graph.launches = 300
        for _ in range(2):
            assert s._ensure_verify_graph(16, (0,), tree=True) is graph
        assert not graph.closed
        assert s.verify_graph_stats(s.verify_launches)['fallback'] == 'private scratch'
    ctx.instantiate.assert_called_once()
    s.runtime.graph_destroy.assert_called_once_with(31)


def test_automatic_cold_capture_failure_disables_tree_with_reason(monkeypatch):
    s = _tree_session(monkeypatch)
    s.runtime.graph_instantiate.side_effect = RuntimeError('capture unavailable')
    assert s._ensure_verify_graph(16, (0,), tree=True) is None
    assert not s.can_verify_tree((0,), 16) and not s._pending_tree
    assert s.verify_graph_stats(s.verify_launches)['fallback'] == 'capture unavailable'
    s.runtime.graph_destroy.assert_called_once_with(31)


def test_failed_upgrade_releases_new_child_and_poisons_retirement(monkeypatch):
    s = _tree_session(monkeypatch)
    ctx = Mock()
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=ctx))
    cold = s._ensure_verify_graph(16, (0,), tree=True)
    cold.launches = 256
    s.runtime.graph_exec_destroy.side_effect = RuntimeError('retirement failed')
    with pytest.raises(RuntimeError, match='retirement failed'):
        s._ensure_verify_graph(16, (0,), tree=True)
    ctx.instantiate.return_value.close.assert_called_once()
    s.runtime.graph_destroy.assert_called_once_with(31)
    assert not s._pending_tree and list(s._verify_graph_exec.values()) == [cold]
    with pytest.raises(RuntimeError, match='close'):
        s.reset()


def test_tree_retirement_failure_prevents_reuse_after_mode_change(monkeypatch):
    s = _tree_session(monkeypatch, 'pm4')
    ctx = Mock()
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=ctx))
    graph = s._ensure_verify_graph(16, (0,), tree=True)
    graph.close.side_effect = RuntimeError('retirement failed')
    s._length = 2049
    with pytest.raises(RuntimeError, match='retirement failed'):
        s._cross_attn_split_threshold()
    ctx.close.assert_not_called()
    assert list(s._verify_graph_exec.values()) == [graph] and s._attn_split_cfg == (64, 16)
    with pytest.raises(RuntimeError, match='close'):
        s.reset()


def test_failed_native_tree_launch_never_retries_or_advances_counters(monkeypatch):
    from hipengine.speculative.dflash2_tree import proposal_tree

    s = _tree_session(monkeypatch, 'pm4')
    s.config = SimpleNamespace(n_layers=1, n_embd=128, vocab_size=256, kv_dim=128)
    s._tree_cache = SimpleNamespace(ptr=1)
    s._vg_paths_host = np.zeros(16 * 17, np.int32)
    ctx = Mock()
    graph = ctx.instantiate.return_value
    graph.launch.side_effect = RuntimeError('submission not retired')
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=ctx))
    tree = proposal_tree(np.arange(16)[None, :], np.zeros((1, 16, 16)), anchor=99,
                         position=s.length, budget=15)
    with pytest.raises(RuntimeError, match='not retired'):
        s.verify_tree_greedy(tree, (0,), SimpleNamespace(nbytes=4096, ptr=3))
    graph.launch.assert_called_once_with(3)
    s.runtime.graph_launch.assert_not_called()
    assert not any(s.verify_launches.values()) and s.length == 1024
    with pytest.raises(RuntimeError, match='close'):
        s.reset()


def test_unknown_transport_is_not_a_policy(monkeypatch):
    with pytest.raises(transport.MissingSubmissionTransportError):
        _session(monkeypatch, override='auto')


def test_failed_launch_never_retries_or_publishes_state(monkeypatch):
    s = _session(monkeypatch)
    s._closed = False
    s._g_staging = object()
    s._g_staging_host = np.zeros(3, dtype=np.int64)
    monkeypatch.setattr('hipengine.runtime.muse_glimmer.copy_host_array_to_device', Mock())
    graph = SimpleNamespace(launch=Mock(side_effect=RuntimeError('queue failure')))
    with pytest.raises(RuntimeError, match='queue failure'):
        s._decode_step_graph(graph, 33)
    with pytest.raises(RuntimeError, match='close'):
        s.reset()
    graph.launch.assert_called_once()
    assert not any(s.decode_launches.values()) and s._length == 1024
    assert not s.runtime.graph_launch.called


def test_verify_inputs_share_one_upload_and_stable_offsets(monkeypatch):
    from hipengine.runtime import muse_glimmer as runtime

    s = _session(monkeypatch)
    monkeypatch.setattr(runtime, 'malloc', lambda size, **kw: runtime.DeviceBuffer(4096, size))
    upload = Mock()
    monkeypatch.setattr(runtime, 'copy_host_array_to_device', upload)
    s._ensure_vg_inputs()
    paths = np.array([[1, 0, 0], [2, 0, 1]], dtype=np.int32)
    s._vg_paths_host[:paths.size] = paths.ravel()
    s._vg_stage_inputs(np.array([7, 9]), 51, 2, (51, 52))
    upload.assert_called_once()
    buf, host = upload.call_args.args
    assert buf.ptr == 4096 and host[0] == 53
    for ptr, expected in ((s._vg_ids_ptr, [7, 9]), (s._vg_positions_ptr, [51, 52])):
        offset = (ptr - buf.ptr) // 8
        np.testing.assert_array_equal(host[offset:offset + 2], expected)
    start = (s._vg_paths_ptr - buf.ptr) // 4
    np.testing.assert_array_equal(host.view(np.int32)[start:start + paths.size], paths.ravel())
    s._ensure_vg_inputs()
    assert s._vg_inputs is buf


@pytest.mark.parametrize('failure', ['launch', 'compact'])
def test_failed_tree_never_publishes_or_reuses_rows(monkeypatch, failure):
    from hipengine.speculative.dflash2_tree import proposal_tree

    s = _session(monkeypatch)
    s._closed = False
    s._images = None
    s.max_context = 2048
    s.prefill_chunk = 16
    s.config = SimpleNamespace(n_layers=1, n_embd=128, vocab_size=100, kv_dim=128)
    s._vg_inputs = s._tree_cache = SimpleNamespace(ptr=1)
    s._vg_paths_host = np.zeros(12, dtype=np.int32)
    s._vg_paths_ptr = 1
    s._kv = [(None, None)]
    s._vg_stream = 2
    s._ensure_verify_graph = Mock(return_value=1)
    s._record_history = Mock()
    s._verify_with_taps_graph = Mock(return_value=([2, 3, 4], None))
    if failure == 'launch':
        s._verify_with_taps_graph.side_effect = RuntimeError('submission failed')
    monkeypatch.setattr('hipengine.runtime.muse_glimmer.copy_host_array_to_device', Mock())
    compact = Mock(side_effect=RuntimeError('submission failed'))
    monkeypatch.setattr('hipengine.kernels.hip_gfx1100.attention.muse_glimmer_decode_attention.'
                        'muse_glimmer_compact_path', compact)
    tree = proposal_tree(np.array([[1, 2]]), np.zeros((1, 2, 2)), anchor=0, position=1024, budget=2)
    with pytest.raises(RuntimeError, match='submission failed'):
        s.verify_tree_greedy(tree, (0,), SimpleNamespace(nbytes=768, ptr=1))
    assert compact.called == (failure == 'compact')
    s._record_history.assert_not_called()
    assert s.length == 1024
    with pytest.raises(RuntimeError, match='close'):
        s.reset()


def test_skip_native_and_drop_pending_graph_on_mode_change(monkeypatch):
    s = _session(monkeypatch)
    s._bind_decode_graph(17, 4)
    s._length = 2049
    s._cross_attn_split_threshold()
    s.runtime.graph_exec_destroy.assert_called_once_with(19)
    s.runtime.graph_destroy.assert_called_once_with(17)
    assert not s._graph_exec and not s._pending_graph


@pytest.mark.parametrize('policy,override', [
    ('hipgraph', None), ('hipgraph', 'pm4'), ('pm4_min32', 'hipgraph'),
])
def test_strict_and_rollback_keep_hip(monkeypatch, policy, override):
    s = _session(monkeypatch, policy=policy, override=override)
    s._bind_decode_graph(17, 4096)
    assert s._graph_exec.name == 'hipgraph' and not s._pending_graph
    s.runtime.graph_destroy.assert_called_once_with(17)


def test_failed_upgrade_keeps_working_hip_submission_without_retry(monkeypatch):
    s = _session(monkeypatch)
    s._bind_decode_graph(17, 4)
    original = s._graph_exec
    context = Mock()
    context.instantiate.side_effect = Pm4InspectionError('scratch required')
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=context))
    for budget in (32, 80):
        assert s._ensure_decode_graph(budget) is original
    assert not original.closed and not s._pending_graph
    assert s.decode_graph_stats(s.decode_launches)['fallback'] == 'scratch required'
    context.instantiate.assert_called_once()
    s.runtime.graph_destroy.assert_called_once_with(17)
    s.runtime.graph_instantiate.assert_called_once_with(17)
    s._release_decode_graph()
    assert original.closed
    s.runtime.graph_exec_destroy.assert_called_once_with(19)


@pytest.mark.parametrize('explicit', [False, True])
def test_only_implicit_native_can_fall_back_before_launch(monkeypatch, explicit):
    s = _session(monkeypatch, override='pm4' if explicit else None)
    context = Mock()
    context.instantiate.side_effect = Pm4InspectionError('scratch required')
    monkeypatch.setattr(transport, 'create_graph_submission_context', Mock(return_value=context))
    if explicit:
        with pytest.raises(Pm4InspectionError, match='scratch'):
            s._bind_decode_graph(17, 1)
        assert not s.runtime.graph_instantiate.called
    else:
        s._bind_decode_graph(17, 100)
        assert s._graph_exec.name == 'hipgraph' and 'scratch' in s._graph_fallback
        assert not s._pending_graph
    s.runtime.graph_destroy.assert_called_once_with(17)
