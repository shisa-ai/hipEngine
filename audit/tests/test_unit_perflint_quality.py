"""Public quality probes are analysis-only, and restore owner methods on failure."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from audit.hipaudit.perflint.quality import PublicQualityCapture, read_logits


def owner_fixture():
    session = NS(position=2, _resident_slot_index=0)
    row = NS(request_id=7, prompt_ids=(1, 2), row_index=0,
             lease=NS(session=session), kv_allocation=NS(request_id=7),
             slot=NS(request_id=7, session=session, generated_ids=[3], prev_token=3,
                     seq_position=2, native_compact_prefill=False))
    class Owner:
        _rows = {7: row}
        _last_execution_manifest = {"mode": "native_c1_eager"}
        def prefill_batch(self, work, **kwargs): pass
        def _step_native_rows(self, rows, **kwargs):
            session.position += 1
            row.slot.seq_position += 1
            row.slot.generated_ids.append(4)
            row.slot.prev_token = 4
        def _row(self, request): return self._rows[request]
    return Owner(), row


@pytest.mark.parametrize('fail', [False, True])
def test_commit_boundary_records_actual_calls_and_restores(fail):
    owner, row = owner_fixture()
    def commit(request_id):
        if fail:
            raise RuntimeError('commit failed')
        return request_id
    owner.note_execution_commit = commit
    capture = PublicQualityCapture(owner)
    with capture:
        if fail:
            with pytest.raises(RuntimeError, match='commit failed'):
                owner.note_execution_commit(row.request_id)
        else:
            assert owner.note_execution_commit(row.request_id) == row.request_id
    assert owner.note_execution_commit is commit
    assert capture.commit_events == [{'request_id': row.request_id, 'ordinal': 0,
        'status': 'raised' if fail else 'returned',
        'observation_point': 'note_execution_commit',
        **({'exception_type': 'RuntimeError'} if fail else {})}]


def test_decode_arguments_observe_layer_call_and_restore():
    from audit.hipaudit.perflint.quality import capture_prefill_arguments
    class Runner:
        def _run_full_attention_attn_only(self, layer, hidden, output, scratch, **kwargs):
            return 'executed'
    runner = Runner()
    with capture_prefill_arguments(runner, phase='decode', read=lambda x: x) as records:
        scratch = NS(decode_spans=None, key_cache=NS(ptr=123, nbytes=256), value_cache=NS(ptr=456, nbytes=256))
        assert runner._run_full_attention_attn_only(3, 1, 2, scratch, position=17) == 'executed'
    assert records[0]['layer_id'] == 3
    assert records[0]['position'] == 17
    assert records[0]['paged_max_context_len'] is None
    assert records[0]['cache_views'] == {'key_cache': {'ptr': 123, 'nbytes': 256},
                                         'value_cache': {'ptr': 456, 'nbytes': 256}}
    assert records[0]['spans']['observation_point'] == 'before_full_attention_decode_layer'
    assert not vars(runner)


def test_prefill_arguments_record_explicit_paged_context():
    from audit.hipaudit.perflint.quality import capture_prefill_arguments
    runner = NS(_run_full_attention_prefill_layer_aotriton=lambda *a, **kw: None)
    with capture_prefill_arguments(runner, read=lambda x: x) as records:
        runner._run_full_attention_prefill_layer_aotriton(
            3, 1, 2, NS(prefill_spans=None), paged_max_context_len=19)
    assert records[0]['paged_max_context_len'] == 19


def test_prefill_arguments_capture_write_spans_separately(monkeypatch):
    from audit.hipaudit.perflint.quality import capture_prefill_arguments
    from audit.hipaudit.perflint import device_controls
    monkeypatch.setattr(device_controls, 'capture_spans',
                        lambda spans, **kw: {'source': spans})
    runner = NS(_run_full_attention_prefill_layer_aotriton=lambda *a, **kw: None)
    scratch = NS(prefill_spans='attention', append_spans='write')
    with capture_prefill_arguments(runner, read=lambda x: x) as records:
        runner._run_full_attention_prefill_layer_aotriton(3, 1, 2, scratch)
    assert records[0]['spans']['source'] == 'attention'
    assert records[0]['append_spans']['source'] == 'write'
    assert records[0]['append_spans']['observation_point'] == 'before_full_attention_prefill_layer'


def test_decode_arguments_use_layer_specific_spans(monkeypatch):
    from audit.hipaudit.perflint.quality import capture_prefill_arguments
    from audit.hipaudit.perflint import device_controls
    seen = []
    monkeypatch.setattr(device_controls, 'capture_spans', lambda spans, **kw: seen.append(spans) or {})
    runner = NS(_run_full_attention_attn_only=lambda *a, **kw: None)
    scratch = NS(decode_spans='shared', decode_spans_for_layer=lambda layer: ('layer', layer))
    with capture_prefill_arguments(runner, phase='decode', read=lambda x: x):
        runner._run_full_attention_attn_only(7, 1, 2, scratch, position=17)
    assert seen == [('layer', 7)]


def test_sampling_capture_does_not_infer_draws_from_steps():
    from audit.hipaudit.perflint.quality import capture_sampling_state
    row = NS()
    assert all(v is None for v in capture_sampling_state(row).values())
    row.native_greedy, row.native_sampled, row.native_sampler = True, False, False
    result = capture_sampling_state(row)
    assert result['native_greedy'] is True
    assert result['native_sampled'] is False
    assert result['native_sampler'] is False
    assert result['rng_draw_count'] is None
    row.sampling_state = NS(request_id=7, row_index=0, seed=42, step_index=3, rng_draw_count=0)
    result = capture_sampling_state(row)
    assert result['step_index'] == 3 and result['rng_draw_count'] == 0
    row.sampling_state.rng_draw_count = None
    assert capture_sampling_state(row)['rng_draw_count'] is None


def test_allocation_coordinates_are_observed_without_defaults():
    owner, row = owner_fixture()
    capture = PublicQualityCapture(owner, probe=lambda *args: (np.array([1., 2.]), {}))
    capture._record(owner, row, 'prefill', 2)
    assert capture.rows[-1]['kv_allocation']['block_ids'] is None
    assert capture.rows[-1]['kv_allocation']['chunk_start_block_id'] is None
    row.kv_allocation = NS(request_id=7, block_ids=[12, 13], chunk_start_block_id=8,
                           pool_page_capacity=32)
    capture._record(owner, row, 'prefill', 2)
    row.kv_allocation.block_ids.append(14)
    assert capture.rows[-1]['kv_allocation'] == {'request_id': 7, 'block_ids': [12, 13],
        'chunk_start_block_id': 8, 'pool_page_capacity': 32}


def test_probe_uses_copied_logits_without_shared_buffer_read(monkeypatch):
    from audit.hipaudit.perflint import quality
    from hipengine.runtime import qwen35_gguf_runner as runtime
    session = NS(runner=NS(vocab_size=2, fp16_recurrent_state=True),
                 scratch=NS(), runtime=None, device_kv_layout_audit=lambda: {})
    row = NS(slot=NS(session=session))
    monkeypatch.setattr(runtime, '_gguf_device_kv_contiguous_base_row', lambda s: None)
    monkeypatch.setattr(quality, 'read_logits', lambda *a: pytest.fail('shared buffer read'))
    supplied = np.array([1., 2.], dtype=np.float32)
    logits, state = quality.probe_row(None, row, 'prefill', 1, logits=supplied)
    supplied[0] = 99
    assert logits.tolist() == [1., 2.]
    assert state['logits_finite']
    with pytest.raises(ValueError, match='vocabulary'):
        quality.probe_row(None, row, 'prefill', 1, logits=np.zeros((1, 2)))


def test_dirty_packed_state_does_not_read_stale_session_checkpoint():
    from audit.hipaudit.perflint.quality import probe_row
    session = NS(runner=NS(vocab_size=2), device_kv_layout_audit=lambda: {})
    row = NS(slot=NS(session=session, packed_decode_owner=NS(_packed_decode_state_dirty=True)))
    logits, state = probe_row(None, row, 'decode', 1, logits=np.array([1., 2.]))
    assert logits.tolist() == [1., 2.]
    assert state['checkpoint'] is None
    assert state['state_finite'] is None and state['kv_finite'] is None
    assert state['state_observation']['status'] == 'unavailable'
    assert 'packed' in state['state_observation']['reason']


def test_packed_prefill_matches_session_identity_and_reports_missing():
    owner, first = owner_fixture()
    _, second = owner_fixture()
    second.request_id = 8
    capture = PublicQualityCapture(owner, probe=lambda *args, logits: (logits, {}))
    outputs = [{'readback': [(second.slot.session, np.array([8., 1.])),
                             (first.slot.session, np.array([7., 1.]))]}]
    capture._record_packed_prefill(owner, [first, second], [2, 3], outputs)
    assert [r['request_id'] for r in capture.rows] == [7, 8]
    assert [a.tolist() for a in capture.logits] == [[7., 1.], [8., 1.]]
    assert all('prefill_layer_arguments' not in r for r in capture.rows)
    capture._record_packed_prefill(owner, [first], [2], outputs)
    assert len(capture.rows) == 2
    _, missing = owner_fixture()
    missing.request_id = 9
    capture._record_packed_prefill(owner, [missing], [2], outputs)
    assert capture.unavailable == ['request 9: packed prefill logits mapping unavailable']


def test_packed_decode_requires_unique_session_readback():
    owner, row = owner_fixture()
    capture = PublicQualityCapture(owner, probe=lambda *args, logits: (logits, {}))
    output = {'readback': [(row.slot.session, np.array([7., 1.]))]}
    capture._record_packed_decode(owner, [row], [2], [output])
    assert capture.rows[-1]['logits_observation_point'] == 'step_batch_native_return'
    assert capture.logits[-1].tolist() == [7., 1.]
    capture._record_packed_decode(owner, [row], [2], [output, output])
    capture._record_packed_decode(owner, [row], [2], [])
    assert len(capture.rows) == 1
    assert len(capture.unavailable) == 2


def test_missing_physical_slot_is_not_invented_as_zero():
    owner, row = owner_fixture()
    del row.slot.session._resident_slot_index
    capture = PublicQualityCapture(owner, probe=lambda *args: (np.array([1., 2.]), {}))
    capture._record(owner, row, 'prefill', 2)
    assert capture.rows[0]['physical_slot'] is None
    row.slot.session._resident_slot_index = 0
    capture._record(owner, row, 'prefill', 2)
    assert capture.rows[1]['physical_slot'] is None
    assert capture.rows[1]['resident_storage_slot'] == 0
    owner._last_execution_manifest = {'physical_group': {
        'request_ids': [row.request_id], 'global_slot_indices': [3]}}
    capture._record(owner, row, 'decode', 2)
    assert capture.rows[-1]['physical_slot'] == 3
    assert capture.rows[-1]['resident_storage_slot'] == 0


def test_decode_slot_uses_request_mapping_not_row_order():
    owner, row = owner_fixture()
    del row.slot.session._resident_slot_index
    owner._last_execution_manifest = {'physical_group': {
        'request_ids': [99, row.request_id], 'global_slot_indices': [2, 5]}}
    capture = PublicQualityCapture(owner, probe=lambda *args: (np.array([1., 2.]), {}))
    capture._record(owner, row, 'decode', 2)
    assert capture.rows[-1]['physical_slot'] == 5
    capture._record(owner, row, 'prefill', 2)
    assert capture.rows[-1]['physical_slot'] is None
    owner._last_execution_manifest['physical_group']['request_ids'] = [99, 99]
    capture._record(owner, row, 'decode', 2)
    assert capture.rows[-1]['physical_slot'] is None


def test_execution_state_preserves_absent_empty_and_actual_owners():
    from audit.hipaudit.perflint.quality import capture_execution_state
    owner = NS()
    assert capture_execution_state(owner)['fields']['committed_request_ids'] is None
    owner._execution_committed_request_ids = set()
    owner._execution_stepped_request_ids = {9, 7}
    owner._execution_completed_prefill_request_ids = {7}
    owner._execution_mutation_window = 'unknown'
    state = capture_execution_state(owner)
    assert state['fields']['committed_request_ids'] == []
    assert state['fields']['stepped_request_ids'] == [7, 9]
    assert state['fields']['completed_prefill_request_ids'] == [7]
    assert not state['complete_transaction_contract']
    owner._execution_stepped_request_ids.add(10)
    assert state['fields']['stepped_request_ids'] == [7, 9]


def test_scheduler_events_are_recorded_after_append_and_hook_restored():
    owner, _ = owner_fixture()
    events = (NS(request_id=7, token_id=3, finished=True, completed=object()),)
    class Scheduler:
        def record_generated_events(self, tokens):
            return events
    scheduler = Scheduler()
    with PublicQualityCapture(owner, scheduler=scheduler) as capture:
        assert scheduler.record_generated_events(()) is events
    assert 'record_generated_events' not in vars(scheduler)
    assert capture.scheduler_events == [dict(request_id=7, token_id=3, finished=True, request_completed=True)]


def test_append_probe_observes_real_scheduler_publication():
    from hipengine.generation.batch_scheduler import ResidentBatchScheduler, GeneratedToken
    owner, _ = owner_fixture()
    scheduler = ResidentBatchScheduler(capacity=1, context_bucket_size=4)
    request_id = scheduler.submit([10, 11], max_new_tokens=2)
    scheduler.admit_pending()
    scheduler.next_prefill_work(chunk_size=8)
    with PublicQualityCapture(owner, scheduler=scheduler) as capture:
        first = scheduler.record_generated_events([GeneratedToken(request_id, 55)])
        last = scheduler.record_generated_events([GeneratedToken(request_id, 56)])
    assert first[0].completed is None
    assert last[0].completed is not None
    assert [r['request_completed'] for r in capture.scheduler_appends] == [False, True]
    assert [r['ordinal'] for r in capture.scheduler_appends] == [0, 1]
    assert all(r['status'] == 'returned' for r in capture.scheduler_appends)
    assert '_append_generated_token_with_stream_chunk' not in vars(scheduler)


def test_scheduler_append_observations_preserve_partial_failure():
    owner, _ = owner_fixture()
    class Scheduler:
        def _append_generated_token_with_stream_chunk(self, token, **kwargs):
            if token.token_id == 4:
                raise RuntimeError('append failed')
            return None, 'chunk'
        def record_generated_events(self, tokens):
            for token in tokens:
                self._append_generated_token_with_stream_chunk(token)
            return ()
    scheduler = Scheduler()
    tokens = [NS(request_id=7, token_id=i, finished=False) for i in (3, 4)]
    with PublicQualityCapture(owner, scheduler=scheduler) as capture:
        with pytest.raises(RuntimeError, match='append failed'):
            scheduler.record_generated_events(tokens)
    assert [event['status'] for event in capture.scheduler_appends] == ['returned', 'raised']
    assert [event['token_id'] for event in capture.scheduler_appends] == [3, 4]
    assert capture.scheduler_appends[1]['exception_type'] == 'RuntimeError'
    assert not capture.scheduler_events
    assert not vars(scheduler)


def test_publication_probe_preserves_return_and_restores():
    owner, row = owner_fixture()
    tokens = (NS(request_id=7, token_id=3, finished=False),)
    def original(work, **kwargs):
        owner._last_execution_manifest = {'physical_group': {'request_ids': [7], 'global_slot_indices': [2]}}
        return tokens
    owner.decode_batch = original
    with PublicQualityCapture(owner, probe=lambda *a: (np.array([1.]), {})) as capture:
        result = owner.decode_batch(NS(request_ids=(7,), slot_ids=(2,), active_mask=(False, False, True)), commit=True)
        assert result is tokens
    assert owner.decode_batch is original
    assert capture.publications[0]['tokens'] == [dict(request_id=7, token_id=3, finished=False)]
    assert capture.publications[0]['requested_ids'] == [7]
    assert capture.publications[0]['execution_manifest']['physical_group']['global_slot_indices'] == [2]
    owner._last_execution_manifest['physical_group']['global_slot_indices'][0] = 9
    assert capture.publications[0]['execution_manifest']['physical_group']['global_slot_indices'] == [2]
    assert capture.publications[0]['submitted_work'] == {
        'request_ids': [7], 'slot_ids': [2], 'active_mask': [False, False, True]}


def test_public_hooks_capture_actual_inputs_without_changing_tokens():
    owner, row = owner_fixture()
    seen = []
    def probe(owner, row, phase, input_token):
        seen.append((phase, input_token, row.slot.session.position))
        return np.array([0, 1, 2, 3, 4], dtype=np.float32), {"finite": True}
    with PublicQualityCapture(owner, probe=probe) as capture:
        owner.prefill_batch(NS(request_ids=(7,)), commit=True)
        owner._step_native_rows([row], work=NS(request_ids=(7,)))
    assert seen == [("prefill", 2, 2), ("decode", 3, 3)]
    assert row.slot.generated_ids == [3, 4]
    assert [r["ownership_consistent"] for r in capture.rows] == [True, True]
    assert not vars(owner)


def test_exception_restores_methods_and_unknown_ownership_is_not_pass():
    owner, row = owner_fixture()
    row.kv_allocation = None
    def probe(*args): return np.array([1.], dtype=np.float32), {"finite": True}
    with pytest.raises(RuntimeError, match="stop"):
        with PublicQualityCapture(owner, probe=probe) as capture:
            owner.prefill_batch(NS(request_ids=(7,)), commit=True)
            raise RuntimeError("stop")
    assert capture.rows[0]["ownership_consistent"] is None
    assert not vars(owner)


def test_wrong_request_owner_is_observed_not_normalized_away():
    owner, row = owner_fixture()
    row.slot.request_id = 8
    with PublicQualityCapture(owner, probe=lambda *a: (np.array([1.]), {"finite": True})) as capture:
        owner.prefill_batch(NS(request_ids=(7,)), commit=True)
    assert capture.rows[0]["ownership_consistent"] is False
    assert capture.rows[0]["slot_request_id"] == 8


def test_incomplete_prefill_and_unsupported_width_are_not_invented():
    owner, row = owner_fixture()
    row.slot = None
    with PublicQualityCapture(owner, probe=lambda *a: pytest.fail("not ready")) as capture:
        owner.prefill_batch(NS(request_ids=(7,)), commit=True)
    assert not capture.rows
    owner, row = owner_fixture()
    with PublicQualityCapture(owner) as capture:
        owner._step_native_rows([row, row])
    assert capture.unavailable and not capture.rows


def test_prefill_logits_use_actual_packed_buffer_and_decode_uses_scalar(monkeypatch):
    from hipengine.core import memory
    owner, row = owner_fixture()
    row.slot.session.runner = NS(vocab_size=3)
    row.slot.session.runtime = object()
    row.slot.session._logits_buf = NS(ptr=100, nbytes=12)
    owner._resident_batch_owner = NS(_verify_logits_buf=NS(ptr=200, nbytes=12))
    row.slot.native_compact_prefill = True
    copied = []
    monkeypatch.setattr(memory, "copy_device_to_host", lambda dst, src, size, **kw: copied.append((src.ptr, size)))
    assert read_logits(owner, row, "prefill").shape == (3,)
    assert read_logits(owner, row, "decode").shape == (3,)
    assert copied == [(200, 12), (100, 12)]


def test_checkpoint_reads_request_relative_pages_without_rebinding_live_session(monkeypatch):
    from dataclasses import make_dataclass
    from hipengine.core.dtype import DType
    from hipengine.runtime import qwen35_gguf_runner as runtime
    from scripts import gguf_decode_graph_g5 as g5
    from audit.hipaudit.perflint import quality
    owner, row = owner_fixture()
    # Exercise the real descriptor: shallow copies share its backing store.
    session = object.__new__(runtime.Qwen35GGUFResidentSession)
    row.slot.session = session
    session._position = 2
    session.runner = NS(fp16_recurrent_state=False, weights=NS(config=NS(head_count_kv=1, key_length=2)))
    session.runtime = object()
    session.kv_storage_dtype = DType.BF16
    session.device_kv_layout_audit = lambda: {"storage_layout": "uniform", "contiguous_in_backing": True}
    Scratch = make_dataclass("Scratch", ["full_key_caches", "full_value_caches"])
    session.scratch = Scratch((NS(ptr=100, nbytes=8192),), (NS(ptr=200, nbytes=8192),))
    original = session.scratch
    monkeypatch.setattr(quality, "read_logits", lambda *a: np.array([1.]))
    monkeypatch.setattr(runtime, "_gguf_device_kv_contiguous_base_row", lambda s: 256)
    monkeypatch.setattr(runtime, "_gguf_device_kv_contiguous_cache_view",
                        lambda s, c, row_nbytes: NS(ptr=c.ptr+256*row_nbytes, nbytes=c.nbytes-256*row_nbytes))
    def checkpoint(view, **kwargs):
        assert view is not session and view.scratch.full_key_caches[0].ptr == 1124
        assert session.scratch is original
        return {"linear_states": [{"conv": {"finite": True}, "recurrent": {"finite": True}}],
                "kv_states": [{"key": {"finite": True}, "value": {"finite": True}}]}
    monkeypatch.setattr(g5, "_capture_checkpoint", checkpoint)
    _, state = quality.probe_row(owner, row, "decode", 3)
    assert state["kv_finite"] is state["state_finite"] is True
