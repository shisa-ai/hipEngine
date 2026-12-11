"""Numerical smoke replays do not certify the full execution-profile contract."""
import json
from pathlib import Path

import numpy as np
import pytest

from audit.hipaudit.perflint.evidence import file_digest
from audit.hipaudit.perflint.quality_report import compare_quality

ROOT = Path(__file__).resolve().parents[2]


def test_interleaved_publication_and_completion_checks_are_per_request():
    from audit.hipaudit.perflint.quality_report import _publications, _scheduler_events
    events = [dict(request_id=r, token_id=t, request_completed=done)
              for r, t, done in [(7, 1, False), (9, 2, False), (7, 3, True), (9, 4, True)]]
    publications = [dict(requested_ids=[7, 9], tokens=events[:2]),
                    dict(requested_ids=[7, 9], tokens=events[2:])]
    quality = dict(scheduler_events=events, publications=publications,
                   rows=[dict(request_id=e['request_id'], selected_token_id=e['token_id']) for e in events])
    samples = [(quality, None)]
    capture = {'samples': [{'generated_token_ids': [[1, 3], [2, 4]]}]}
    assert _publications(samples, capture)['status'] == 'passed'
    assert _scheduler_events(samples, capture)['status'] == 'passed'
    events[0]['request_completed'] = True
    assert _scheduler_events(samples, capture)['status'] == 'failed'
    events[0]['request_completed'] = False
    capture['samples'][0]['generated_token_ids'] = [[2, 4], [1, 3]]
    assert _publications(samples, capture)['status'] == 'failed'
    assert _scheduler_events(samples, capture)['status'] == 'failed'


def test_greedy_sampling_applicability_requires_observed_route_and_absent_state():
    from audit.hipaudit.perflint.quality_report import _sampling
    state = dict(native_greedy=True, native_sampled=False, native_sampler=False)
    row = dict(request_id=7, sampling_state=state)
    samples = [({'rows': [row]}, None)]
    assert _sampling(samples)['status'] == 'not_applicable'
    state.pop('native_sampler')
    assert _sampling(samples)['status'] == 'unknown'
    state['native_sampler'] = False
    state['request_id'] = 8
    assert _sampling(samples)['status'] == 'failed'
    state['request_id'] = 7
    assert _sampling(samples)['status'] == 'unknown'


def test_sampling_observations_check_owner_and_monotonic_counters():
    from audit.hipaudit.perflint.quality_report import _sampling
    import copy
    rows = [{'request_id': 7, 'sampling_state': {'request_id': 7, 'seed': 42,
             'row_index': 0, 'step_index': i, 'rng_draw_count': 0}} for i in (1, 2)]
    assert _sampling([({'rows': rows}, None)])['status'] == 'passed'
    bad = copy.deepcopy(rows)
    bad[1]['sampling_state']['request_id'] = 8
    assert _sampling([({'rows': bad}, None)])['status'] == 'failed'
    bad = copy.deepcopy(rows)
    bad[1]['sampling_state']['step_index'] = 0
    assert _sampling([({'rows': bad}, None)])['status'] == 'failed'
    del bad[1]['sampling_state']['step_index']
    assert _sampling([({'rows': bad}, None)])['status'] == 'unknown'
    assert _sampling([])['status'] == 'unknown'
    bad[1]['sampling_state']['request_id'] = 8
    result = _sampling([({'rows': bad}, None)])
    assert result['status'] == 'failed'
    assert result['unknown']  # Missing counter must not hide a known owner failure.


def test_interleaved_ownership_preserves_logits_row_association(tmp_path):
    import copy
    from audit.hipaudit.perflint.quality_report import _ownership, _samples
    capture = json.loads(fixture(tmp_path, 'production').read_text())
    samples = _samples(capture, [])
    quality, logits = samples[0]
    original = quality['rows']
    neighbor = copy.deepcopy(original)
    for row in neighbor:
        for key in ('request_id', 'slot_request_id', 'kv_request_id'):
            row[key] = 99
        row['physical_slot'] = 1
        row['selected_token_id'] = 1
        row['generated_ids'] = [1] * len(row['generated_ids'])
    neighbor[1]['input_token_id'] = 1
    quality['rows'] = [original[0], neighbor[0], original[1], neighbor[1]]
    observed = np.array([logits[0], [0., 4., 1.], logits[1], [0., 4., 1.]])
    capture['samples'] = [dict(capture['samples'][0], generated_token_ids=[[2, 2], [1, 1]])]
    assert _ownership([(quality, observed)], capture)['status'] == 'passed'
    neighbor[1]['input_token_id'] = 2
    assert _ownership([(quality, observed)], capture)['status'] == 'failed'
    neighbor[1]['input_token_id'] = 1
    observed[[1, 2]] = observed[[2, 1]]
    assert _ownership([(quality, observed)], capture)['status'] == 'failed'


def test_extra_request_rows_still_check_known_owner_failures(tmp_path):
    import copy
    from audit.hipaudit.perflint.quality_report import _ownership, _samples
    capture = json.loads(fixture(tmp_path, 'production').read_text())
    samples = _samples(capture, [])
    quality, logits = samples[0]
    extra = copy.deepcopy(quality['rows'])
    for row in extra:
        row['request_id'] = 999
    quality['rows'].extend(extra)
    result = _ownership([(quality, np.concatenate([logits, logits]))],
                        dict(capture, samples=[capture['samples'][0]]))
    assert result['status'] == 'failed'
    assert any('count differs' in reason for reason in result['failures'])
    assert any('owner mismatch' in reason for reason in result['failures'])


def test_known_owner_mismatch_is_not_hidden_by_missing_kv_owner(tmp_path):
    from audit.hipaudit.perflint.quality_report import _ownership, _samples
    capture = json.loads(fixture(tmp_path, 'production').read_text())
    samples = _samples(capture, [])
    row = samples[0][0]['rows'][0]
    row['kv_request_id'] = None
    row['slot_request_id'] = 'foreign'
    result = _ownership(samples, capture)
    assert result['status'] == 'failed'
    assert result['unknown']


def test_containment_uses_submitted_group_not_all_sample_requests():
    from audit.hipaudit.perflint.quality_report import _containment
    fields = dict(stepped_request_ids=[7, 9], completed_prefill_request_ids=[], committed_request_ids=[])
    quality = dict(rows=[dict(request_id=r, phase='decode', execution_state={'fields': fields}) for r in (7, 9)],
                   publications=[dict(submitted_work={'request_ids': [7, 9]})])
    assert _containment([(quality, None)])['status'] == 'passed'
    fields['stepped_request_ids'].append(11)
    assert _containment([(quality, None)])['status'] == 'failed'
    fields['stepped_request_ids'].pop()
    quality['publications'] = []
    assert _containment([(quality, None)])['status'] == 'unknown'


def test_scorer_rows_keep_per_request_steps():
    from audit.hipaudit.perflint.quality_report import _scorer_rows
    rows = [dict(request_id=r, phase=phase, selected_token_id=token)
            for r, phase, token in [(7, 'prefill', 1), (9, 'prefill', 2),
                                     (7, 'decode', 3), (9, 'decode', 4)]]
    result = _scorer_rows(rows)
    assert [r['request_id'] for r in result] == ['request-0', 'request-1', 'request-0', 'request-1']
    assert [r['teacher_step'] for r in result] == [0, 0, 1, 1]
    assert [r['teacher_token_id'] for r in result] == [1, 2, 3, 4]


def test_repeat_schedule_tracks_request_membership_not_absolute_ids():
    from audit.hipaudit.perflint.quality_report import _schedule, _repeat_exact
    def sample(ids):
        return ({'rows': [dict(request_id=i, phase='decode', input_token_id=3,
                              position=4, context_length=5) for i in ids]}, np.ones((4, 2)))
    a, b = sample([7, 9, 7, 9]), sample([12, 13, 12, 13])
    assert _schedule(a) == _schedule(b)
    assert _repeat_exact([a, b]) is True
    wrong = sample([12, 13, 13, 12])
    assert _schedule(a) != _schedule(wrong)
    assert _repeat_exact([a, wrong]) is None


def test_repeat_state_requires_observed_matching_schedule_and_fingerprints():
    from audit.hipaudit.perflint.quality_report import _repeat_state
    import copy
    fingerprint = {'nbytes': 16, 'blake2b_128': 'abc', 'finite': True}
    row = {'phase': 'decode', 'input_token_id': 3, 'position': 4, 'context_length': 5,
           'state': {'checkpoint': {'hidden_seed': None,
               'linear_states': [{'layer': 0, 'conv': fingerprint, 'recurrent': fingerprint}],
               'kv_states': [{'layer': 1, 'key': fingerprint, 'value': fingerprint}]}}}
    samples = [({'rows': [row]}, None), ({'rows': [copy.deepcopy(row)]}, None)]
    assert _repeat_state(samples)['status'] == 'passed'
    samples[1][0]['rows'][0]['state']['checkpoint']['kv_states'][0]['key'] = dict(fingerprint, blake2b_128='other')
    assert _repeat_state(samples)['status'] == 'failed'
    samples[1][0]['rows'][0]['input_token_id'] = 9
    assert _repeat_state(samples)['status'] == 'unknown'
    assert _repeat_state(samples[:1])['status'] == 'unknown'
    samples[1][0]['rows'][0] = copy.deepcopy(row)
    samples[1][0]['rows'][0]['state']['checkpoint'] = None
    assert _repeat_state(samples)['status'] == 'unknown'


def fixture(root, profile):
    directory = root / profile
    directory.mkdir(exist_ok=True)
    samples = []
    for index in range(2):
        logits_path = directory / f'{index}.npy'
        np.save(logits_path, np.array([[0., 1., 4.], [0., 1., 4.]], dtype=np.float32))
        rows = [{"phase": "prefill" if i == 0 else "decode", "request_id": index,
                 "slot_request_id": index, "kv_request_id": index, "lease_matches_slot": True,
                 "input_token_id": 1 if i == 0 else 2, "position": i+1,
                 "context_length": i+2, "slot_position": i+2, "physical_slot": 0,
                 "selected_token_id": 2, "generated_ids": [2]*(i+1),
                 "state": {"state_finite": True, "kv_finite": True},
                 "execution_manifest": {"mode": "native_c1_eager"} if i else None} for i in range(2)]
        path = directory / f'{index}.json'
        path.write_text(json.dumps({"kind": "perflint_public_quality", "schema_version": 1,
            "rows": rows, "unavailable": [], "logits": {"path": str(logits_path), "sha256": file_digest(logits_path)}}))
        samples.append({"quality": {"path": str(path), "sha256": file_digest(path)},
                        "generated_token_ids": [[2, 2]]})
    capture = {"kind": "perflint_owner_capture", "schema_version": 1, "run_id": profile,
        "profile": profile, "source": {"commit": "a", "dirty_fingerprint": "b"},
        "source_changed_during_capture": False, "work_valid": True, "collector_mode": "quality",
        "shape": {"batch_width": 1, "context_length": 2}, "decode_tokens": 2,
        "prompt_token_ids": [1, 1], "model": {"fingerprint": "model"}, "quant": "q4",
        "environment": {"arch": "gfx1151", "host": "fixture"}, "builds": [{"sha256": "built"}],
        "entry_point": "LLM.generate_detailed", "variant_manifest": {"profile": profile},
        "diagnostic_mutation": "none", "samples": samples}
    path = root / f'{profile}.json'; path.write_text(json.dumps(capture))
    return path


def change_sample(capture_path, change):
    capture = json.loads(capture_path.read_text())
    reference = capture['samples'][0]['quality']
    path = Path(reference['path']); payload = json.loads(path.read_text())
    change(payload)
    path.write_text(json.dumps(payload)); reference['sha256'] = file_digest(path)
    capture_path.write_text(json.dumps(capture))


def test_multi_request_loader_and_frozen_scorer_replay(tmp_path):
    import copy
    from audit.hipaudit.perflint.quality_report import _samples
    paths = [fixture(tmp_path, profile) for profile in ('strict', 'production')]
    for capture_path in paths:
        capture = json.loads(capture_path.read_text())
        capture['shape']['batch_width'] = 2
        for sample in capture['samples']:
            path = Path(sample['quality']['path'])
            quality = json.loads(path.read_text())
            neighbor = copy.deepcopy(quality['rows'])
            for row in neighbor:
                for key in ('request_id', 'slot_request_id', 'kv_request_id'):
                    row[key] += 100
                row['physical_slot'] = 1
            quality['rows'] = [row for pair in zip(quality['rows'], neighbor) for row in pair]
            logits_path = Path(quality['logits']['path'])
            np.save(logits_path, np.repeat(np.load(logits_path), 2, axis=0))
            quality['logits']['sha256'] = file_digest(logits_path)
            path.write_text(json.dumps(quality))
            sample['quality']['sha256'] = file_digest(path)
            sample['generated_token_ids'] = [[2, 2], [2, 2]]
        capture_path.write_text(json.dumps(capture))
    report = compare_quality(*paths, root=ROOT)
    assert report['numerical']['hard_gates_passed']
    assert report['numerical']['summary']['diagnostics']['sequence_count'] == 2
    assert report['host_ownership']['status'] == 'passed'
    assert report['full_profile_contract'] == 'unknown'
    capture = json.loads(paths[1].read_text())
    capture['shape']['batch_width'] = 3
    with pytest.raises(ValueError, match='do not cover'):
        _samples(capture, [])
    capture['shape']['batch_width'] = 2
    capture['decode_tokens'] = 3
    with pytest.raises(ValueError, match='do not cover'):
        _samples(capture, [])


def test_existing_numerical_gate_replays_raw_arrays_without_full_pass(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    report = compare_quality(strict, candidate, root=ROOT)
    assert report['numerical']['hard_gates_passed']
    assert report['repeat_logits_exact'] is True
    assert report['strict_repeat_logits_exact'] is True
    assert report['strict_state_finiteness'] == 'passed'
    assert report['host_ownership']['status'] == 'passed'
    assert report['status'] == 'partial'
    assert not report['eligible_for_performance_claim']
    assert report['full_profile_contract'] == 'unknown'
    assert report['scorer']['revision']


def test_publication_consistency_checks_actual_route_and_output():
    from audit.hipaudit.perflint.quality_report import _publications
    capture = {'samples': [{'generated_token_ids': [[3]]}]}
    quality = {'rows': [{'request_id': 7, 'selected_token_id': 3}]}
    samples = [(quality, None)]
    assert _publications(samples, capture)['status'] == 'unknown'
    quality['publications'] = [{'requested_ids': [7], 'tokens': [{'request_id': 7, 'token_id': 3}]}]
    assert _publications(samples, capture)['status'] == 'passed'
    quality['publications'][0]['tokens'][0]['request_id'] = 8
    assert _publications(samples, capture)['status'] == 'failed'
    quality['publications'][0]['tokens'][0].update(request_id=7, token_id=4)
    assert _publications(samples, capture)['status'] == 'failed'


def test_scheduler_events_check_publication_and_completion():
    from audit.hipaudit.perflint.quality_report import _scheduler_events
    capture = {'samples': [{'generated_token_ids': [[3]]}]}
    quality = {'publications': [{'tokens': [{'request_id': 7, 'token_id': 3}]}]}
    samples = [(quality, None)]
    assert _scheduler_events(samples, capture)['status'] == 'unknown'
    quality['scheduler_events'] = [{'request_id': 7, 'token_id': 3, 'request_completed': True}]
    assert _scheduler_events(samples, capture)['status'] == 'passed'
    quality['scheduler_events'][0]['token_id'] = 4
    assert _scheduler_events(samples, capture)['status'] == 'failed'
    quality['scheduler_events'][0].update(token_id=3, request_completed=False)
    assert _scheduler_events(samples, capture)['status'] == 'failed'


def test_retained_public_commit_boundaries_replay_without_gpu():
    from audit.hipaudit.perflint.quality_report import _commit_events, _scheduler_appends, _scheduler_events, _publications
    path = ROOT / 'audit/fixtures/perflint/public-commit-boundaries.json'
    evidence = json.loads(path.read_text())
    samples = [(q, None) for q in evidence['quality']]
    actual = {'commit_events': _commit_events(samples),
              'scheduler_append': _scheduler_appends(samples),
              'scheduler_events': _scheduler_events(samples, evidence['capture']),
              'publication': _publications(samples, evidence['capture'])}
    assert actual == evidence['checks']
    assert actual['commit_events']['status'] == 'unknown'
    assert all(actual[key]['status'] == 'passed' for key in ('scheduler_append', 'scheduler_events', 'publication'))
    assert evidence['work_valid'] and not evidence['source_changed_during_capture']


def test_commit_events_require_observed_calls_and_known_request():
    from audit.hipaudit.perflint.quality_report import _commit_events
    sample = {'rows': [{'request_id': 7}]}
    assert _commit_events([(sample, None)])['status'] == 'unknown'
    sample['commit_events'] = []
    assert _commit_events([(sample, None)])['status'] == 'unknown'
    event = {'request_id': 7, 'ordinal': 0, 'status': 'returned',
             'observation_point': 'note_execution_commit'}
    sample['commit_events'] = [event]
    assert _commit_events([(sample, None)])['status'] == 'passed'
    for key, value in [('request_id', 8), ('ordinal', 4), ('status', 'raised')]:
        original = event[key]
        event[key] = value
        assert _commit_events([(sample, None)])['status'] == 'failed'
        event[key] = original
    assert _commit_events([(sample, None)])['complete_transaction_contract'] is False


def test_containment_preserves_unknown_and_detects_foreign_request():
    from audit.hipaudit.perflint.quality_report import _containment
    row = {'request_id': 7, 'phase': 'prefill'}
    samples = [({'rows': [row]}, None)]
    assert _containment(samples)['status'] == 'unknown'
    fields = {'stepped_request_ids': [7], 'completed_prefill_request_ids': [7],
              'committed_request_ids': []}
    row['execution_state'] = {'fields': fields}
    assert _containment(samples)['status'] == 'passed'
    fields['stepped_request_ids'] = [8]
    assert _containment(samples)['status'] == 'failed'
    fields['stepped_request_ids'] = []
    assert _containment(samples)['status'] == 'failed'


def test_empty_observations_cannot_pass_contract_consumers():
    from audit.hipaudit.perflint.quality_report import _publications, _scheduler_events, _containment
    assert _publications([], {'samples': []})['status'] == 'unknown'
    assert _scheduler_events([], {'samples': []})['status'] == 'unknown'
    assert _containment([({'rows': []}, None)])['status'] == 'unknown'


def test_repeat_comparison_requires_the_same_schedule():
    from audit.hipaudit.perflint.quality_report import _repeat_exact
    row = {'phase': 'decode', 'input_token_id': 2, 'position': 1, 'context_length': 2}
    first = ({'rows': [row]}, np.array([[1., 2.]]))
    different = ({'rows': [dict(row, input_token_id=3)]}, np.array([[3., 4.]]))
    assert _repeat_exact([first, different]) is None
    assert _repeat_exact([first, (first[0], different[1])]) is False
    assert _repeat_exact([first, first]) is True
    assert _repeat_exact([first]) is None


def test_candidate_changed_after_scoring_cannot_bind(tmp_path):
    from audit.hipaudit.perflint.quality_report import bind_scored_capture
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    report = compare_quality(strict, candidate, root=ROOT)
    payload = json.loads(candidate.read_text())
    payload['source']['commit'] = 'different'
    candidate.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match='hash mismatch'):
        bind_scored_capture({}, candidate, report)


def test_schedule_divergence_and_corruption_are_not_compared(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: p['rows'][1].update(input_token_id=1))
    report = compare_quality(strict, candidate, root=ROOT)
    assert report['numerical'] is None and not report['aligned_schedule']
    candidate = fixture(tmp_path, 'production')
    path = Path(json.loads(candidate.read_text())['samples'][0]['quality']['path'])
    path.write_text('{}')
    with pytest.raises(ValueError, match='hash'):
        compare_quality(strict, candidate, root=ROOT)


def test_wrong_owner_and_missing_state_remain_distinct(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: p['rows'][1].update(kv_request_id=99))
    report = compare_quality(strict, candidate, root=ROOT)
    assert report['host_ownership']['status'] == 'failed'
    assert not report['eligible_for_performance_claim']
    candidate = fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: p['rows'][1]['state'].update(kv_finite=None))
    report = compare_quality(strict, candidate, root=ROOT)
    assert report['state_finiteness'] == 'unknown'


def test_observed_foreign_sampler_owner_fails(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: p['rows'][0].update(sampling_state={'request_id': 99}))
    assert compare_quality(strict, candidate, root=ROOT)['host_ownership']['status'] == 'failed'


def test_missing_physical_slot_keeps_ownership_unknown(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: [r.update(physical_slot=None) for r in p['rows']])
    assert compare_quality(strict, candidate, root=ROOT)['host_ownership']['status'] == 'unknown'


def test_quality_runs_cannot_be_used_as_timing_phase_reports(tmp_path):
    from audit.hipaudit.perflint.report import assemble
    capture = json.loads(fixture(tmp_path, 'production').read_text())
    with pytest.raises(ValueError, match='quality'):
        assemble(capture, tmp_path, 'decode')


def test_nonfinite_logits_and_wrong_phase_are_not_clean(tmp_path):
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    def nonfinite(payload):
        ref = payload['logits']
        np.save(ref['path'], np.full((2, 3), np.nan, dtype=np.float32))
        ref['sha256'] = file_digest(ref['path'])
    change_sample(candidate, nonfinite)
    report = compare_quality(strict, candidate, root=ROOT)
    assert not report['numerical']['hard_gates_passed']
    candidate = fixture(tmp_path, 'production')
    change_sample(candidate, lambda p: p['rows'][1].update(phase='prefill'))
    report = compare_quality(strict, candidate, root=ROOT)
    assert report['host_ownership']['status'] == 'failed'
    assert not report['aligned_schedule']


def test_cli_quality_uses_raw_references(tmp_path):
    import subprocess
    import sys
    strict, candidate = fixture(tmp_path, 'strict'), fixture(tmp_path, 'production')
    result = subprocess.run([sys.executable, str(ROOT / 'audit/audit.py'), 'perflint', 'quality',
        '--strict', str(strict), '--candidate', str(candidate), '--root', str(ROOT), '--format', 'json'],
        cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report['numerical']['hard_gates_passed']
    assert report['full_profile_contract'] == 'unknown'


def test_integrated_public_evidence_does_not_promote_partial_contracts():
    evidence = json.loads((ROOT / 'audit/fixtures/perflint/integrated-public-gfx1151-20261129.json').read_text())
    assert not evidence['performance_claim']
    assert evidence['entry_point'] == 'LLM.generate_detailed'
    for phase, report in evidence['phases'].items():
        checks = {c['name']: c['status'] for c in report['checks']}
        assert checks['actual_route'] == 'observed'
        assert checks['public_diagnostic_binding'] == 'observed'
        assert checks['prefill_argument_consistency'] == 'passed'
        assert checks['public_numerical_smoke'] == 'passed'
        assert checks['evaluation_to_measurement_binding'] == 'unknown'
        assert report['measurement_validity'] == 'unknown'
        assert not report['eligible_for_performance_claim']


def test_retained_public_route_quality_evidence_keeps_scope_explicit():
    evidence = json.loads((ROOT / 'audit/fixtures/perflint/public-quality-gfx1151-20261129.json').read_text())
    result = evidence['evaluation']
    assert not evidence['performance_claim']
    assert result['full_profile_contract'] == 'unknown'
    assert result['numerical']['hard_gates_passed']
    for profile, capture in evidence['captures'].items():
        assert capture['profile'] == profile
        assert capture['entry_point'] == 'LLM.generate_detailed'
        assert not capture['timing_eligible']
        assert capture['work_valid'] and not capture['source_changed_during_capture']
        assert capture['memory_after_close']['active_allocations'] == 0
        for sample in capture['samples']:
            assert len(sample['rows']) == capture['decode_tokens']
            assert {r['phase'] for r in sample['rows']} == {'prefill', 'decode'}
            assert all(r['finiteness']['state_finite'] and r['finiteness']['kv_finite'] for r in sample['rows'])
