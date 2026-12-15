"""Submitted work checks do not certify device execution."""
from audit.hipaudit.perflint.quality_report import _submitted_work


def test_real_packed_storage_and_scheduler_coordinates_replay():
    import json
    from pathlib import Path
    from audit.hipaudit.perflint.quality_report import _resolved_groups, _containment
    evidence = json.loads((Path(__file__).resolve().parents[1] /
        'fixtures/perflint/public-packed-slot-coordinates.json').read_text())
    samples = [(q, None) for q in evidence['quality']]
    assert evidence['work_valid'] and not evidence['source_changed_during_capture']
    assert _resolved_groups(samples)['status'] == 'passed'
    assert _containment(samples)['status'] == 'passed'
    differing = [r for q, _ in samples for r in q['rows'] if r['phase'] == 'decode'
                 and r['resident_storage_slot'] is not None
                 and r['resident_storage_slot'] != r['physical_slot']]
    assert differing
    differing[0]['physical_slot'] = differing[0]['resident_storage_slot']
    assert _resolved_groups(samples)['status'] == 'failed'


def test_real_public_resolved_groups_replay():
    import json
    from pathlib import Path
    from audit.hipaudit.perflint.quality_report import _resolved_groups
    path = Path(__file__).resolve().parents[1] / 'fixtures/perflint/public-resolved-groups.json'
    evidence = json.loads(path.read_text())
    samples = [(q, None) for q in evidence['quality']]
    assert _resolved_groups(samples) == evidence['check']
    assert evidence['check']['status'] == 'passed'
    assert evidence['work_valid'] and not evidence['source_changed_during_capture']
    for quality, _ in samples:
        first = quality['publications'][0]
        assert quality['rows'][0]['phase'] == 'prefill'
        assert first['execution_manifest']['physical_group']['request_ids'] != first['submitted_work']['request_ids']
    samples[0][0]['publications'][1]['execution_manifest']['physical_group']['global_slot_indices'] = [99]
    assert _resolved_groups(samples)['status'] == 'failed'


def test_resolved_group_matches_actual_submitted_slots():
    from audit.hipaudit.perflint.quality_report import _resolved_groups
    group = {'request_ids': [7], 'global_slot_indices': [2]}
    samples = [({'rows': [{'phase': 'decode', 'request_id': 7, 'execution_manifest': {'physical_group': group}}],
                 'publications': [{'execution_manifest': {'physical_group': group},
                                   'submitted_work': {'request_ids': [7], 'slot_ids': [2]}}]}, None)]
    assert _resolved_groups(samples)['status'] == 'passed'
    samples[0][0]['rows'][0]['physical_slot'] = 3
    assert _resolved_groups(samples)['status'] == 'failed'
    samples[0][0]['rows'][0]['physical_slot'] = 2
    assert _resolved_groups(samples)['status'] == 'passed'
    samples[0][0]['rows'][0]['request_id'] = 8
    assert _resolved_groups(samples)['status'] == 'failed'
    samples[0][0]['rows'][0]['request_id'] = 7
    assert _resolved_groups(samples)['status'] == 'passed'
    group['global_slot_indices'] = [0]
    assert _resolved_groups(samples)['status'] == 'failed'
    group['global_slot_indices'] = [2]
    samples[0][0]['rows'][0]['execution_manifest'] = {'physical_group': {'request_ids': [999]}}
    assert _resolved_groups(samples)['status'] == 'passed'  # Earlier snapshot is not authoritative.
    samples[0][0]['publications'][0].pop('execution_manifest')
    assert _resolved_groups(samples)['status'] == 'unknown'
    assert _resolved_groups([])['status'] == 'unknown'


def test_null_submitted_work_is_unknown_not_an_exception():
    from audit.hipaudit.perflint.quality_report import _resolved_groups
    samples = [({'rows': [{'phase': 'decode', 'request_id': 7}],
                 'publications': [{'submitted_work': None}]}, None)]
    result = _resolved_groups(samples)
    assert result['status'] == 'unknown'
    assert not result['failures']


def test_packed_resolved_group_checks_each_request_slot():
    from audit.hipaudit.perflint.quality_report import _resolved_groups
    group = dict(request_ids=[7, 9], global_slot_indices=[2, 0])
    rows = [dict(phase='decode', request_id=7, physical_slot=2),
            dict(phase='decode', request_id=9, physical_slot=0)]
    publication = dict(execution_manifest={'physical_group': group},
                       submitted_work=dict(request_ids=[7, 9], slot_ids=[2, 0]))
    samples = [(dict(rows=rows, publications=[publication]), None)]
    assert _resolved_groups(samples)['status'] == 'passed'
    assert _resolved_groups(samples)['scope'].startswith('multi-request ')
    rows[1]['physical_slot'] = 2
    assert _resolved_groups(samples)['status'] == 'failed'
    rows[1]['physical_slot'] = 0
    assert _resolved_groups(samples)['status'] == 'passed'
    rows.pop()
    assert _resolved_groups(samples)['status'] == 'unknown'


def test_prefill_publication_cannot_certify_resolved_decode_groups():
    from audit.hipaudit.perflint.quality_report import _resolved_groups
    publication = {'execution_manifest': {'physical_group': {
        'request_ids': [6], 'global_slot_indices': [0]}},
        'submitted_work': {'request_ids': [7], 'slot_ids': [0]}}
    quality = {'rows': [{'phase': 'prefill', 'request_id': 7}],
               'publications': [publication]}
    result = _resolved_groups([(quality, None)])
    assert result['status'] == 'unknown'
    assert not result['failures']
    assert 'no decode rows observed' in result['unknown']


def test_submitted_slots_bad_repaired_and_missing_controls():
    work = {'request_ids': [7], 'slot_ids': [2], 'active_mask': [False, False, True]}
    publication = {'requested_ids': [7], 'submitted_work': work}
    samples = [({'publications': [publication]}, None)]
    assert _submitted_work(samples)['status'] == 'passed'
    work['active_mask'] = [True, False, True]
    assert _submitted_work(samples)['status'] == 'failed'
    work['active_mask'] = [False, False, True]
    work['slot_ids'] = [0]
    assert _submitted_work(samples)['status'] == 'failed'
    work['slot_ids'] = [3]
    assert _submitted_work(samples)['status'] == 'failed'
    work['slot_ids'] = []
    assert _submitted_work(samples)['status'] == 'unknown'
    publication.pop('submitted_work')
    assert _submitted_work(samples)['status'] == 'unknown'
    assert _submitted_work([])['status'] == 'unknown'
