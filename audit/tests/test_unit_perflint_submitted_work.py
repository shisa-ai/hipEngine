"""Submitted work checks do not certify device execution."""
from audit.hipaudit.perflint.quality_report import _submitted_work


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
