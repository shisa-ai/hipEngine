"""Reviewed tradeoffs change noise, never facts or measurement validity."""
import copy

import pytest

from audit.hipaudit.perflint.dispositions import apply_dispositions, finding_scope
from audit.hipaudit.perflint.rules import finding
from audit.tests.test_unit_perflint_census import run_record


def test_scope_expires_on_changed_workload_source_or_evidence():
    run = run_record()
    run['findings'] = [finding('PERF007', 'wait', [{'count': 2}])]
    scope = finding_scope(run, run['findings'][0])
    packet = {'schema_version': 1, 'entries': [
        {'scope': scope, 'reason': 'Required output readiness', 'disposition': 'reviewed_tradeoff'}]}
    result = apply_dispositions(run, packet)
    assert result['findings'][0]['disposition'] == 'reviewed_tradeoff'
    assert result['observations'] == run['observations']
    assert run['findings'][0]['disposition'] == 'investigate'
    for field in ('source', 'scenario', 'environment'):
        changed = copy.deepcopy(run)
        changed[field]['changed'] = True
        assert apply_dispositions(changed, packet)['unmatched_dispositions'] == [scope]
    for field in ('builds', 'workload_identity'):
        changed = copy.deepcopy(run)
        changed[field] = {'changed': True}
        assert apply_dispositions(changed, packet)['unmatched_dispositions'] == [scope]
    for field, value in (('version', 999), ('rule_id', 'PERF006'),
                         ('location', 'different-owner.py')):
        changed = copy.deepcopy(run)
        changed['findings'][0][field] = value
        assert apply_dispositions(changed, packet)['unmatched_dispositions'] == [scope]
    changed = copy.deepcopy(run)
    changed['findings'][0]['evidence'] = [{'count': 3}]
    assert apply_dispositions(changed, packet)['unmatched_dispositions'] == [scope]


def test_measurement_issues_cannot_be_hidden_and_reason_required():
    run = run_record()
    run['findings'] = [finding('PERF026', 'invalid', [], kind='measurement_issue')]
    entry = {'scope': finding_scope(run, run['findings'][0]),
             'reason': 'ignore', 'disposition': 'reviewed_tradeoff'}
    packet = {'schema_version': 1, 'entries': [entry]}
    assert apply_dispositions(run, packet)['findings'][0]['disposition'] == 'investigate'
    entry['reason'] = ' '
    with pytest.raises(ValueError):
        apply_dispositions(run, packet)
