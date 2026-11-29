"""Repeated failed experiment feedback never prevents a retest."""
import copy
import pytest

from audit.hipaudit.perflint.experiments import experiment_history
from audit.tests.test_unit_perflint_census import run_record


def attempt(name):
    run = run_record()
    run.update(run_id=name, builds=[{'output_sha256': {'binary': 'abc'}}],
               source_changed_during_capture=False, work_valid=False,
               variant_manifest={'variant': 'candidate'})
    run['workload_identity'] = {'prompt_sha256': 'prompt', 'decode_tokens': 4,
                               'repetitions': 2, 'prefix_cache': 'off'}
    return {'hypothesis': 'reuse stable input', 'run': run}


def test_cli_experiment_history(tmp_path):
    import json
    import subprocess
    import sys
    path = tmp_path / 'experiments.json'
    path.write_text(json.dumps([attempt('a'), attempt('b')]))
    result = subprocess.run([sys.executable, 'audit/audit.py', 'perflint', 'experiments',
                             '--input', str(path), '--format', 'json'],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['findings'][0]['rule_id'] == 'PERF030'


def test_repeated_failure_and_repaired_control():
    rows = [attempt('a'), attempt('b')]
    result = experiment_history(rows)
    assert [f['rule_id'] for f in result['findings']] == ['PERF030']
    assert result['groups'][0]['run_ids'] == ['a', 'b']
    rows[1]['run']['work_valid'] = True
    assert not experiment_history(rows)['findings']


@pytest.mark.parametrize('field', ['source', 'builds', 'scenario', 'environment', 'collector', 'workload_identity', 'work', 'variant_manifest'])
def test_material_change_allows_retesting(field):
    rows = [attempt('a'), attempt('b')]
    if field == 'builds':
        rows[1]['run'][field][0]['output_sha256']['binary'] = 'changed'
    elif field == 'work':
        rows[1]['run'][field]['logical_steps'] += 1
    else:
        rows[1]['run'][field]['changed'] = 'material'
    assert not experiment_history(rows)['findings']


def test_unknown_identity_duplicate_receipt_and_new_hypothesis_controls():
    rows = [attempt('a'), attempt('b')]
    rows[1]['hypothesis'] = 'different mechanism'
    assert not experiment_history(rows)['findings']
    for field in ('builds', 'workload_identity', 'variant_manifest'):
        rows = [attempt('a'), attempt('b')]
        for row in rows:
            row['run'].pop(field)
        result = experiment_history(rows)
        assert not result['findings'] and len(result['unknown']) == 2
    rows = [attempt('a'), attempt('b')]
    for row in rows:
        row['run']['builds'] = [{'output_sha256': {}}]
    result = experiment_history(rows)
    assert not result['findings'] and len(result['unknown']) == 2
    row = attempt('a')
    assert not experiment_history([row, copy.deepcopy(row)])['findings']
