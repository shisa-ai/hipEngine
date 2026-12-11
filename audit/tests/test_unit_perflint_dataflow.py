"""Duplication requires value generations and dependency evidence."""
from audit.hipaudit.perflint.dataflow import dataflow_report


def graph():
    return {'schema_version': 1, 'external_values': ['x:1'], 'required_values': ['y:2'],
            'nodes': [
                {'id': 'first', 'operation': 'projection', 'parameters': {'shape': [4, 8]},
                 'inputs': ['x:1'], 'outputs': ['y:1'], 'after': [], 'side_effects': False},
                {'id': 'second', 'operation': 'projection', 'parameters': {'shape': [4, 8]},
                 'inputs': ['x:1'], 'outputs': ['y:2'], 'after': ['first'], 'side_effects': False}]}


def test_duplicate_repair_and_reuse_control():
    bad = dataflow_report(graph())
    assert [f['rule_id'] for f in bad['findings']] == ['PERF029']
    repaired = graph()
    repaired['nodes'] = repaired['nodes'][1:]
    repaired['nodes'][0]['after'] = []
    assert not dataflow_report(repaired)['findings']
    reused = graph()
    reused['required_values'].append('y:1')
    assert not dataflow_report(reused)['findings']


def test_different_inputs_effects_and_unordered_work_are_controls():
    for change in ('generation', 'effects', 'unknown_effects', 'ordering', 'parameters'):
        record = graph()
        if change == 'generation':
            record['external_values'].append('x:2')
            record['nodes'][1]['inputs'] = ['x:2']
        elif change in ('effects', 'unknown_effects'):
            record['nodes'][0]['side_effects'] = True if change == 'effects' else None
        elif change == 'ordering':
            record['nodes'][1]['after'] = []
        else:
            record['nodes'][1]['parameters']['shape'] = [8, 8]
        assert not dataflow_report(record)['findings']


def test_incomplete_graph_and_cycles_remain_unknown():
    for field in ('inputs', 'outputs', 'side_effects', 'parameters'):
        record = graph()
        record['nodes'][0].pop(field)
        result = dataflow_report(record)
        assert result['status'] == 'unknown' and not result['findings']
    record = graph()
    record['nodes'][0]['inputs'] = 'x:1'
    assert dataflow_report(record)['status'] == 'unknown'
    record = graph()
    record['nodes'][0]['after'] = ['second']
    assert dataflow_report(record)['status'] == 'unknown'
    record = graph()
    record['nodes'][0]['inputs'] = ['missing:1']
    assert dataflow_report(record)['status'] == 'unknown'


def test_cli_dataflow(tmp_path):
    import json
    import subprocess
    import sys
    path = tmp_path / 'graph.json'
    path.write_text(json.dumps(graph()))
    result = subprocess.run([sys.executable, 'audit/audit.py', 'perflint', 'dataflow',
                             '--input', str(path), '--format', 'json'],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['findings'][0]['rule_id'] == 'PERF029'
