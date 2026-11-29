"""Explicit phase execution reuses capture, not commands supplied by impact."""
import json
import pytest
from audit.hipaudit.perflint import phase_check


@pytest.mark.parametrize('status,expected', [('failed', 2), ('observed', 0), ('not_applicable', 0)])
def test_check_cli_propagates_phase_failure(tmp_path, monkeypatch, status, expected):
    from audit.hipaudit.perflint import checks, cli
    monkeypatch.setattr(checks, 'execute_checks', lambda *a, **kw: {
        'status': 'observed', 'impact': {}, 'summary': {'failed': 0, 'errors': 0}})
    monkeypatch.setattr(phase_check, 'execute_phase', lambda *a, **kw: {'status': status})
    result = cli.main(['check', '--path', 'owner.py', '--results-dir', str(tmp_path),
                       '--phase-model', 'model', '--phase-backend', 'backend', '--format', 'json'])
    assert result == expected
    assert json.loads((tmp_path / 'phase-execution.json').read_text())['status'] == status


def test_no_phase_does_not_execute(tmp_path, monkeypatch):
    monkeypatch.setattr(phase_check, '_run_monitored', lambda *a, **kw: (_ for _ in ()).throw(AssertionError()))
    assert phase_check.execute_phase(tmp_path, {}, tmp_path, model='model', backend='backend', timeout=1)['status'] == 'not_applicable'


def test_phase_runs_owned_command_and_keeps_raw_identity(tmp_path, monkeypatch):
    def run(command, **kwargs):
        assert command[2:4] == ['perflint', 'capture']
        assert 'untrusted-command' not in command
        (tmp_path / 'phase-capture.json').write_text(json.dumps({'work_valid': True}))
        return {'returncode': 0}
    monkeypatch.setattr(phase_check, '_run_monitored', run)
    impact = {'probes': [{'kind': 'public_route_census', 'phases': ['decode', 'prefill'], 'command': ['untrusted-command']}]}
    result = phase_check.execute_phase(tmp_path, impact, tmp_path, model='model', backend='backend', timeout=1)
    assert result['status'] == 'observed'
    assert result['inputs']['capture']['sha256']
    with pytest.raises(ValueError, match='already exist'):
        phase_check.execute_phase(tmp_path, impact, tmp_path, model='model', backend='backend', timeout=1)


def test_replay_requires_raw_phase_work_and_matching_capture(tmp_path):
    raw = tmp_path / 'capture.json'
    receipt = tmp_path / 'receipt.json'
    capture = {'kind': 'perflint_owner_capture', 'run_id': 'actual', 'source': {'commit': 'a'},
               'source_changed_during_capture': False, 'work_valid': True,
               'samples': [{'work': {'decode': {'logical_steps': 3, 'active_rows': 3, 'input_positions': 0}}}]}
    capture.update(builds=[{'sha256': 'binary'}], environment={'arch': 'test'},
                   variant_manifest={'variant': 'test'}, model={'fingerprint': 'model'},
                   shape={'batch_width': 1}, profile='strict', quant='bf16', entry_point='public',
                   prompt_token_ids=[1], decode_tokens=4, prefix_cache='off')
    capture['samples'][0]['generated_token_ids'] = [2, 3, 4, 5]
    raw.write_text(json.dumps(capture))
    packet = {'status': 'failed', 'returncode': 0, 'phases': ['decode'],
              'inputs': {'capture': {'path': str(raw), 'sha256': phase_check.file_digest(raw)}}}
    receipt.write_text(json.dumps(packet))
    run = {'scenario': {'phase': 'decode'}, 'capture_run_id': 'actual', 'source': capture['source'],
           'work': {'logical_steps': 3, 'active_rows': 3, 'input_positions': 0, 'useful_tokens': 3}}
    from audit.hipaudit.perflint.report import workload_identity
    run.update({key: capture[key] for key in ('builds', 'environment', 'variant_manifest')})
    run['workload_identity'] = workload_identity(capture)
    run['scenario'].update({key: capture[key] for key in ('shape', 'profile', 'quant', 'entry_point')})
    run['scenario']['model'] = capture['model']['fingerprint']
    assert phase_check.replay_phase(receipt, run)['status'] == 'observed'
    run['work']['logical_steps'] = 99
    result = phase_check.replay_phase(receipt, run)
    assert result['status'] == 'unknown'
    assert 'logical steps differ from measured report' in result['reasons']
    run['work']['logical_steps'] = 3
    for key in ('active_rows', 'input_positions', 'useful_tokens'):
        original = run['work'][key]
        run['work'][key] = 99
        assert phase_check.replay_phase(receipt, run)['status'] == 'unknown'
        run['work'][key] = original
    for key in ('model', 'shape', 'profile', 'quant', 'entry_point'):
        original = run['scenario'][key]
        run['scenario'][key] = 'different'
        assert phase_check.replay_phase(receipt, run)['status'] == 'unknown'
        run['scenario'][key] = original
    run['capture_run_id'] = 'other'
    assert phase_check.replay_phase(receipt, run)['status'] == 'unknown'
    run['capture_run_id'] = 'actual'
    run['scenario']['phase'] = 'prefill'
    assert phase_check.replay_phase(receipt, run)['status'] == 'unknown'
    raw.write_text('{}')
    assert phase_check.replay_phase(receipt, run)['status'] == 'unknown'


@pytest.mark.parametrize('outcome', ['timeout', 'nonzero', 'malformed'])
def test_failures_preserve_raw_logs(tmp_path, monkeypatch, outcome):
    def run(command, **kwargs):
        kwargs['stderr_path'].write_text('diagnostic')
        if outcome == 'timeout':
            raise phase_check.RocprofCacheError('timeout')
        if outcome == 'malformed':
            (tmp_path / 'phase-capture.json').write_text('[]')
        return {'returncode': 1 if outcome == 'nonzero' else 0}
    monkeypatch.setattr(phase_check, '_run_monitored', run)
    impact = {'probes': [{'kind': 'public_route_census', 'phases': ['decode']}]}
    result = phase_check.execute_phase(tmp_path, impact, tmp_path, model='model', backend='backend', timeout=1)
    assert result['status'] == 'failed'
    assert result['inputs']['stderr']['sha256']
