"""Explicit phase execution reuses capture, not commands supplied by impact."""
import json
import pytest
from audit.hipaudit.perflint import phase_check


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
