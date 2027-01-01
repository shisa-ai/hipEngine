"""Profile binders mutate process-wide settings, even after close."""
import os

import pytest

from scripts import quality_gate as gate


def _fake_arm(value):
    before = os.environ.get('HIPENGINE_EXECUTION_PROFILE')
    os.environ['HIPENGINE_EXECUTION_PROFILE'] = value
    if value == 'broken':
        raise gate.GateError('unsupported profile')
    return os.getpid(), before


def test_each_arm_gets_a_fresh_process_even_after_failure(monkeypatch):
    monkeypatch.delenv('HIPENGINE_EXECUTION_PROFILE', raising=False)
    ref_pid, ref_env = gate.isolated_arm(_fake_arm, 'strict')
    with pytest.raises(gate.GateError, match='unsupported profile'):
        gate.isolated_arm(_fake_arm, 'broken')
    cand_pid, cand_env = gate.isolated_arm(_fake_arm, 'fast')
    assert len({ref_pid, cand_pid, os.getpid()}) == 3
    assert ref_env is cand_env is None
    assert 'HIPENGINE_EXECUTION_PROFILE' not in os.environ
