from pathlib import Path
import json

import numpy as np
import pytest

from scripts.execution_profile_gguf_c1_route_gate import PromptCalibrationCapture, retain_trajectories


def test_frozen_trajectory_replay_ignores_stored_verdict(tmp_path, capsys):
    from audit.hipaudit.perflint.trajectory_replay import replay_trajectories
    row = ({'logits': np.array([1., 0.], dtype=np.float32), 'token_id': 0},)
    other = ({'logits': np.array([0., 1.], dtype=np.float32), 'token_id': 1},)
    raw = retain_trajectories((PromptCalibrationCapture('p', 'control', row,
        {'candidate': (row, other, row)}),), tmp_path / 'raw')
    artifact = tmp_path / 'gate.json'
    artifact.write_text(json.dumps({'raw_trajectories': raw, 'status': 'passed',
                                   'quality': {'hard_gates_passed': True}}))
    result = replay_trajectories(artifact, candidate='candidate', root=Path.cwd())
    assert result['status'] == 'observed'
    assert result['numerical']['hard_gates_passed']
    assert not result['repeat_logits_and_tokens_exact']
    assert not result['eligible_for_measured_best']
    assert result['scorer']['revision']
    from audit.hipaudit.perflint.cli import main
    assert main(['trajectory-replay', '--input', str(artifact), '--candidate', 'candidate', '--format', 'json']) == 0
    assert json.loads(capsys.readouterr().out)['repeat_logits_and_tokens_exact'] is False
    assert main(['trajectory-replay', '--input', str(artifact), '--candidate', 'candidate']) == 0
    text = capsys.readouterr().out
    assert 'Numerical check: passed' in text
    assert 'Repeat logits/token IDs: failed' in text
    assert 'not established' in text
    path = tmp_path / 'raw' / raw['prompts'][0]['strict']['path']
    path.write_bytes(path.read_bytes() + b'bad')
    with pytest.raises(ValueError, match='hash mismatch'):
        replay_trajectories(artifact, candidate='candidate', root=Path.cwd())
