"""Route diagnostics reuse the service proof, not stored pass flags."""
import pytest

from audit.hipaudit.perflint.route import sampling_route


def arm(delta=0):
    return {'enabled': True, 'route_counter': 'native_sampler_requests',
            'route_delta': delta, 'reference_status': 200, 'survivor_status': 200,
            'reference_text': 'same', 'survivor_text': 'same'}


def test_missing_route_repair_and_output_failure_control():
    bad = sampling_route(arm(), label='native')
    assert [f['rule_id'] for f in bad['findings']] == ['PERF025']
    assert bad['gate']['passed'] is False
    repaired = sampling_route(arm(2), label='native')
    assert repaired['status'] == 'observed' and not repaired['findings']
    assert repaired['gate']['passed'] is True
    changed = arm(2)
    changed['survivor_text'] = 'different'
    control = sampling_route(changed, label='native')
    assert not control['findings'] and control['gate']['passed'] is False


@pytest.mark.parametrize('delta', [None, True, float('nan'), float('inf'), -1])
def test_unknown_counters_do_not_prove_missing_route(delta):
    result = sampling_route(arm(delta), label='native')
    assert result['status'] == 'unknown' and not result['findings']


def test_cli_route_replays_raw_arm(tmp_path):
    import json
    import subprocess
    import sys
    path = tmp_path / 'arm.json'
    path.write_text(json.dumps(arm()))
    result = subprocess.run([sys.executable, 'audit/audit.py', 'perflint', 'route',
                             '--input', str(path), '--label', 'native', '--format', 'json'],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)['findings'][0]['rule_id'] == 'PERF025'


def test_missing_disabled_and_mislabelled_arms_are_unknown():
    for record in (None, {}, dict(arm(), enabled=False),
                   dict(arm(), route_counter='host_sampler_requests')):
        result = sampling_route(record, label='native')
        assert result['status'] == 'unknown' and not result['findings']
    with pytest.raises(ValueError):
        sampling_route(arm(), label='other')
