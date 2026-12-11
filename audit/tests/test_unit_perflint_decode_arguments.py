"""Decode argument checks do not infer absent device ownership."""
from audit.hipaudit.perflint.device_controls import check_decode_arguments


def row(count=18):
    return {'phase': 'decode', 'position': 17, 'decode_layer_arguments': [
        {'position': 17, 'layer_id': 3, 'spans': {'spans_mode': 'uniform',
         'span_role': 'decode', 'tensors': {'live_counts': {'status': 'observed', 'values': [count]}}}}]}


def test_retained_public_decode_arguments():
    import json
    from pathlib import Path
    path = Path(__file__).parents[1] / 'fixtures/perflint/public-decode-arguments-gfx1151.json'
    capture = json.loads(path.read_text())
    for profile in capture['profiles'].values():
        assert profile['work_valid'] and not profile['source_changed_during_capture']
        for sample in profile['samples']:
            for row_record in sample['rows']:
                for argument in row_record.get('decode_layer_arguments', []):
                    argument['spans'] = capture['span_snapshots'][argument['spans_ref']]
            result = check_decode_arguments(sample['rows'])
            assert result['status'] == 'passed'
            assert result['observed_layer_calls'] > 0
            assert not result['complete_ownership_contract']


def test_bound_decode_failure_invalidates_closeout_only_when_bound():
    from audit.hipaudit.perflint.closeout import closeout_report
    from audit.tests.test_unit_perflint_census import run_record
    quality = {'census_binding': {'status': 'observed'},
               'decode_argument_consistency': check_decode_arguments([row(17)])}
    assert closeout_report(run_record(), quality=quality)['measurement_validity'] == 'invalid'
    quality['census_binding']['status'] = 'unknown'
    assert closeout_report(run_record(), quality=quality)['measurement_validity'] == 'unknown'


def test_bad_repaired_and_missing_arguments():
    assert check_decode_arguments([row(17)])['status'] == 'failed'
    result = check_decode_arguments([row()])
    assert result['status'] == 'passed'
    assert not result['complete_ownership_contract']
    assert check_decode_arguments([])['status'] == 'unknown'
    assert check_decode_arguments([{'phase': 'decode'}])['status'] == 'unknown'
    missing = row()
    missing['decode_layer_arguments'][0]['spans']['tensors'] = {}
    assert check_decode_arguments([missing])['status'] == 'unknown'
