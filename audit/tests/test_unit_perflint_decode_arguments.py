"""Decode argument checks do not infer absent device ownership."""
from audit.hipaudit.perflint.device_controls import check_decode_arguments


def row(count=18):
    return {'phase': 'decode', 'position': 17, 'decode_layer_arguments': [
        {'position': 17, 'layer_id': 3, 'spans': {'spans_mode': 'uniform',
         'span_role': 'decode', 'tensors': {'live_counts': {'status': 'observed', 'values': [count]}}}}]}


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
