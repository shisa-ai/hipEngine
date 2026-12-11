"""Argument-hook restoration; synthetic scratch is not GPU evidence."""
from types import SimpleNamespace

import pytest

from audit.hipaudit.perflint.quality import capture_prefill_arguments


def test_prefill_argument_consistency_controls_and_mutations():
    from audit.hipaudit.perflint.device_controls import check_prefill_arguments
    import copy
    good = {'phase': 'prefill', 'context_length': 9, 'prefill_layer_arguments': [
        {'layer_id': 3, 'start': 5, 'rows': 4, 'spans': {'spans_mode': 'uniform',
         'span_role': 'prefill', 'tensors': {
             'row_positions': {'status': 'observed', 'values': [5, 6, 7, 8]},
             'live_counts': {'status': 'observed', 'values': [6, 7, 8, 9]}}}}]}
    good['prefill_layer_arguments'][0]['append_spans'] = {
        'spans_mode': 'uniform', 'span_role': 'prefill', 'tensors': {
            field: {'status': 'observed', 'values': [5, 6, 7, 8]}
            for field in ('row_positions', 'live_counts')}}
    assert check_prefill_arguments([good])['status'] == 'passed'
    bad_readback = copy.deepcopy(good)
    bad_readback['prefill_output_readback'] = {'last_output_matches': False}
    assert check_prefill_arguments([bad_readback])['status'] == 'failed'
    bad_readback['prefill_output_readback']['last_output_matches'] = True
    assert check_prefill_arguments([bad_readback])['status'] == 'passed'
    for field in ('row_positions', 'live_counts'):
        bad = copy.deepcopy(good)
        bad['prefill_layer_arguments'][0]['append_spans']['tensors'][field]['values'][0] = 6
        assert check_prefill_arguments([bad])['status'] == 'failed'
    absent_append = copy.deepcopy(good)
    absent_append['prefill_layer_arguments'][0].pop('append_spans')
    assert check_prefill_arguments([absent_append])['status'] == 'unknown'
    for field in ('row_positions', 'live_counts'):
        bad = copy.deepcopy(good)
        bad['prefill_layer_arguments'][0]['spans']['tensors'][field]['values'][0] = 99
        assert check_prefill_arguments([bad])['status'] == 'failed'
    missing = copy.deepcopy(good)
    missing['prefill_layer_arguments'][0]['spans']['tensors'].pop('live_counts')
    assert check_prefill_arguments([missing])['status'] == 'unknown'
    assert check_prefill_arguments([])['status'] == 'unknown'
    assert not check_prefill_arguments([good])['complete_ownership_contract']


@pytest.mark.parametrize('fail', [False, True])
def test_prefill_hook_observes_call_scratch_and_restores(fail):
    class Runner:
        def _run_full_attention_prefill_layer_aotriton(self, layer, src, dst, scratch):
            if fail:
                raise RuntimeError('fixture failure')
            return 'result'
    runner = Runner()
    scratch = SimpleNamespace(rows=3, start=7, prefill_spans=None)
    try:
        with capture_prefill_arguments(runner, read=lambda tensor: []) as records:
            assert runner._run_full_attention_prefill_layer_aotriton(2, 0, 0, scratch) == 'result'
    except RuntimeError:
        assert fail
    assert records[0]['layer_id'] == 2
    assert records[0]['rows'] == 3
    assert records[0]['start'] == 7
    assert records[0]['spans']['status'] == 'unavailable'
    assert '_run_full_attention_prefill_layer_aotriton' not in vars(runner)
