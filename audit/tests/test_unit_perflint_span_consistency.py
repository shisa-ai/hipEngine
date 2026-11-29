"""Actual device metadata is checked, absent metadata is not a pass."""
import copy

from audit.hipaudit.perflint.device_controls import check_span_rows


def row():
    return {'context_length': 17, 'state': {
        'kv_layout': {'request_block_ids': [4], 'pool_storage_layout': 'global-arbitrary-pages:g1'},
        'device_spans': {'spans_mode': 'uniform', 'tensors': {
            'base_offsets': {'status': 'observed', 'values': [4]},
            'live_counts': {'status': 'observed', 'values': [17]}}}}}


def test_matches_and_mutated_context_and_page():
    good = row()
    assert check_span_rows([good])['status'] == 'passed'
    for field in ('base_offsets', 'live_counts'):
        bad = copy.deepcopy(good)
        bad['state']['device_spans']['tensors'][field]['values'] = [99]
        assert check_span_rows([bad])['status'] == 'failed'


def test_missing_and_other_layout_are_unknown():
    assert check_span_rows([{'state': {}}])['status'] == 'unknown'
    other = row(); other['state']['device_spans']['spans_mode'] = 'sliding_ring'
    assert check_span_rows([other])['status'] == 'unknown'
    assert check_span_rows([])['status'] == 'unknown'
