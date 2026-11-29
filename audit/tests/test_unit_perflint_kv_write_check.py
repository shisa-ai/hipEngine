"""BF16 append positions differ from attention read lengths."""
from audit.hipaudit.perflint.kv_write_probe import check_kv_writes


def sample(position=17):
    return [{'phase': 'decode', 'position': 17, 'kv_write_calls': [{
        'wrapper': 'qwen35_write_paged_kv_mixed_value_bf16_spans', 'status': 'submitted',
        'spans': {'spans_mode': 'uniform', 'span_role': 'decode', 'tensors': {
            'live_counts': {'status': 'observed', 'values': [position]}}}}]}]


def test_append_position_bad_repaired_and_unknown():
    assert check_kv_writes(sample(18))['status'] == 'failed'
    assert check_kv_writes(sample())['status'] == 'passed'
    assert check_kv_writes([])['status'] == 'unknown'
    rows = sample()
    rows[0]['kv_write_calls'][0]['spans']['tensors'] = {}
    assert check_kv_writes(rows)['status'] == 'unknown'
    rows[0]['kv_write_calls'][0]['status'] = 'raised'
    assert check_kv_writes(rows)['status'] == 'failed'
