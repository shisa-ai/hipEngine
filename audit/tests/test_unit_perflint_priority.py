"""Activity fractions never claim critical-path benefit."""
from audit.hipaudit.perflint.priority import target_activity


def test_absent_target_repair_and_missing_trace_control():
    trace = {'kernels': [{'name': 'actual', 'summed_duration_ns': 30},
                         {'name': 'other', 'summed_duration_ns': 70}]}
    bad = target_activity(trace, 'wrong')
    assert bad['findings'][0]['rule_id'] == 'PERF012'
    fixed = target_activity(trace, 'actual')
    assert fixed['activity_share'] == 0.3
    assert fixed['status'] == 'observed' and not fixed['findings']
    unknown = target_activity({'kernels': []}, 'actual')
    assert unknown['activity_share'] is None and not unknown['findings']
    assert unknown['status'] == 'unknown'
    trace['kernels'][0].pop('summed_duration_ns')
    assert target_activity(trace, 'actual')['activity_share'] is None
