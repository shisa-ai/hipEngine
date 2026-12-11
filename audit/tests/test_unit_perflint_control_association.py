"""Complete control association is distinct from partial diagnostic checks."""
from dataclasses import asdict

from hipengine.benchmark.control_capture import RowControlPrimitives, derive_control_record
from audit.hipaudit.perflint.control_association import associate_controls


def test_complete_partial_mismatched_and_missing_controls():
    record = asdict(derive_control_record(RowControlPrimitives(
        scenario_id='s', scenario_step=0, request_id='r', input_token_id=2,
        position=3, context_length=4, route_top_k=1, graph_bucket='eager', rng_seed=0)))
    # Synthetic complete records test matching, not observation authenticity.
    observed = [[record]]
    assert associate_controls(observed, [[dict(record)]])['status'] == 'matched'
    changed = dict(record, kv_base_offset=8)
    assert associate_controls([[record], [changed]], [[changed], [record]],
                              observed_logits=['a', 'b'], scored_logits=['a', 'b'])['status'] == 'mismatch'
    assert associate_controls([[record], [changed]], [[changed], [record]],
                              observed_logits=['a', 'b'], scored_logits=['b', 'a'])['status'] == 'matched'
    assert associate_controls(observed, [[record]],
                              observed_logits=[None], scored_logits=['a'])['status'] == 'unknown'
    assert associate_controls(observed, [[changed]])['status'] == 'mismatch'
    partial = dict(record)
    partial.pop('rng_counter')
    assert associate_controls([[partial]], [[record]])['status'] == 'unknown'
    assert associate_controls([], [])['status'] == 'unknown'
    assert associate_controls(observed, [[record], [record]])['status'] == 'unknown'
    assert associate_controls([[record, record]], [[record, record]])['status'] == 'unknown'
