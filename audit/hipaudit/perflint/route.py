"""Bounded sampler-route diagnostics from existing service-proof inputs."""
import math

from .rules import finding


def sampling_route(record, *, label):
    if label not in {'host', 'native'}:
        raise ValueError('sampling label must be host or native')
    result = {'schema_version': 1, 'kind': 'perflint_sampling_route',
              'status': 'unknown', 'findings': [], 'gate': None,
              'eligible_for_performance_claim': False,
              'scope': 'Supplied service-proof sampler arm only; not kernel-symbol reachability or binding to a census.',
              'limitations': ['Counters depend on the producer and measurement window; no independent provenance is inferred.']}
    if not isinstance(record, dict) or record.get('enabled') is not True:
        result['reason'] = 'sampling arm absent or not enabled'
        return result
    delta = record.get('route_delta')
    if (record.get('route_counter') != f'{label}_sampler_requests'
            or type(delta) not in (int, float) or not math.isfinite(delta) or delta < 0):
        result['reason'] = 'matching finite nonnegative route counter unavailable'
        return result
    from scripts.gguf_p6e_cancel_refill_proof import _evaluate_sampling_gate
    gate = _evaluate_sampling_gate(record, label=label)
    result.update(status='observed', gate=gate)
    if delta < 1:
        result['findings'].append(finding(
            'PERF025', 'Requested sampler was not exercised according to the service-proof route counter; inspect request options and resolved route.',
            {'label': label, 'route_counter': gate['route_counter'], 'route_delta': delta},
            confidence='heuristic'))
    return result
