"""Target engagement within correlated trace coverage, not speedup prediction."""
from .rules import finding


def target_activity(trace, target):
    if not isinstance(target, str) or not target.strip():
        raise ValueError('target kernel must be a nonempty exact symbol')
    kernels = trace.get('kernels', [])
    durations = [k.get('summed_duration_ns') for k in kernels]
    known = bool(kernels) and all(type(v) is int and v >= 0 for v in durations)
    total = sum(durations) if known else None
    matches = [k for k in kernels if k['name'] == target]
    selected = sum(k['summed_duration_ns'] for k in matches) if known else None
    findings = []
    if kernels and not matches:
        findings.append(finding('PERF012', 'Target symbol was not observed among correlated dispatches; verify route engagement before tuning.',
                                {'target': target}, confidence='heuristic'))
    return {'target': target, 'status': 'observed' if matches and known else 'unknown',
            'summed_duration_ns': selected, 'total_summed_duration_ns': total,
            'activity_share': selected / total if total else None,
            'scope': 'Exact symbol within correlated trace only; activity share is not wall-time share or a speedup bound.',
            'findings': findings}
