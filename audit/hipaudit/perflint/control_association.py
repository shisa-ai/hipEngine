"""Exact control-record comparison, never a claim of producer authenticity."""
from dataclasses import asdict


def associate_controls(observed, scored):
    from hipengine.benchmark.execution_profiles import ControlRecord

    def normalize(samples):
        result = []
        for rows in samples:
            if not isinstance(rows, list) or not rows:
                raise ValueError('empty or missing control rows')
            records = [asdict(ControlRecord(**row)) for row in rows]
            keys = [(r['scenario_id'], r['scenario_step'], r['request_id']) for r in records]
            if len(set(keys)) != len(keys):
                raise ValueError('duplicate control row identity')
            result.append(records)
        return result

    scope = 'Exact supplied control records only; producer authenticity, numerical, isolation and task coverage are separate.'
    if not observed or not scored or len(observed) != len(scored):
        return {'status': 'unknown', 'reason': 'complete sample association unavailable', 'scope': scope}
    try:
        left, right = normalize(observed), normalize(scored)
    except (TypeError, ValueError, KeyError) as exc:
        return {'status': 'unknown', 'reason': str(exc), 'scope': scope}
    remaining = list(right)
    for rows in left:
        if rows not in remaining:
            return {'status': 'mismatch', 'scope': scope}
        remaining.remove(rows)
    return {'status': 'matched', 'scope': scope}
