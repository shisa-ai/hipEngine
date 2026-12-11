"""Validate the compact Q4_K screen against the same-route per-route screen."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('mmq_k32', 'mmq_k128')


def summarize(screen, prior, reference):
    cases = {'code_merge_intervals-p129', 'general_en_plan-p129'}
    expected = {(case, depth, layer) for case in cases for depth in (0, 64, 96) for layer in (1, 21, 41)}
    assert set(screen['control_ids']) == cases
    for case, ids in screen['control_ids'].items():
        assert len(ids) == 3
        assert {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case} == {tuple(ids)}
    rows = screen['rows']
    keys = [(r['case'], r['depth'], r['layer']) for r in rows]
    assert len(keys) == len(expected) and set(keys) == expected
    prior_rows = {(r['case'], r['depth'], r['layer']): r for r in prior['rows']}
    assert len(prior['rows']) == len(expected) and set(prior_rows) == expected
    for row, key in zip(rows, keys, strict=True):
        match = prior_rows[key]
        for field in ('shape', 'routes_shape', 'operand_sha256'):
            assert row[field] == match[field], (key, field)
        assert row['clip'] == match['clamp']
        assert row['routes_shape'] == [32, 16]
        assert 512 <= row['padded_routes'] == 32 * row['active_experts'] <= 512 * 32
        assert set(row['samples_ns']) == {'fp32', *ARMS}
        assert set(row['speedup']) == set(row['errors']) == set(ARMS)
        for samples in row['samples_ns'].values():
            assert len(samples) == 6 and all(isfinite(x) and x > 0 for x in samples)
        for arm in ARMS:
            assert row['speedup'][arm] == median(row['samples_ns']['fp32']) / median(row['samples_ns'][arm])
            assert set(row['errors'][arm]) == {'gate', 'up', 'activated'}
            for error in row['errors'][arm].values():
                assert set(error) == {'relative_l2', 'max_abs'}
                assert all(isfinite(x) and x >= 0 for x in error.values())
        assert row['errors'][ARMS[0]] == row['errors'][ARMS[1]]
    return dict(operands=len(rows), live_route_fraction={
        'overall': 512 * len(rows) / sum(r['padded_routes'] for r in rows),
        'min': min(512 / r['padded_routes'] for r in rows),
        'max': max(512 / r['padded_routes'] for r in rows),
    }, timings={arm: dict(
        geomean_speedup=geometric_mean(r['speedup'][arm] for r in rows),
        wins=sum(r['speedup'][arm] > 1 for r in rows),
        min_speedup=min(r['speedup'][arm] for r in rows),
        max_speedup=max(r['speedup'][arm] for r in rows),
        max_relative_l2={role: max(r['errors'][arm][role]['relative_l2'] for r in rows)
                         for role in ('gate', 'up', 'activated')},
    ) for arm in ARMS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'prior_screen', 'reference'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    inputs = (json.loads(p.read_bytes()) for p in (args.screen, args.prior_screen, args.reference))
    print(json.dumps(summarize(*inputs), indent=2))
