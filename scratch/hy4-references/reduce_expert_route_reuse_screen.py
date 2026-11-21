"""Verify Hy4 expert route-reuse timings and measured transfer counts."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median


ARMS = ('restage', 'reuse')
POSITIONS = (0, 256, 544, 577)
LAYERS = (1, 21, 41)


def summarize(screen, reference):
    cases = {c['id'] for c in reference['cases'] if len(c['tokens']) == 577}
    assert len(cases) == 2 and set(screen['controls']) == cases
    for case, ids in screen['controls'].items():
        assert len(ids) == 2
        assert {tuple(r['output_ids'][:2]) for r in reference['rows'] if r['case'] == case} == {tuple(ids)}
    rows = screen['rows']
    expected = {(case, pos, layer) for case in cases for pos in POSITIONS for layer in LAYERS}
    assert len(rows) == len(expected)
    assert {(r['case'], r['position'], r['layer']) for r in rows} == expected
    for row in rows:
        width = 1 if row['position'] == 577 else 32
        assert row['width'] == width
        routes, pairs = row['route_count'], row['pair_count']
        assert routes > 0 and routes % width == 0
        assert pairs == 0 or width == 32 and (routes + 1) // 2 <= pairs < routes
        assert len(bytes.fromhex(row['output_sha256'])) == 32
        assert set(row['traffic']) == set(row['samples_ns']) == set(ARMS)
        for arm, n in zip(ARMS, (2, 1), strict=True):
            traffic = row['traffic'][arm]
            assert traffic['copies'] == {'HOST_TO_DEVICE': 3 + n, 'DEVICE_TO_HOST': 2}
            assert traffic['route_upload_bytes'] == [12 * pairs if pairs else 8 * routes] * n
            times = row['samples_ns'][arm]
            assert len(times) == 10 and all(isfinite(t) and t > 0 for t in times)
        assert row['speedup'] == median(row['samples_ns']['restage']) / median(row['samples_ns']['reuse'])
    totals = {}
    for width in (1, 32):
        sample = [row for row in rows if row['width'] == width]
        rates = [r['speedup'] for r in sample]
        totals[width] = dict(count=len(sample), wins=sum(s > 1 for s in rates),
                             geomean_speedup=geometric_mean(rates), min_speedup=min(rates),
                             max_speedup=max(rates), paired_route_maps=sum(r['pair_count'] > 0 for r in sample))
    return dict(by_width=totals, verified_controls=len(cases), verified_transfer_counts=len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.screen.read_bytes()), json.loads(args.reference.read_bytes())),
                     indent=2))
