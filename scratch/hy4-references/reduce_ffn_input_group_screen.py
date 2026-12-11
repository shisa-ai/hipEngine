"""Validate and summarize the paired real-operand Hy4 FFN staging screen."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

LAYERS = (1, 21, 41)
POSITIONS = (0, 256, 544, 577)
ARMS = ('current', 'grouped')


def summarize(screen, reference):
    cases = {c['id'] for c in reference['cases'] if len(c['tokens']) == 577}
    assert len(cases) == 2 and set(screen['controls']) == cases
    for case, ids in screen['controls'].items():
        assert len(ids) == 2
        assert {tuple(r['output_ids'][:2]) for r in reference['rows'] if r['case'] == case} == {tuple(ids)}
    rows = screen['rows']
    expected = {(c, p, i) for c in cases for p in POSITIONS for i in LAYERS}
    assert len(rows) == len(expected)
    assert {(r['case'], r['position'], r['layer']) for r in rows} == expected
    for row in rows:
        width = 1 if row['position'] == 577 else 32
        assert row['width'] == width
        assert all(len(bytes.fromhex(row[key])) == 32 for key in ('input_sha256', 'output_sha256'))
        assert set(row['traffic']) == set(row['samples_ns']) == set(ARMS)
        for arm, n in zip(ARMS, (2, 1), strict=True):
            traffic = row['traffic'][arm]
            assert traffic['counts'] == {'HOST_TO_DEVICE': n, 'DEVICE_TO_HOST': n}
            assert traffic['bytes'] == {'HOST_TO_DEVICE': n * width * 3072 * 4,
                                        'DEVICE_TO_HOST': width * 3 * 1536 * 4}
            samples = row['samples_ns'][arm]
            assert len(samples) == 10 and all(isfinite(t) and t > 0 for t in samples)
        assert row['speedup'] == median(row['samples_ns']['current']) / median(row['samples_ns']['grouped'])
    summary = {}
    for width in (1, 32):
        selection = [r for r in rows if r['width'] == width]
        speedups = [r['speedup'] for r in selection]
        summary[width] = dict(count=len(selection), wins=sum(x > 1 for x in speedups),
                              geomean_speedup=geometric_mean(speedups), min_speedup=min(speedups),
                              max_speedup=max(speedups))
    return dict(by_width=summary, verified_controls=len(cases), verified_transfer_counts=len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.screen.read_bytes()), json.loads(args.reference.read_bytes())),
                     indent=2))
