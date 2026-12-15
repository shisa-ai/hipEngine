"""Verify the Hy4 feature-major key replay and summarize by prompt offset."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from feature_major_keys_screen import ARMS, CAPACITY, REPEATS


def verify(run, reference):
    assert run['controls'] == reference['controls'] and len(run['controls']) == 2
    assert run['blas_caps'] == reference['blas_caps'] and run['numpy'] == reference['numpy']

    def key(row):
        return row['case'], row['depth'], row['layer']

    saved = {key(row): row for row in reference['rows']}
    assert len(run['rows']) == len(saved) == 24
    assert {key(row) for row in run['rows']} == saved.keys()
    for row in run['rows']:
        expected = saved[key(row)]
        for field in ('heads', 'lengths', 'input_sha256', 'output_sha256'):
            assert row[field] == expected[field], (key(row), field)
        assert row['capacity'] == CAPACITY and row['incremental_write_bytes'] == 32 * 576 * 4
        assert all(len(bytes.fromhex(row[field])) == 32 for field in ('output_sha256', 'candidate_sha256'))
        exact = row['output_sha256'] == row['candidate_sha256']
        assert row['bitwise_equal'] is exact
        assert all(isfinite(row[field]) and row[field] >= 0 for field in ('max_abs', 'rms'))
        assert row['rms'] <= row['max_abs'] and (row['max_abs'] == 0) == exact
        samples = row['samples_ns']
        assert tuple(samples) == ARMS
        assert all(len(ns) == REPEATS and all(type(n) is int and n > 0 for n in ns) for ns in samples.values())
        assert isclose(row['speedup'][ARMS[1]], median(samples[ARMS[0]]) / median(samples[ARMS[1]]), rel_tol=1e-12)

    def summarize(rows):
        ratios = [row['speedup'][ARMS[1]] for row in rows]
        return dict(speedup=geometric_mean(ratios), wins=sum(r > 1 for r in ratios),
                    exact=sum(row['bitwise_equal'] for row in rows), count=len(rows),
                    max_abs=max(row['max_abs'] for row in rows))

    return dict(overall=summarize(run['rows']), by_offset={
        str(depth): summarize([row for row in run['rows'] if row['depth'] == depth]) for depth in (0, 224, 480)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    result = verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
