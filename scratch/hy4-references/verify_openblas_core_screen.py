"""Check the two OpenBLAS kernels on identical captured Hy4 attention inputs."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from openblas_core_screen import CORES, REPEATS


def verify(capture, runs, reference):
    assert capture['controls'] == reference['controls'] and len(capture['controls']) == 2
    assert capture['blas_caps'] == reference['blas_caps'] and capture['numpy'] == reference['numpy']
    assert [run['core'] for run in runs] == [*CORES, *CORES[::-1]]

    def key(row):
        return row['case'], row['depth'], row['layer']

    saved = {key(row): row for row in reference['rows']}
    assert len(capture['rows']) == len(saved) == 24 and {key(row) for row in capture['rows']} == saved.keys()
    assert all(len(run['rows']) == 24 and {key(row) for row in run['rows']} == saved.keys() for run in runs)
    tables = [{key(row): row for row in run['rows']} for run in runs]
    results = []
    for row in capture['rows']:
        identity = key(row)
        for field in ('heads', 'lengths', 'input_sha256', 'output_sha256'):
            assert row[field] == saved[identity][field], (identity, field)
        a, b, c, d = [table[identity] for table in tables]
        for replay in (a, b, c, d):
            assert len(bytes.fromhex(replay['output_sha256'])) == 32
            ns = replay['samples_ns']
            assert len(ns) == REPEATS and all(type(n) is int and n > 0 for n in ns)
            assert isfinite(replay['max_abs']) and replay['max_abs'] >= 0
        assert a['output_sha256'] == d['output_sha256'] == row['output_sha256']
        assert a['max_abs'] == d['max_abs'] == 0
        assert b['output_sha256'] == c['output_sha256'] and b['max_abs'] == c['max_abs']
        ratios = [median(x['samples_ns']) / median(y['samples_ns']) for x, y in ((a, b), (d, c))]
        results.append(dict(depth=row['depth'], speedup=geometric_mean(ratios), pair_speedups=ratios,
                            exact=b['output_sha256'] == a['output_sha256'], max_abs=b['max_abs']))

    def summarize(rows):
        return dict(count=len(rows), speedup=geometric_mean(row['speedup'] for row in rows),
                    chunk_wins=sum(row['speedup'] > 1 for row in rows),
                    pair_wins=sum(r > 1 for row in rows for r in row['pair_speedups']),
                    exact=sum(row['exact'] for row in rows), max_abs=max(row['max_abs'] for row in rows))

    return dict(overall=summarize(results), by_offset={
        str(depth): summarize([row for row in results if row['depth'] == depth]) for depth in (0, 224, 480)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('capture', 'sweep', 'reference'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(*(json.loads(path.read_bytes()) for path in vars(args).values())),
                     indent=2, allow_nan=False))
