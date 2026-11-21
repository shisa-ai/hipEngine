"""Validate paired real-operand Hy4 host attention screens at two BLAS settings."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('serial', 'workers2', 'workers4')
DEPTHS = (0, 224, 480)
LAYERS = (0, 1, 20, 41)
CASES = ('general_en_plan-p512', 'mixed_ja_en_review-p512')
CAPS = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'GOTO_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')


def verify(result, previous):
    assert result['controls'] == previous['controls'] and result['cpus'] == previous['cpus']
    rows = {(r['case'], r['depth'], r['layer']): r for r in result['rows']}
    assert len(rows) == len(result['rows']) == 24
    assert set(rows) == {(case, depth, layer) for case in CASES for depth in DEPTHS for layer in LAYERS}
    for (_, depth, _), row in rows.items():
        assert row['lengths'] == list(range(depth + 1, depth + 33)) and row['heads'] in (32, 64)
        assert all(len(bytes.fromhex(row[k])) == 32 for k in ('input_sha256', 'output_sha256'))
        times = row['samples_ns']
        assert set(times) == set(ARMS)
        assert all(len(values) == 6 and all(isfinite(v) and v > 0 for v in values) for values in times.values())
        assert row['speedup'] == {a: median(times['serial']) / median(times[a]) for a in ARMS[1:]}
    return rows


def summarize(uncapped, capped, previous):
    assert uncapped['blas_caps'] == dict.fromkeys(CAPS)
    assert capped['blas_caps'] == dict.fromkeys(CAPS) | {key: '1' for key in CAPS[:2]}
    assert uncapped['numpy'] == capped['numpy']
    by_mode = {mode: verify(result, previous) for mode, result in [('uncapped', uncapped), ('capped', capped)]}
    old = verify(previous, previous)
    summaries = {}
    for mode, rows in by_mode.items():
        peer = old if mode == 'capped' else by_mode['capped']
        summaries[mode] = {
            'matched_input_hashes': sum(rows[key]['input_sha256'] == peer[key]['input_sha256'] for key in rows),
            'matched_output_hashes': sum(rows[key]['output_sha256'] == peer[key]['output_sha256'] for key in rows),
            'by_depth': {},
        }
        for depth in DEPTHS:
            selected = [row for (_, offset, _), row in rows.items() if offset == depth]
            summaries[mode]['by_depth'][depth] = {}
            for arm in ARMS[1:]:
                rates = [row['speedup'][arm] for row in selected]
                summaries[mode]['by_depth'][depth][arm] = dict(speedup=geometric_mean(rates),
                                                               wins=sum(r > 1 for r in rates), count=len(rates),
                                                               min_speedup=min(rates))
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('uncapped', 'capped', 'previous'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(*(json.loads(path.read_bytes()) for path in vars(args).values())), indent=2))
