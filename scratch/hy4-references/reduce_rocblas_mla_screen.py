"""Verify coverage and summarize the Hy4 FP32 rocBLAS attention screen."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from rocblas_mla_screen import LAYERS, POSITIONS, REPEATS


def summarize(screen, reference):
    assert screen['rocblas_version']
    cases = {c['id'] for c in reference['cases']
             if c['id'] in ('general_en_plan-p512', 'mixed_ja_en_review-p512') and len(c['tokens']) == 512}
    assert len(cases) == 2 and screen['controls'].keys() == cases
    for case, ids in screen['controls'].items():
        assert len(ids) == 3
        assert {tuple(r['output_ids'][:3]) for run in reference['runs']
                for r in run['rows'] if r['case'] == case} == {tuple(ids)}
    rows = screen['rows']
    expected = {(case, position, layer) for case in cases for position in POSITIONS for layer in LAYERS}
    assert len(rows) == len(expected)
    assert {(r['case'], r['position'], r['layer']) for r in rows} == expected
    for row in rows:
        tokens, heads, hidden = row['query_shape']
        keys, stride = row['key_shape']
        rank = row['latent_rank']
        assert (tokens, hidden, stride, rank) == (32, 576, 576, 512)
        assert heads == (64 if row['layer'] == 20 else 32)
        assert keys == row['position'] + tokens
        assert row['h2d_bytes'] == 4 * (tokens * heads * hidden + keys * hidden + tokens * heads * keys)
        assert row['d2h_bytes'] == 4 * tokens * heads * (keys + rank)
        assert all(len(bytes.fromhex(row[key])) == 32 for key in
                   ('operand_sha256', 'host_output_sha256', 'rocblas_output_sha256'))
        assert 0 <= row['rms'] <= row['max_abs'] and isfinite(row['max_abs'])
        samples = row['samples_ns']
        assert samples.keys() == {'host', 'rocblas'}
        assert all(len(ts) == REPEATS and all(type(t) is int and t > 0 for t in ts) for ts in samples.values())
        assert row['speedup'] == median(samples['host']) / median(samples['rocblas'])

    def rates(group):
        ratios = [r['speedup'] for r in group]
        return dict(samples=len(ratios), wins=sum(r > 1 for r in ratios), speedup=geometric_mean(ratios),
                    min_speedup=min(ratios), max_speedup=max(ratios))

    return dict(controls=len(cases), overall=rates(rows),
                by_position={p: rates([r for r in rows if r['position'] == p]) for p in POSITIONS},
                bitwise_matches=sum(r['host_output_sha256'] == r['rocblas_output_sha256'] for r in rows),
                max_abs=max(r['max_abs'] for r in rows), max_rms=max(r['rms'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.screen.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
