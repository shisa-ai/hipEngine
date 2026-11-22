"""Validate the Hy4 value-only rocBLAS screen against the full-offload operands."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from rocblas_mla_screen import LAYERS, POSITIONS, REPEATS


def summarize(screen, reference):
    assert screen['rocblas_version'] == reference['rocblas_version']
    assert screen['controls'] == reference['controls'] and len(screen['controls']) == 2

    def key(r):
        return r['case'], r['position'], r['layer']

    prior = {key(row): row for row in reference['rows']}
    rows = screen['rows']
    expected = {(c, p, layer) for c in screen['controls'] for p in POSITIONS for layer in LAYERS}
    assert len(rows) == len(prior) == len(expected) == 24
    assert {key(r) for r in rows} == prior.keys() == expected
    for r in rows:
        base = prior[key(r)]
        assert all(r[k] == base[k] for k in ('query_shape', 'key_shape', 'latent_rank',
                                              'operand_sha256', 'host_output_sha256'))
        tokens, heads, hidden = r['query_shape']
        keys, stride = r['key_shape']
        rank = r['latent_rank']
        assert (tokens, hidden, stride, rank, keys) == (32, 576, 576, 512, r['position'] + 32)
        assert r['h2d_bytes'] == 4 * keys * (hidden + tokens * heads)
        assert r['d2h_bytes'] == 4 * tokens * heads * rank
        assert len(bytes.fromhex(r['rocblas_output_sha256'])) == 32
        assert 0 <= r['rms'] <= r['max_abs'] and isfinite(r['max_abs'])
        samples = r['samples_ns']
        assert set(samples) == {'host', 'rocblas'}
        assert all(len(ts) == REPEATS and all(type(t) is int and t > 0 for t in ts) for ts in samples.values())
        assert r['speedup'] == median(samples['host']) / median(samples['rocblas'])

    def compare(group):
        ratios = [r['speedup'] for r in group]
        return dict(speedup=geometric_mean(ratios), wins=sum(x > 1 for x in ratios), count=len(ratios))

    return dict(overall=compare(rows), by_position={p: compare([r for r in rows if r['position'] == p])
                                                     for p in POSITIONS},
                max_abs=max(r['max_abs'] for r in rows), max_rms=max(r['rms'] for r in rows),
                bitwise_matches=sum(r['rocblas_output_sha256'] == r['host_output_sha256'] for r in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.screen.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
