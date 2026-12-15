"""Check the Hy4 activation screen's case coverage and reduce sampled times."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median

from expert_activation_screen import ARMS, LAYERS, POSITIONS, REPEATS


def summarize(screen, reference):
    cases = {c['id'] for c in reference['cases'] if len(c['tokens']) == 577}
    assert len(cases) == 2 and cases == screen['controls'].keys()
    for case, ids in screen['controls'].items():
        assert len(ids) == 2
        assert {tuple(r['output_ids'][:2]) for r in reference['rows'] if r['case'] == case} == {tuple(ids)}
    rows = screen['rows']
    expected = {(case, pos, layer) for case in cases for pos in POSITIONS for layer in LAYERS}
    assert len(rows) == len(expected)
    assert {(r['case'], r['position'], r['layer']) for r in rows} == expected
    for row in rows:
        width, routes, channels = row['shape']
        assert width == 32 and routes > 0 and channels > 0 and row['limit'] > 0
        assert all(len(bytes.fromhex(row[k])) == 32 for k in ('operands_sha256', 'output_sha256'))
        samples = row['samples_ns']
        assert samples.keys() == set(ARMS)
        assert all(len(ts) == REPEATS and all(type(t) is int and t > 0 for t in ts) for ts in samples.values())
        assert row['speedup'] == {a: median(samples['reference']) / median(samples[a]) for a in ARMS[1:]}
    return dict(controls=len(cases), operand_sets=len(rows), arms={
        a: dict(speedup=geometric_mean(r['speedup'][a] for r in rows),
                wins=sum(r['speedup'][a] > 1 for r in rows),
                min_speedup=min(r['speedup'][a] for r in rows),
                max_speedup=max(r['speedup'][a] for r in rows)) for a in ARMS[1:]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('screen', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.screen.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
