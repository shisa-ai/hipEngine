"""Verify and summarize the Hy4 dense Q8_0 pipeline replay."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('parent', 'checked', 'rows8')


def verify(run, reference):
    def key(row):
        return row['case'], row['depth'], row['matrix']

    assert run['control_ids'] == reference['control_ids']
    old = {key(r): r for r in reference['rows']}
    assert len(old) == len(run['rows']) == 48
    assert {key(r) for r in run['rows']} == old.keys()
    matches = 0
    summary = {arm: {} for arm in ARMS[1:]}
    for r in run['rows']:
        saved = old[key(r)]
        assert r['shape'] == saved['shape'] and r['rows'] == saved['rows'] == 32
        assert len(bytes.fromhex(r['operand_sha256'])) == 32
        matches += r['operand_sha256'] == saved['operand_sha256']
        role = r['matrix'].split('.')[2]
        errors, samples = r['errors'], r['samples_ns']
        assert set(errors) == set(samples) == set(ARMS)
        for arm in ARMS:
            e, times = errors[arm], samples[arm]
            assert len(times) == 12 and all(type(t) is int and t > 0 for t in times)
            assert len(bytes.fromhex(e['output_sha256'])) == 32
            assert all(isfinite(e[m]) and e[m] >= 0 for m in ('max_abs', 'relative_l2'))
            exact = e['output_sha256'] == errors['parent']['output_sha256']
            assert e['exact'] is exact
            if exact:
                assert e['max_abs'] == e['relative_l2'] == 0
            if arm in ('parent', 'checked'):
                assert exact
            if arm != 'parent':
                ratio = median(samples['parent']) / median(times)
                assert isclose(ratio, r['speedup'][arm], rel_tol=1e-12)
                summary[arm].setdefault(role, []).append((ratio, exact, e['relative_l2']))
    for by_role in summary.values():
        assert len(by_role) == 4 and all(len(rows) == 12 for rows in by_role.values())
        for role, rows in by_role.items():
            by_role[role] = dict(speedup=geometric_mean(r for r, _, _ in rows),
                                 wins=sum(r > 1 for r, _, _ in rows),
                                 exact=sum(exact for _, exact, _ in rows),
                                 max_relative_l2=max(e for _, _, e in rows))
    return dict(operands=48, historical_operand_matches=matches, by_arm=summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('run', 'reference'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())),
                     indent=2, allow_nan=False))
