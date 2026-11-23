"""Verify the Hy4 resident query replay's operand coverage and copy plans."""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

from resident_query_screen import ARMS, LAYERS, OFFSETS, SAMPLES


def verify(run, reference):
    ids = {c['id'] for c in reference['cases'] if len(c['tokens']) == 545}
    assert len(ids) == 2
    assert set(run['controls']) == ids
    for case in ids:
        expected, = {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case}
        assert tuple(run['controls'][case]) == expected
    coverage = {(case, offset, layer) for case in ids for offset in OFFSETS for layer in LAYERS}
    rows = run['rows']
    assert len(rows) == len(coverage)
    assert {(r['case'], r['offset'], r['layer']) for r in rows} == coverage
    assert len(bytes.fromhex(run['candidate_sha256'])) == 32
    for row in rows:
        heads = 64 if row['layer'] == 20 else 32
        assert row['qr_shape'] == [32, 1024]
        assert row['q_shape'] == [32, heads, 256]
        assert row['projected_shape'] == [32, heads, 512]
        for field in ('qr_sha256', 'projected_sha256', 'rope_input_sha256', 'query_sha256'):
            assert len(bytes.fromhex(row[field])) == 32
        upload, download = 'HOST_TO_DEVICE', 'DEVICE_TO_HOST'
        count = 32 * heads * 4
        first = [upload, 32 * 1024 * 4]
        assert row['copies'] == {
            'host': [first, [download, count * 256], [upload, count * 192], [download, count * 512]],
            'resident': [first, [download, count * (512 + 64)]],
        }
        samples = row['samples_ns']
        assert set(samples) == set(ARMS)
        assert all(len(v) == SAMPLES and all(type(n) is int and n > 0 for n in v) for v in samples.values())
        assert isclose(row['speedup'], median(samples['host']) / median(samples['resident']))

    def summarize(group):
        return dict(operands=len(group), speedup=geometric_mean(r['speedup'] for r in group),
                    wins=sum(r['speedup'] > 1 for r in group))

    return dict(exact_operands=len(rows), overall=summarize(rows),
                by_heads={h: summarize([r for r in rows if r['q_shape'][1] == h]) for h in (32, 64)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(*(json.loads(p.read_bytes()) for p in (args.run, args.reference))),
                     indent=2, allow_nan=False))
