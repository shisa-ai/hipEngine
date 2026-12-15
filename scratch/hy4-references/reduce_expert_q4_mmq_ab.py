"""Verify the public compact Q4_K dispatch and summarize its paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('fp32', 'mmq_k32')


def summarize(run, reference):
    assert run['status'] == 'complete' and run['engine'] == 'expert-q4-mmq-ab'
    assert run['outputs'] == 5 and len(run['rows']) == 16
    assert run['cases'] == reference['cases'] and len(run['cases']) == 4
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency',
                'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end']
    cases = []
    order = [(ARMS[0], 0), (ARMS[1], 0), (ARMS[1], 1), (ARMS[0], 1)]
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (129, 513)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == order
        expected, = {tuple(r['output_ids'][:5]) for r in reference['rows'] if r['case'] == name}
        control = next(r for r in reference['rows'] if r['case'] == name and r['arm'] == 'pairrows')
        full, tail = divmod(depth, 32)
        for row in rows:
            assert len(row['output_ids']) == 5 and len(bytes.fromhex(row['logits_sha256'])) == 32
            assert row['full_gate_up_calls'] == full * 41
            assert row['other_gate_up_calls'] == (4 + bool(tail)) * 41
            assert row['compact_gate_up_calls'] == (full * 41 if row['arm'] == ARMS[1] else 0)
            for key in ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs'):
                assert row[key] == control[key], (name, row['arm'], key)
            for key in ('prefill_s', 'decode_s', 'wall_s'):
                assert isfinite(row[key]) and row[key] > 0
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], 4 / row['decode_s'], rel_tol=1e-9)
        replay = {}
        for arm in ARMS:
            (ids, digest), = {(tuple(row['output_ids']), row['logits_sha256']) for row in rows if row['arm'] == arm}
            replay[arm] = (ids, digest)
        assert replay[ARMS[0]][0] == expected
        first_difference = next((i for i, (a, b) in enumerate(zip(replay[ARMS[0]][0], replay[ARMS[1]][0], strict=True))
                                 if a != b), None)
        result = dict(case=name, first_difference=first_difference, logit_hash_match=replay[ARMS[0]][1] == replay[ARMS[1]][1])
        for phase in ('prefill', 'decode', 'wall'):
            times = {arm: median(row[f'{phase}_s'] for row in rows if row['arm'] == arm) for arm in ARMS}
            result[phase] = dict(median_s=times, speedup=times[ARMS[0]] / times[ARMS[1]])
        cases.append(result)
    return dict(cases=cases, geomean_speedup={phase: geometric_mean(r[phase]['speedup'] for r in cases)
                                             for phase in ('prefill', 'decode', 'wall')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
