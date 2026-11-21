"""Verify public Hy4 feed-forward grouping dispatch and paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('current', 'grouped')
PHASES = ('prefill', 'decode', 'wall')


def summarize(run, reference):
    assert run['status'] == 'complete' and run['engine'] == 'hy4-ffn-input-group-ab'
    assert run['outputs'] == 9 and len(run['rows']) == 16
    assert run['cases'] == reference['cases'] and len(run['cases']) == 4
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end']
    order = [(ARMS[0], 0), (ARMS[1], 0), (ARMS[1], 1), (ARMS[0], 1)]
    summaries = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (129, 513) and depth % 32 == 1
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == order
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'pairrows']
        expected_ids, = {tuple(r['output_ids'][:run['outputs']]) for r in controls}
        digest, = {r['logits_sha256'] for r in rows}
        assert len(digest) == 64 and len(bytes.fromhex(digest)) == 32
        counts = {'32': 41 * (depth // 32), '1': 41 * run['outputs']}
        for row in rows:
            assert tuple(row['output_ids']) == expected_ids and len(row['output_ids']) == run['outputs']
            assert row['ffn_by_width'] == counts
            assert row['grouped_by_width'] == (counts if row['arm'] == ARMS[1] else {})
            for key in ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs'):
                assert row[key] == controls[0][key], (name, key)
            assert all(isfinite(row[f'{p}_s']) and row[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        item = dict(case=name, grouped_by_width=counts)
        for phase in PHASES:
            times = {arm: median(row[f'{phase}_s'] for row in rows if row['arm'] == arm) for arm in ARMS}
            pairs = [{r['arm']: r[f'{phase}_s'] for r in rows if r['repeat'] == i} for i in range(2)]
            item[phase] = dict(median_s=times, speedup=times[ARMS[0]] / times[ARMS[1]],
                               paired_speedup=[p[ARMS[0]] / p[ARMS[1]] for p in pairs])
        summaries.append(item)
    return dict(cases=summaries, exact_output_and_logits_count=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in summaries) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
