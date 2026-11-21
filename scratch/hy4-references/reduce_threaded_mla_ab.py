"""Verify and summarize the paired public Hy4 threaded attention timing run."""
import argparse
from collections import Counter
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('serial', 'workers4')
DEPTHS = (97, 289, 545)
PROMPTS = ('code_merge_intervals', 'mixed_ja_en_review')
PHASES = ('prefill', 'decode', 'wall')


def summarize(run, reference):
    assert run['status'] == 'complete' and run['engine'] == 'threaded-mla-ab'
    assert run['context'] == 1024 and run['outputs'] == 5 and len(run['rows']) == 24
    assert run['power_at_start'] == run['power_at_end']
    control = reference['runs']['32']
    for key in ('host', 'kernel', 'backend', 'hipcc', 'environment', 'quant', 'kv',
                'concurrency', 'model_shards', 'prompt_fixture_sha256'):
        assert run[key] == control[key], key
    assert [(c['id'], len(c['tokens'])) for c in run['cases']] == [
        (f'{prompt}-p{depth}', depth) for prompt in PROMPTS for depth in DEPTHS
    ]
    summaries = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        prompt = name.rsplit('-p', 1)[0]
        anchor, = [c for c in reference['cases'] if c['id'] == f'{prompt}-p512']
        n = min(depth, 512)
        assert case['tokens'][:n] == anchor['tokens'][:n] and case['category'] == anchor['category']
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [(ARMS[0], 0), (ARMS[1], 0), (ARMS[1], 1), (ARMS[0], 1)]
        ids, digest = next(iter({(tuple(r['output_ids']), r['logits_sha256']) for r in rows}))
        assert len(ids) == 5 and len(bytes.fromhex(digest)) == 32
        for row in rows:
            assert (tuple(row['output_ids']), row['logits_sha256']) == (ids, digest)
            assert row['prefill_rows'] == 32
            for key in ('dense_tiles', 'selected_tiles', 'selected_codecs'):
                assert row[key] == rows[0][key]
            assert all(isfinite(row[f'{p}_s']) and row[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
            count = Counter(short=42 * min(4, depth // 32))
            if depth > 128:
                wrap = 30 * max(0, (depth - 512) // 32)
                count['wrap'] = wrap
                count['eligible' if row['arm'] == 'serial' else 'threaded'] = 42 * (depth // 32 - 4) - wrap
            assert row['paths'] == +count, (name, row['arm'], row['paths'], count)
        summary = dict(case=name, tokens=depth, threaded_layer_chunks=rows[1]['paths'].get('threaded', 0))
        for phase in PHASES:
            medians = {arm: median(r[f'{phase}_s'] for r in rows if r['arm'] == arm) for arm in ARMS}
            pairs = [{r['arm']: r[f'{phase}_s'] for r in rows if r['repeat'] == i} for i in range(2)]
            summary[phase] = dict(median_s=medians, speedup=medians[ARMS[0]] / medians[ARMS[1]],
                                  paired_speedup=[p[ARMS[0]] / p[ARMS[1]] for p in pairs])
        summaries.append(summary)
    return dict(cases=summaries, exact_output_and_logits_count=len(run['rows']),
                geomean_by_depth={d: {p: geometric_mean(r[p]['speedup'] for r in summaries if r['tokens'] == d)
                                      for p in PHASES} for d in DEPTHS},
                geomean_active={p: geometric_mean(r[p]['speedup'] for r in summaries if r['threaded_layer_chunks'])
                               for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
