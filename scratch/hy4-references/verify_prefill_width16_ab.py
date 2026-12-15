"""Verify a Hy4 chunk-width comparison, including nonexact candidates."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from prefill_width16_ab import ENGINE, WIDTHS

PHASES = ('prefill_s', 'decode_s', 'wall_s')
OUTPUTS = ('output_ids', 'prefill_logits_sha256', 'logits_sha256')


def verify(run, reference):
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-decode-fixed-ab'
    assert reference['status'] == 'complete'
    for field in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                  'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[field] == reference[field], field
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 33)
    baseline, candidate = WIDTHS
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [(baseline, 0), (candidate, 0),
                                                         (candidate, 1), (baseline, 1)]
        saved = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'unroll6']
        assert len(saved) == 2 and all(r['prefill_rows'] == WIDTHS[baseline] for r in saved)
        for field in ('dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[field] == saved[0][field] for r in rows + saved), (name, field)
        for row in rows:
            width = WIDTHS[row['arm']]
            count, tail = divmod(depth, width)
            assert row['prefill_rows'] == width and row['chunk_sizes'] == [width] * count + ([tail] if tail else [])
            assert len(row['output_ids']) == run['outputs']
            assert all(len(bytes.fromhex(row[f])) == 32 for f in OUTPUTS[1:])
            assert all(isfinite(row[f]) and row[f] > 0 for f in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        for field in OUTPUTS:
            assert all(r[field] == saved[0][field] for r in saved + [p[baseline] for p in pairs]), (name, field)
            assert pairs[0][candidate][field] == pairs[1][candidate][field], (name, field, 'nondeterministic')
        exact = {f: pairs[0][candidate][f] == saved[0][f] for f in OUTPUTS}
        result = dict(case=name, depth=depth, exact=exact, chunks={r['arm']: r['chunk_sizes'] for r in rows})
        for phase in PHASES:
            times = {arm: median(p[arm][phase] for p in pairs) for arm in WIDTHS}
            result[phase] = dict(medians=times, speedup=times[baseline] / times[candidate],
                                 paired_speedup=[p[baseline][phase] / p[candidate][phase] for p in pairs])
        cases.append(result)

    def reduce(group):
        return dict(geomean_speedup={f: geometric_mean(c[f]['speedup'] for c in group) for f in PHASES},
                    paired_wins={f: sum(x > 1 for c in group for x in c[f]['paired_speedup']) for f in PHASES})

    exact_requests = sum(2 + 2 * all(c['exact'].values()) for c in cases)
    exact_output = all(c['exact']['logits_sha256'] and c['exact']['output_ids'] for c in cases)
    if exact_output:
        assert run['status'] == 'complete'
    else:
        assert run['status'] == 'failed' and 'digests differ' in run['error']
    by_depth = {}
    for depth in (65, 545):
        group = [c for c in cases if c['depth'] == depth]
        assert len(group) == 2
        by_depth[depth] = reduce(group)
    return dict(exact_requests=exact_requests, cases=cases, by_depth=by_depth, **reduce(cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())),
                     indent=2, allow_nan=False))
