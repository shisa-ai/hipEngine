"""Validate the 32/64-token Hy4 prefill comparison against the saved baseline."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ENGINE = 'hy4-prefill-width64-ab'
WIDTHS = {'rows32': 32, 'rows64': 64}
PHASES = ('prefill', 'decode', 'wall')


def verify(run, reference):
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-singleton-head-ab'
    assert reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 33)
    results = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('rows32', 0), ('rows64', 0), ('rows64', 1), ('rows32', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'implicit']
        assert len(controls) == 2
        fields = ('output_ids', 'prefill_logits_sha256', 'logits_sha256')
        baseline = controls[0]
        for k in ('dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[k] == baseline[k] for r in rows + controls), (name, k)
        for row in rows:
            width = WIDTHS[row['arm']]
            full, tail = divmod(depth, width)
            assert row['chunk_sizes'] == [width] * full + ([tail] if tail else [])
            assert row['prefill_rows'] == width and len(row['output_ids']) == run['outputs']
            assert all(len(bytes.fromhex(row[k])) == 32 for k in fields[1:])
            assert all(isfinite(row[f'{p}_s']) and row[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        assert all(r[k] == baseline[k] for r in rows + controls
                   if r['arm'] != 'rows64' for k in fields), name
        wide = [r for r in rows if r['arm'] == 'rows64']
        assert all(wide[0][k] == wide[1][k] for k in fields), (name, 'nondeterministic candidate')
        ratios = {}
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        for phase in PHASES:
            field = f'{phase}_s'
            times = {arm: median(p[arm][field] for p in pairs) for arm in WIDTHS}
            ratios[phase] = dict(median_s=times, speedup=times['rows32'] / times['rows64'],
                                 paired_speedup=[p['rows32'][field] / p['rows64'][field] for p in pairs])
        exact = {k: wide[0][k] == baseline[k] for k in fields}
        results.append(dict(case=name, depth=depth, exact=exact,
                            chunks={r['arm']: r['chunk_sizes'] for r in rows}, **ratios))
    full_parity = all(all(r['exact'].values()) for r in results)
    if full_parity:
        assert run['status'] == 'complete'
    else:
        # The harness publishes all raw rows before its exact cross-arm check.
        assert run['status'] == 'failed' and 'digests differ' in run['error']
    return dict(cases=results, full_parity=full_parity,
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in results) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in results for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('singleton_report', type=Path)
    args = parser.parse_args()
    reference = json.loads(args.singleton_report.read_bytes())['initial']
    print(json.dumps(verify(json.loads(args.run.read_bytes()), reference), indent=2))
