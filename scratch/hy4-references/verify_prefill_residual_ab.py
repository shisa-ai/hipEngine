"""Check Hy4 residual-scratch A/B parity, dispatch coverage, and paired timing."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ENGINE = 'hy4-prefill-residual-ab'
ARMS = ('allocate', 'reuse')
PHASES = ('prefill', 'decode', 'wall')


def verify(run, reference):
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-prefill-width64-ab'
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 33)
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('allocate', 0), ('reuse', 0), ('reuse', 1), ('allocate', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'rows32']
        assert len(controls) == 2
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[key] == controls[0][key] for r in rows + controls), (name, key)
        assert len(controls[0]['output_ids']) == run['outputs']
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][key])) == 32
        chunks, tail = divmod(depth, 32)
        updates = 2 * 42 * (chunks + (tail > 1))
        for row in rows:
            assert row['prefill_rows'] == 32
            assert row['residual_calls'] == updates and row['residual_fallbacks'] == 0
            assert row['scratch_bytes'] == (32 * 4 * 3072 * 4 if row['arm'] == 'reuse' else 0)
            assert all(isfinite(row[f'{phase}_s']) and row[f'{phase}_s'] > 0 for phase in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        result = dict(case=name, depth=depth, residual_updates=updates)
        for phase in PHASES:
            field = f'{phase}_s'
            times = {arm: median(pair[arm][field] for pair in pairs) for arm in ARMS}
            result[phase] = dict(median_s=times, speedup=times['allocate'] / times['reuse'],
                                 paired_speedup=[p['allocate'][field] / p['reuse'][field] for p in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in cases) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in cases for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('width_report', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.width_report.read_bytes())), indent=2))
