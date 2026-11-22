"""Verify exact Hy4 gate/up request outputs and aggregate paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

# Keep the verifier usable on the shipping tree, where the diagnostic kernel
# is absent. These labels identify the persisted report schema.
ENGINE = 'hy4-dual-pairrows-ab'
ARMS = ('separate', 'dual')
PHASES = ('prefill', 'decode', 'wall')


def verify(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-singleton-head-ab'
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
            ('separate', 0), ('dual', 0), ('dual', 1), ('separate', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'implicit']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_codecs', 'selected_tiles'):
            assert all(r[key] == controls[0][key] for r in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][key])) == 32
        paired, raw = rows[0]['paired_chains'], rows[0]['raw_chains']
        assert paired > 0 and raw >= 0 and paired + raw == 41 * (depth // 32)
        for r in rows:
            assert (r['paired_chains'], r['raw_chains']) == (paired, raw)
            assert r['paired_gate_up_launches'] == paired * (2 if r['arm'] == 'separate' else 1)
            assert all(isfinite(r[f'{p}_s']) and r[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        case_summary = dict(case=name, depth=depth, removed_launches=paired, raw_chains=raw)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        for phase in PHASES:
            field = f'{phase}_s'
            times = {arm: median(p[arm][field] for p in pairs) for arm in ARMS}
            case_summary[phase] = dict(median_s=times, speedup=times['separate'] / times['dual'],
                                      paired_speedup=[p['separate'][field] / p['dual'][field] for p in pairs])
        results.append(case_summary)
    return dict(cases=results, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in results) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in results for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('singleton_report', type=Path)
    args = parser.parse_args()
    reference = json.loads(args.singleton_report.read_bytes())['initial']
    print(json.dumps(verify(json.loads(args.run.read_bytes()), reference), indent=2))
