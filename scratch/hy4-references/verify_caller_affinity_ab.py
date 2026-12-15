"""Verify Hy4 caller affinity, exact generation, and paired request timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('default', 'local4')
PHASES = ('prefill', 'decode', 'wall')


def verify(run, reference):
    assert run['engine'] == 'hy4-caller-affinity-ab'
    assert reference['engine'] == 'hy4-prefill-width64-ab'
    assert run['status'] == reference['status'] == 'complete'
    for field in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                  'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[field] == reference[field], field
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 33)
    available = run['rows'][0]['available_cpus']
    local = run['rows'][1]['caller_cpus']
    assert available == sorted(set(available)) and local == sorted(set(local))
    assert len(local) == 4 and set(local) < set(available)
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        chunks, tail = divmod(depth, 32)
        assert depth in (65, 545) and tail == 1
        rows = [r for r in run['rows'] if r['case'] == name]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'rows32']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('default', 0), ('local4', 0), ('local4', 1), ('default', 1)]
        for field in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                      'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[field] == controls[0][field] for r in rows + controls), (name, field)
        for field in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][field])) == 32
        for r in rows:
            assert r['prefill_rows'] == 32 and r['router_calls'] == 41 * chunks
            assert r['available_cpus'] == available and r['router_worker_cpus'] == [available] * 4
            assert r['caller_cpus'] == (available if r['arm'] == 'default' else local)
            assert all(isfinite(r[f'{p}_s']) and r[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        result = dict(case=name, depth=depth, router_calls=41 * chunks)
        for phase in PHASES:
            field = f'{phase}_s'
            times = {arm: median(pair[arm][field] for pair in pairs) for arm in ARMS}
            result[phase] = dict(median_s=times, speedup=times['default'] / times['local4'],
                                 paired_speedup=[p['default'][field] / p['local4'][field] for p in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']), local_cpus=local, available_cpus=available,
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in cases) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in cases for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('width_report', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.width_report.read_bytes())), indent=2))
