"""Validate the public Hy4 router overlap A/B and summarize paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from router_overlap_ab import ARMS, ENGINE

PHASES = ('prefill_s', 'decode_s', 'wall_s')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-threaded-activation-ab'
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('serial', 0), ('overlap', 0), ('overlap', 1), ('serial', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'serial']
        assert len(controls) == 2
        control = controls[0]
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs')
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        assert len(control['output_ids']) == run['outputs'] and control['prefill_rows'] == 32
        assert all(r[key] == control[key] for r in [*rows, *controls] for key in fields), name
        for r in rows:
            calls = 41 * (depth // 32)
            assert r['eligible_calls'] == calls
            assert r['overlapped_calls'] == r['consumed_calls'] == (calls if r['arm'] == 'overlap' else 0)
            assert all(isfinite(r[key]) and r[key] > 0 for key in PHASES)
            overlap = r['projection_overlap_ns']
            assert type(overlap) is int and (0 < overlap < r['prefill_s'] * 1e9 if r['arm'] == 'overlap' else overlap == 0)
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        result = dict(case=name, depth=depth,
                      observed_overlap_s=[pair['overlap']['projection_overlap_ns'] / 1e9 for pair in pairs])
        for key in PHASES:
            times = {arm: median(pair[arm][key] for pair in pairs) for arm in ARMS}
            result[key] = dict(medians=times, speedup=times['serial'] / times['overlap'],
                               paired_speedup=[pair['serial'][key] / pair['overlap'][key] for pair in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={key: geometric_mean(r[key]['speedup'] for r in cases) for key in PHASES},
                prefill_by_depth={d: geometric_mean(r['prefill_s']['speedup'] for r in cases if r['depth'] == d)
                                  for d in (65, 545)},
                paired_wins={key: sum(ratio > 1 for r in cases for ratio in r[key]['paired_speedup'])
                             for key in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
