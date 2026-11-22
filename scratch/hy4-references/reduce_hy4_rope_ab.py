"""Check exact Hy4 rotary reuse against saved production outputs and reduce timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from hy4_rope_ab import ARMS, ENGINE

PHASES = ('prefill_s', 'decode_s', 'wall_s')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-router-overlap-ab'
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        rows = [r for r in run['rows'] if r['case'] == name]
        assert depth in (65, 545)
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('current', 0), ('cached', 0), ('cached', 1), ('current', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'serial']
        assert len(controls) == 2
        control = controls[0]
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs')
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        assert len(control['output_ids']) == run['outputs'] and control['prefill_rows'] == 32
        assert all(r[key] == control[key] for r in [*rows, *controls] for key in fields), name
        for r in rows:
            cached = r['arm'] == 'cached'
            assert r['rotation_calls'] == rows[0]['rotation_calls'] > 2
            assert r['tables_built'] == (2 if cached else 0)
            assert r['table_bytes'] == (2 * 64 * 4 * (depth + run['outputs'] - 1) if cached else 0)
            assert all(isfinite(r[k]) and r[k] > 0 for k in PHASES)
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        result = dict(case=name, depth=depth, rotation_calls=rows[0]['rotation_calls'],
                      table_bytes=rows[1]['table_bytes'])
        for key in PHASES:
            times = {arm: median(pair[arm][key] for pair in pairs) for arm in ARMS}
            result[key] = dict(medians=times, speedup=times['current'] / times['cached'],
                               paired_speedup=[pair['current'][key] / pair['cached'][key] for pair in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={k: geometric_mean(r[k]['speedup'] for r in cases) for k in PHASES},
                speedup_by_depth={d: {k: geometric_mean(r[k]['speedup'] for r in cases if r['depth'] == d)
                                      for k in PHASES} for d in (65, 545)},
                paired_wins={k: sum(v > 1 for r in cases for v in r[k]['paired_speedup']) for k in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
