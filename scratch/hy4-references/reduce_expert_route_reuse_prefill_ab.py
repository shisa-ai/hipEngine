"""Validate Hy4 prefill route reuse and summarize counterbalanced request timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from expert_route_reuse_prefill_ab import ARMS, ENGINE

PHASES = ('prefill_s', 'decode_s', 'wall_s')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-rope-ab'
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    expected_order = [('restage', 0), ('reuse', 0), ('reuse', 1), ('restage', 1)]
    fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
              'dense_tiles', 'selected_tiles', 'selected_codecs')
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == expected_order
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'current']
        assert len(controls) == 2
        control = controls[0]
        assert len(control['output_ids']) == run['outputs'] and control['prefill_rows'] == 32
        assert all(len(bytes.fromhex(control[k])) == 32 for k in fields[:2])
        assert all(r[k] == control[k] for r in [*rows, *controls] for k in fields), name
        chains = 41 * (depth // 32)  # Singleton prompt tails are excluded.
        layouts = rows[0]['route_layouts']
        assert set(layouts) <= {'paired', 'raw'} and layouts.get('paired', 0) > 0
        assert all(type(n) is int and n > 0 for n in layouts.values()) and sum(layouts.values()) == chains
        for r in rows:
            assert r['expert_chains'] == chains and r['route_layouts'] == layouts
            reused = chains if r['arm'] == 'reuse' else 0
            assert r['reused_route_uploads'] == reused and r['staged_route_uploads'] == 2 * chains - reused
            assert r['saved_route_bytes'] > 0 if reused else r['saved_route_bytes'] == 0
            assert all(isfinite(r[k]) and r[k] > 0 for k in PHASES)
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        saved_bytes = [pair['reuse']['saved_route_bytes'] for pair in pairs]
        assert saved_bytes[0] == saved_bytes[1]
        result = dict(case=name, depth=depth, route_layouts=layouts,
                      uploads_saved_per_request=chains, bytes_saved_per_request=saved_bytes[0])
        for key in PHASES:
            times = {arm: median(pair[arm][key] for pair in pairs) for arm in ARMS}
            result[key] = dict(medians=times, speedup=times['restage'] / times['reuse'],
                               paired_speedup=[pair['restage'][key] / pair['reuse'][key] for pair in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={k: geometric_mean(r[k]['speedup'] for r in cases) for k in PHASES},
                prefill_by_depth={d: geometric_mean(r['prefill_s']['speedup'] for r in cases if r['depth'] == d)
                                  for d in (65, 545)},
                paired_wins={k: sum(v > 1 for r in cases for v in r[k]['paired_speedup']) for k in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
