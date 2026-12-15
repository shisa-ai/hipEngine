"""Check the Hy4 public activation A/B against saved logits and reduce paired times."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from expert_activation_ab import ARMS, ENGINE

PHASES = ('prefill_s', 'decode_s', 'wall_s', 'activation_ns')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-expert-route-decode-production-ab'
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs'):
        assert run[key] == reference[key], key
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('reference', 0), ('scratch', 0), ('scratch', 1), ('reference', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'reuse']
        assert len(controls) == 2
        control = controls[0]
        assert control['prefill_rows'] == 32 and len(control['output_ids']) == run['outputs']
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs')
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        for r in [*rows, *controls]:
            assert all(r[key] == control[key] for key in fields), name
        for r in rows:
            assert r['chunk_widths'] == {'32': 41 * (depth // 32)}
            scratch = r['arm'] == 'scratch'
            assert r['scratch_allocations'] == int(scratch)
            assert r['scratch_bytes'] == int(scratch) * 32 * 16 * 1536 * 13
            assert all(isfinite(r[p]) and r[p] > 0 for p in PHASES)
            assert type(r['activation_ns']) is int and r['activation_ns'] < 1e9 * r['prefill_s']
            assert isclose(r['wall_s'], r['prefill_s'] + r['decode_s'], rel_tol=1e-9)
            assert isclose(r['prefill_tok_s'], depth / r['prefill_s'], rel_tol=1e-9)
            assert isclose(r['decode_tok_s'], (run['outputs'] - 1) / r['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        result = {'case': name, 'depth': depth}
        for phase in PHASES:
            times = {arm: median(p[arm][phase] for p in pairs) for arm in ARMS}
            result[phase] = dict(medians=times, speedup=times['reference'] / times['scratch'],
                                 paired_speedup=[p['reference'][phase] / p['scratch'][phase] for p in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in cases) for p in PHASES},
                prefill_by_depth={d: geometric_mean(r['prefill_s']['speedup'] for r in cases if r['depth'] == d)
                                  for d in (65, 545)},
                paired_wins={p: sum(x > 1 for r in cases for x in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
