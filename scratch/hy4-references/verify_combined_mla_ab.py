"""Verify Hy4 combined attention dispatch, exact generation, and paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean

from verify_wrapped_mla_ab import ARMS, PHASES, reduce_pairs


def verify(run, reference):
    assert (run['engine'], reference['engine']) == ('hy4-combined-mla-ab', 'hy4-wrapped-mla-ab')
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    env = run['environment']
    assert env['OPENBLAS_NUM_THREADS'] == env['OMP_NUM_THREADS'] == '1'
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 9)
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (321, 577)
        rows = [row for row in run['rows'] if row['case'] == name]
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'serial']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        assert [(row['arm'], row['repeat']) for row in rows] == [
            ('serial', 0), ('workers4', 0), ('workers4', 1), ('serial', 1)]
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(row[key] == controls[0][key] for row in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][key])) == 32
        eligible = {'stable': 252} if depth == 321 else {'stable': 528, 'wrapped': 60}
        for row in rows:
            assert row['prefill_rows'] == 32
            assert row['attention_routes'] == {'short': 168, **eligible}
            assert row['parallel_calls'] == (eligible if row['arm'] == 'workers4' else {})
            stage = row['attention_stage_ns']
            assert set(stage) == set(eligible) and all(type(ns) is int and ns > 0 for ns in stage.values())
            assert all(isfinite(row[f]) and row[f] > 0 for f in PHASES)
            assert sum(stage.values()) < row['prefill_s'] * 1e9
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: {**r, **{f'{k}_ns': n for k, n in r['attention_stage_ns'].items()},
                              'eligible_ns': sum(r['attention_stage_ns'].values())}
                  for r in rows if r['repeat'] == i} for i in range(2)]
        fields = (*PHASES, 'eligible_ns', *(f'{k}_ns' for k in eligible))
        cases.append(dict(case=name, depth=depth, parallel_calls=eligible, **reduce_pairs(pairs, fields)))
        assert all(set(pair) == set(ARMS) for pair in pairs)
    by_depth = {}
    for depth in (321, 577):
        selected = [c for c in cases if c['depth'] == depth]
        assert len(selected) == 2
        fields = (*PHASES, 'eligible_ns', 'stable_ns') + (('wrapped_ns',) if depth == 577 else ())
        by_depth[depth] = dict(
            geomean_speedup={f: geometric_mean(c[f]['speedup'] for c in selected) for f in fields},
            paired_wins={f: sum(x > 1 for c in selected for x in c[f]['paired_speedup']) for f in fields},
        )
    return dict(exact_requests=len(run['rows']), by_depth=by_depth, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
