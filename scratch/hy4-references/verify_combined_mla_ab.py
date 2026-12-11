"""Verify Hy4 combined attention dispatch, exact generation, and paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean

from verify_wrapped_mla_ab import ARMS, PHASES, reduce_pairs


def verify(run, reference):
    uncapped = run['engine'] == 'hy4-combined-mla-ab-uncapped'
    expected_engine = 'hy4-combined-mla-ab' if uncapped else 'hy4-wrapped-mla-ab'
    assert run['engine'] in ('hy4-combined-mla-ab', 'hy4-combined-mla-ab-uncapped')
    assert reference['engine'] == expected_engine and reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    env = run['environment']
    if uncapped:
        assert env == {k: v for k, v in reference['environment'].items()
                       if k not in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS')}
    else:
        assert env == reference['environment']
        assert env['OPENBLAS_NUM_THREADS'] == env['OMP_NUM_THREADS'] == '1'
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 9)
    exact_requests = 0
    cross_environment = []
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (321, 577)
        rows = [row for row in run['rows'] if row['case'] == name]
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'serial']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        assert [(row['arm'], row['repeat']) for row in rows] == [
            ('serial', 0), ('workers4', 0), ('workers4', 1), ('serial', 1)]
        for key in ('prefill_rows', 'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(row[key] == controls[0][key] for row in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert all(len(bytes.fromhex(row[key])) == 32 for row in rows + controls)
        assert all(len(row['output_ids']) == run['outputs'] for row in rows + controls)
        fields = ('output_ids', 'prefill_logits_sha256', 'logits_sha256')
        assert all(controls[0][k] == controls[1][k] for k in fields)
        exact_requests += sum(all(row[k] == rows[0][k] for k in fields) for row in rows)
        if uncapped:
            cross_environment.append(dict(case=name, **{k: rows[0][k] == controls[0][k] for k in fields}))
        else:
            assert all(row[k] == controls[0][k] for row in rows for k in fields), name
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
    if not uncapped or exact_requests == len(run['rows']):
        assert run['status'] == 'complete'
    else:
        # A complete capture may fail the harness's exactness gate after all
        # request rows have been written. Keep timing diagnostic-only then.
        assert run['status'] == 'complete' or (run['status'] == 'failed' and 'digests differ' in run['error'])
    result = dict(exact_requests=exact_requests, by_depth=by_depth, cases=cases)
    if uncapped:
        result['cross_environment_serial'] = cross_environment
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
