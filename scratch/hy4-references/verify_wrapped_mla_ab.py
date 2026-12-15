"""Verify wrapped Hy4 attention dispatch, exact generation, and paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('serial', 'workers4')
PHASES = ('prefill_s', 'decode_s', 'wall_s')


def reduce_pairs(pairs, fields):
    return {
        field: dict(
            median_by_arm={arm: median(p[arm][field] for p in pairs) for arm in ARMS},
            paired_speedup=[p['serial'][field] / p['workers4'][field] for p in pairs],
            speedup=median(p['serial'][field] for p in pairs) / median(p['workers4'][field] for p in pairs),
        )
        for field in fields
    }


def verify(run, reference):
    assert run['engine'] == 'hy4-wrapped-mla-ab'
    assert reference['engine'] == 'hy4-ffn-input-group-ab'
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert run['environment']['OPENBLAS_NUM_THREADS'] == run['environment']['OMP_NUM_THREADS'] == '1'
    assert run['cases'] == [case for case in reference['cases'] if len(case['tokens']) in (321, 577)]
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 9)
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(row['arm'], row['repeat']) for row in rows] == [
            ('serial', 0), ('workers4', 0), ('workers4', 1), ('serial', 1)]
        controls = [row for row in reference['rows'] if row['case'] == name]
        assert len(controls) == 4 and len(controls[0]['output_ids']) == run['outputs']
        for key in ('output_ids', 'logits_sha256', 'prefill_rows', 'dense_tiles',
                    'selected_tiles', 'selected_codecs'):
            assert all(row[key] == controls[0][key] for row in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(rows[0][key])) == 32
            assert all(row[key] == rows[0][key] for row in rows), (name, key)
        wrap = {'512': 30, '544': 30} if depth == 577 else {}
        for row in rows:
            assert row['prefill_rows'] == 32 and row['wrapped_calls'] == wrap
            assert row['parallel_calls'] == (sum(wrap.values()) if row['arm'] == 'workers4' else 0)
            assert all(isfinite(row[field]) and row[field] > 0 for field in PHASES)
            assert type(row['wrapped_ns']) is int and 0 <= row['wrapped_ns'] < row['prefill_s'] * 1e9
            assert (row['wrapped_ns'] > 0) == bool(wrap)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{row['arm']: row for row in rows if row['repeat'] == i} for i in range(2)]
        fields = (*PHASES, 'wrapped_ns') if wrap else PHASES
        cases.append(dict(case=name, depth=depth, wrapped_chunks=sum(wrap.values()), **reduce_pairs(pairs, fields)))
    grouped = {}
    for depth in (321, 577):
        selected = [case for case in cases if case['depth'] == depth]
        assert len(selected) == 2
        fields = (*PHASES, 'wrapped_ns') if depth == 577 else PHASES
        grouped[depth] = dict(
            geomean_speedup={field: geometric_mean(c[field]['speedup'] for c in selected) for field in fields},
            paired_wins={field: sum(x > 1 for c in selected for x in c[field]['paired_speedup']) for field in fields},
        )
    return dict(exact_requests=len(run['rows']), by_depth=grouped, cases=cases)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
