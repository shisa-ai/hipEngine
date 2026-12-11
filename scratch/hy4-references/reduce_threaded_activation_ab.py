"""Verify exact public Hy4 threaded activation and summarize paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from threaded_activation_ab import ARMS, ENGINE

PHASES = ('prefill_s', 'decode_s', 'wall_s', 'activation_ns')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-expert-activation-ab'
    for key in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                'environment', 'model_shards', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert len(run['cases']) == 4 and len(run['rows']) == 16 and run['outputs'] == 33
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    cpus = run['rows'][0]['cpu_affinity']
    assert len(cpus) >= 4 and cpus == sorted(set(cpus))
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(row['arm'], row['repeat']) for row in rows] == [
            ('serial', 0), ('workers4', 0), ('workers4', 1), ('serial', 1)]
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'scratch']
        assert len(controls) == 2
        control = controls[0]
        assert control['prefill_rows'] == 32 and len(control['output_ids']) == run['outputs']
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs', 'scratch_allocations', 'scratch_bytes')
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        for row in [*rows, *controls]:
            assert all(row[key] == control[key] for key in fields), name
        calls = 41 * (depth // 32)
        for row in rows:
            assert row['cpu_affinity'] == cpus
            assert row['chunk_widths'] == {'32': calls}
            assert row['threaded_calls'] == (calls if row['arm'] == 'workers4' else 0)
            assert all(isfinite(row[key]) and row[key] > 0 for key in PHASES)
            assert type(row['activation_ns']) is int and row['activation_ns'] < row['prefill_s'] * 1e9
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], 32 / row['decode_s'], rel_tol=1e-9)
        pairs = [{row['arm']: row for row in rows if row['repeat'] == i} for i in range(2)]
        result = {'case': name, 'depth': depth}
        for key in PHASES:
            times = {arm: median(pair[arm][key] for pair in pairs) for arm in ARMS}
            result[key] = dict(medians=times, speedup=times['serial'] / times['workers4'],
                               paired_speedup=[pair['serial'][key] / pair['workers4'][key] for pair in pairs])
        cases.append(result)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={key: geometric_mean(row[key]['speedup'] for row in cases) for key in PHASES},
                prefill_by_depth={d: geometric_mean(row['prefill_s']['speedup'] for row in cases if row['depth'] == d)
                                  for d in (65, 545)},
                paired_wins={key: sum(ratio > 1 for row in cases for ratio in row[key]['paired_speedup'])
                             for key in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
