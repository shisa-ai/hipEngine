"""Check matched public Hy4 expert-selection runs and summarize paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from expert_selection_ab import ARMS, ENGINE

PHASES = ('prefill', 'decode', 'wall')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE
    assert reference['engine'] == 'hy4-expert-route-decode-production-ab'
    assert run['cases'] == reference['cases'] and len(run['cases']) == 4
    assert run['outputs'] == reference['outputs'] == 33 and len(run['rows']) == 16
    for field in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                  'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[field] == reference[field], field
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    order = [('scalar', 0), ('batch', 0), ('batch', 1), ('scalar', 1)]
    phases = []
    transitions = run['outputs'] - 1
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(row['arm'], row['repeat']) for row in rows] == order
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'reuse']
        assert len(controls) == 2
        control = controls[0]
        assert control['prefill_rows'] == 32 and len(control['output_ids']) == run['outputs']
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs')
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        for row in [*rows, *controls]:
            assert all(row[key] == control[key] for key in fields), name
        for row in rows:
            assert row['chunk_widths'] == {'32': 41 * (depth // 32)}
            assert all(isfinite(row[p + '_s']) and row[p + '_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], transitions / row['decode_s'], rel_tol=1e-9)
        by_pair = [{row['arm']: row for row in rows if row['repeat'] == i} for i in range(2)]
        report = {'case': name}
        for phase in PHASES:
            key = phase + '_s'
            times = {arm: median(pair[arm][key] for pair in by_pair) for arm in ARMS}
            report[phase] = dict(median_s=times, speedup=times['scalar'] / times['batch'],
                                 paired_speedup=[pair['scalar'][key] / pair['batch'][key] for pair in by_pair])
        phases.append(report)
    return dict(cases=phases, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(row[p]['speedup'] for row in phases) for p in PHASES},
                paired_wins={p: sum(x > 1 for row in phases for x in row[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
