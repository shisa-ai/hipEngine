"""Verify and summarize the public Hy4 decode-only expert route-reuse A/B."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('restage', 'reuse')
PHASES = ('prefill', 'decode', 'wall')


def summarize(run, reference):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] in ('hy4-expert-route-decode-ab', 'hy4-expert-route-decode-production-ab')
    production = run['engine'].endswith('-production-ab')
    assert reference['engine'] == 'hy4-ffn-input-decode-production-ab'
    assert run['cases'] == reference['cases'] and len(run['cases']) == 4
    assert run['outputs'] == reference['outputs'] == 33 and len(run['rows']) == 16
    for field in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
                  'environment', 'model_shards', 'prompt_fixture_sha256'):
        assert run[field] == reference[field], field
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    order = [('restage', 0), ('reuse', 0), ('reuse', 1), ('restage', 1)]
    transitions = run['outputs'] - 1
    expected_chains = transitions * 41
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545) and depth % 32 == 1
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(row['arm'], row['repeat']) for row in rows] == order
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'grouped']
        assert len(controls) == 2
        fields = ('prefill_logits_sha256', 'logits_sha256', 'output_ids', 'prefill_rows',
                  'dense_tiles', 'selected_tiles', 'selected_codecs')
        control = controls[0]
        assert len(control['output_ids']) == run['outputs'] and control['prefill_rows'] == 32
        assert all(len(bytes.fromhex(control[key])) == 32 for key in fields[:2])
        for row in [*controls, *rows]:
            assert all(row[key] == control[key] for key in fields), name
        for row in rows:
            if production:
                assert row['production_arm'] == 'reuse'
            reused = expected_chains if row['arm'] == 'reuse' else 0
            assert row['expert_chains'] == expected_chains
            assert row['reused_route_uploads'] == reused
            assert row['staged_route_uploads'] == 2 * expected_chains - reused
            assert all(isfinite(row[p + '_s']) and row[p + '_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], transitions / row['decode_s'], rel_tol=1e-9)
        report = dict(case=name, route_uploads_saved_per_request=expected_chains)
        for phase in PHASES:
            times = {arm: median(row[phase + '_s'] for row in rows if row['arm'] == arm) for arm in ARMS}
            pairs = [{row['arm']: row[phase + '_s'] for row in rows if row['repeat'] == i} for i in range(2)]
            report[phase] = dict(median_s=times, speedup=times['restage'] / times['reuse'],
                                 paired_speedup=[pair['restage'] / pair['reuse'] for pair in pairs])
        cases.append(report)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(row[p]['speedup'] for row in cases) for p in PHASES},
                paired_wins={p: sum(x > 1 for row in cases for x in row[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
