"""Verify exact Hy4 paired-expert header A/B and summarize request timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('bytes', 'words')
PHASES = ('prefill_s', 'decode_s', 'wall_s')


def verify(run, reference, *, engine='hy4-expert-header-ab',
           reference_engine='hy4-expert-pair-map-ab', control_arm='repeat', arms=ARMS,
           depths=(65, 545), repeats=2, outputs=33, verify_dispatch=None):
    assert run['engine'] == engine
    assert reference['engine'] == reference_engine
    baseline, candidate = arms
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 8 * repeats, outputs)
    order = [(arm, i) for i in range(repeats) for arm in (arms if i % 2 == 0 else arms[::-1])]
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in depths and depth % 32 == 1
        rows = [r for r in run['rows'] if r['case'] == name]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == control_arm]
        assert len(controls) == 2 and len(controls[0]['output_ids']) == outputs
        assert [(r['arm'], r['repeat']) for r in rows] == order
        for field in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                      'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[field] == controls[0][field] for r in rows + controls), (name, field)
        for field in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(rows[0][field])) == 32
        if verify_dispatch is None:
            chains = 41 * (depth // 32)
            counts = {'gate_up': 2 * chains, 'down': chains}
            for row in rows:
                assert row['paired_kernel'] == row['arm'] and row['paired_launches'] == counts
            dispatch = dict(paired_launches=counts)
        else:
            dispatch = verify_dispatch(rows, depth, outputs)
        for row in rows:
            assert row['prefill_rows'] == 32
            assert all(isfinite(row[f]) and row[f] > 0 for f in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (outputs - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(repeats)]
        result = dict(case=name, depth=depth, **dispatch)
        for field in PHASES:
            times = {arm: median(pair[arm][field] for pair in pairs) for arm in arms}
            result[field] = dict(medians=times, speedup=times[baseline] / times[candidate],
                                 paired_speedup=[p[baseline][field] / p[candidate][field] for p in pairs])
        cases.append(result)

    def reduce(group):
        return dict(geomean_speedup={f: geometric_mean(c[f]['speedup'] for c in group) for f in PHASES},
                    paired_wins={f: sum(x > 1 for c in group for x in c[f]['paired_speedup']) for f in PHASES})

    by_depth = {}
    for depth in depths:
        group = [c for c in cases if c['depth'] == depth]
        assert len(group) == 2
        by_depth[depth] = reduce(group)
    return dict(exact_requests=len(run['rows']), cases=cases, by_depth=by_depth, **reduce(cases))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())),
                     indent=2, allow_nan=False))
