"""Check singleton head traffic and exactness, then summarize the paired timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

from singleton_head_ab import ARMS, ENGINE

PHASES = ('prefill', 'decode', 'wall')


def verify(run, reference, trace, *, depths=(65, 545), repeats=2):
    assert run['status'] == reference['status'] == 'complete'
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-rope-ab'
    for k in ('host', 'kernel', 'hipcc', 'backend', 'quant', 'kv', 'concurrency', 'context',
              'environment', 'model_shards', 'prompt_fixture_sha256', 'outputs', 'warmup'):
        assert run[k] == reference[k], k
    assert run['cases'] == [c for c in reference['cases'] if len(c['tokens']) in depths]
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert len(run['cases']) == 2 * len(depths) and run['outputs'] == 33
    assert len(run['rows']) == len(run['cases']) * 2 * repeats
    transitions = run['outputs'] - 1
    rows_per_transition = 2 * 42
    # Both projections use the full per-layer head range: 30x64 and 12x32.
    bytes_per_transition = 2 * (30 * 64 + 12 * 32) * 8
    expected_order = [(arm, i) for i in range(repeats) for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    results = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in depths
        rows = [r for r in run['rows'] if r['case'] == name]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'current']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        assert [(r['arm'], r['repeat']) for r in rows] == expected_order
        for field in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                      'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[field] == controls[0][field] for r in [*rows, *controls]), (name, field)
        assert all(len(bytes.fromhex(controls[0][k])) == 32 for k in ('prefill_logits_sha256', 'logits_sha256'))
        calls = {'prefill': rows_per_transition, 'decode': rows_per_transition * transitions}
        moved = {'prefill': bytes_per_transition, 'decode': bytes_per_transition * transitions}
        for row in rows:
            assert row['singleton_calls'] == calls
            assert row['head_index_uploads'] == (calls if row['arm'] == 'explicit' else {})
            assert row['head_index_bytes'] == (moved if row['arm'] == 'explicit' else {})
            assert all(isfinite(row[f'{p}_s']) and row[f'{p}_s'] > 0 for p in PHASES)
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], transitions / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(repeats)]
        result = dict(case=name, depth=depth, removed_uploads=calls, removed_bytes=moved)
        for phase in PHASES:
            field = f'{phase}_s'
            times = {arm: median(p[arm][field] for p in pairs) for arm in ARMS}
            result[phase] = dict(median_s=times, speedup=times['explicit'] / times['implicit'],
                                 paired_speedup=[p['explicit'][field] / p['implicit'][field] for p in pairs])
        results.append(result)
    symbol = 'gguf_q8_0_head_pairrows_f32_kernel'
    decode = trace['phases']['decode']
    n = decode['dispatches']['kernel'][symbol]
    ns = decode['event_duration_sums_ns']['kernel'][symbol]
    assert trace['host']['case'] == 'general_en_plan-p512' and trace['host']['prompt_tokens'] == 512
    assert n == trace['host']['decode_transitions'] * rows_per_transition and 0 < ns < decode['wall_ns']
    return dict(cases=results, exact_requests=len(run['rows']),
                decode_dispatches_in_trace=n, trace_kernel_ns=ns,
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in results) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in results for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--short-confirmation', action='store_true', help='verify the six-repeat follow-up at 65 tokens')
    args = parser.parse_args()
    inputs = [json.loads(getattr(args, k).read_bytes()) for k in ('run', 'reference', 'trace')]
    opts = dict(depths=(65,), repeats=6) if args.short_confirmation else {}
    print(json.dumps(verify(*inputs, **opts), indent=2))
