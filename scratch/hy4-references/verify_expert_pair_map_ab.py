"""Verify Hy4 route-map A/B parity and reduce stage and request timings."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('repeat', 'scan')
FIELDS = ('map_ns', 'prefill_s', 'decode_s', 'wall_s')


def verify(run, reference):
    assert run['engine'] == 'hy4-expert-pair-map-ab'
    assert reference['engine'] == 'hy4-expert-route-prefill-ab'
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'cases', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (4, 16, 33)
    cases = []
    for case in run['cases']:
        name, depth = case['id'], len(case['tokens'])
        assert depth in (65, 545)
        rows = [r for r in run['rows'] if r['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('repeat', 0), ('scan', 0), ('scan', 1), ('repeat', 1)]
        controls = [r for r in reference['rows'] if r['case'] == name and r['arm'] == 'restage']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == 33
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(r[key] == controls[0][key] for r in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256', 'map_sha256'):
            assert len(bytes.fromhex(rows[0][key])) == 32
        assert all(r['map_sha256'] == rows[0]['map_sha256'] for r in rows), name
        count = 2 * 41 * (depth // 32)
        assert all(r['staged_route_uploads'] == count for r in controls)
        for row in rows:
            assert row['prefill_rows'] == 32 and row['map_widths'] == {'32': count}
            assert all(isfinite(row[k]) and row[k] > 0 for k in FIELDS)
            assert type(row['map_ns']) is int and row['map_ns'] < row['prefill_s'] * 1e9
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], 32 / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        summary = dict(case=name, depth=depth, maps_per_request=count)
        for field in FIELDS:
            times = {arm: median(pair[arm][field] for pair in pairs) for arm in ARMS}
            summary[field] = dict(medians=times, speedup=times['repeat'] / times['scan'],
                                  paired_speedup=[p['repeat'][field] / p['scan'][field] for p in pairs])
        cases.append(summary)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={k: geometric_mean(c[k]['speedup'] for c in cases) for k in FIELDS},
                paired_wins={k: sum(v > 1 for c in cases for v in c[k]['paired_speedup']) for k in FIELDS})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
