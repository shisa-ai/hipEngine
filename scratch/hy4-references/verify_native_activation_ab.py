"""Verify native Hy4 activation request parity, dispatch, and paired timing."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import geometric_mean, median

ENGINE = 'hy4-native-activation-ab'
ARMS = ('numpy', 'native')
PHASES = {'prefill': 'prefill_s', 'decode': 'decode_s', 'wall': 'wall_s', 'activation': 'activation_ns'}


def verify(run, reference):
    assert run['engine'] == ENGINE and reference['engine'] == 'hy4-prefill-width64-ab'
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
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(r['arm'], r['repeat']) for r in rows] == [
            ('numpy', 0), ('native', 0), ('native', 1), ('numpy', 1)]
        controls = [row for row in reference['rows'] if row['case'] == name and row['arm'] == 'rows32']
        assert len(controls) == 2 and len(controls[0]['output_ids']) == run['outputs']
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert all(row[key] == controls[0][key] for row in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][key])) == 32
        chunks, tail = divmod(depth, 32)
        assert tail == 1
        calls = 41 * chunks
        for row in rows:
            native = row['arm'] == 'native'
            assert row['prefill_rows'] == 32 and row['chunk_widths'] == {'32': calls}
            assert row['native_calls'] == (calls if native else 0)
            assert row['scratch_allocations'] == 1
            assert row['scratch_bytes'] == (8 if native else 13) * 32 * 16 * 1536
            assert all(isfinite(row[f]) and row[f] > 0 for f in PHASES.values())
            assert type(row['activation_ns']) is int and row['activation_ns'] <= row['prefill_s'] * 1e9
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            assert isclose(row['prefill_tok_s'], depth / row['prefill_s'], rel_tol=1e-9)
            assert isclose(row['decode_tok_s'], (run['outputs'] - 1) / row['decode_s'], rel_tol=1e-9)
        pairs = [{r['arm']: r for r in rows if r['repeat'] == i} for i in range(2)]
        case_summary = dict(case=name, depth=depth, activation_calls=calls)
        for phase, field in PHASES.items():
            times = {arm: median(p[arm][field] for p in pairs) for arm in ARMS}
            case_summary[phase] = dict(field=field, medians=times, speedup=times['numpy'] / times['native'],
                                       paired_speedup=[p['numpy'][field] / p['native'][field] for p in pairs])
        cases.append(case_summary)
    return dict(cases=cases, exact_requests=len(run['rows']),
                geomean_speedup={p: geometric_mean(r[p]['speedup'] for r in cases) for p in PHASES},
                paired_wins={p: sum(v > 1 for r in cases for v in r[p]['paired_speedup']) for p in PHASES})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('width_report', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.width_report.read_bytes())), indent=2))
