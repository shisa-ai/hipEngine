"""Verify and summarize the paired Hy4 prefill attribution replay."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median

ARMS = ('numpy', 'native')
ENGINE = 'hy4-native-activation-ab'


def verify(run, reference):
    assert run['engine'] == reference['engine'] == ENGINE
    assert run['status'] == reference['status'] == 'complete'
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    assert run['cases'] == [c for c in reference['cases'] if len(c['tokens']) == 545]
    assert (len(run['cases']), len(run['rows']), run['outputs']) == (2, 8, 33)
    result = []
    for case in run['cases']:
        name = case['id']
        rows = [row for row in run['rows'] if row['case'] == name]
        assert [(row['arm'], row['repeat']) for row in rows] == [
            ('numpy', 0), ('native', 0), ('native', 1), ('numpy', 1)]
        controls = [row for row in reference['rows'] if row['case'] == name]
        assert len(controls) == 4
        for key in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                    'dense_tiles', 'selected_tiles', 'selected_codecs', 'chunk_widths'):
            assert all(row[key] == controls[0][key] for row in rows + controls), (name, key)
        for key in ('prefill_logits_sha256', 'logits_sha256'):
            assert len(bytes.fromhex(controls[0][key])) == 32
        assert len(controls[0]['output_ids']) == 33 and controls[0]['prefill_rows'] == 32
        counts = None
        samples = {arm: [] for arm in ARMS}
        for row in rows:
            expected = next(c for c in controls if (c['arm'], c['repeat']) == (row['arm'], row['repeat']))
            for key in ('native_calls', 'scratch_allocations', 'scratch_bytes'):
                assert row[key] == expected[key], (name, key)
            assert all(isfinite(row[f]) and row[f] > 0 for f in ('prefill_s', 'decode_s', 'wall_s'))
            assert isclose(row['wall_s'], row['prefill_s'] + row['decode_s'], rel_tol=1e-9)
            attribution = row['prefill_attribution']
            ops = attribution['ops']
            assert {'expert_activation', 'gpu/expert_gate_up', 'gpu/expert_tail', 'mla_attend', 'engram_read'} <= ops.keys()
            activation = ops['expert_activation']
            assert activation['calls'] == 697
            # The outer timer also includes A/B wrapper bookkeeping. Keep the
            # narrower timer for comparison, but don't partition on both.
            assert 0 < row['activation_ns'] <= activation['ns']
            assert ops['mla_attend']['calls'] == 545 * 42
            assert ops['embedding']['calls'] == 545
            now = {k: item['calls'] for k, item in ops.items()}
            if counts is None:
                counts = now
            assert now == counts, (name, 'operator counts')
            assert all(type(item[k]) is int and item[k] > 0 for item in ops.values() for k in ('ns', 'calls'))
            total, other = attribution['total_ns'], attribution['unattributed_ns']
            assert total == round(row['prefill_s'] * 1e9)
            assert type(other) is int and other > 0 and total == other + sum(op['ns'] for op in ops.values())
            samples[row['arm']].append({'prefill': total, 'unattributed': other, **{k: v['ns'] for k, v in ops.items()}})
        delta = {}
        for key in samples['numpy'][0]:
            a, b = ([sample[key] for sample in samples[arm]] for arm in ARMS)
            delta[key] = dict(numpy_ns=median(a), native_ns=median(b),
                              native_minus_numpy_ns=[y - x for x, y in zip(a, b)])
        result.append(dict(case=name, counts=counts, timing=delta))
    return dict(exact_requests=len(run['rows']), cases=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
