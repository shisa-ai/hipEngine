"""Verify exact Hy4 replay and reduce attention wall, CPU, and clock samples."""
import argparse
import json
from pathlib import Path
from statistics import median


def verify(run, reference):
    for key in ('engine', 'host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context',
                'concurrency', 'model_shards', 'environment', 'prompt_fixture_sha256', 'outputs', 'warmup'):
        assert run[key] == reference[key], key
    assert run['status'] == reference['status'] == 'complete'
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    case = 'code_topological_sort-p545'
    assert run['cases'] == [c for c in reference['cases'] if c['id'] == case]
    controls = {(r['arm'], r['repeat']): r for r in reference['rows'] if r['case'] == case}
    order = [('numpy', 0), ('native', 0), ('native', 1), ('numpy', 1)]
    rows = run['rows']
    assert [(r['arm'], r['repeat']) for r in rows] == order and len(controls) == 4
    records = {}
    for row in rows:
        arm, repeat = key = row['arm'], row['repeat']
        ref = controls[key]
        assert row['case'] == case
        for field in ('output_ids', 'prefill_logits_sha256', 'logits_sha256', 'prefill_rows',
                      'chunk_widths', 'native_calls', 'scratch_allocations', 'scratch_bytes',
                      'dense_tiles', 'selected_tiles', 'selected_codecs'):
            assert row[field] == ref[field], (key, field)
        clock = row['attention_clock']
        ops = row['prefill_attribution']['ops']
        assert {k: v['calls'] for k, v in ops.items()} == {
            k: v['calls'] for k, v in ref['prefill_attribution']['ops'].items()}
        assert clock['calls'] == ops['mla_attend']['calls'] == 545 * 42
        wall, cpu = clock['wall_ns'], clock['thread_cpu_ns']
        assert round(row['prefill_s'] * 1e9) >= wall >= cpu > 0
        samples = clock['samples']
        assert [s['position'] for s in samples] == list(range(32, 545, 32))
        stable = [s for s in samples if s['cpu_before'] == s['cpu_after']]

        def frequency(field, values):
            data = [s[field] for s in values if s[field] is not None]
            assert all(type(v) is int and v > 0 for v in data)
            return dict(samples=len(data), median=median(data) if data else None)

        records[key] = dict(wall_ns=wall, cpu_ns=cpu, wall_minus_cpu_ns=wall - cpu,
                            prefill_s=row['prefill_s'], stable_cpu_samples=len(stable),
                            cpu_avg_khz=frequency('cpu_avg_khz', stable),
                            cpu_scaling_khz=frequency('cpu_scaling_khz', stable),
                            gpu_hz=frequency('gpu_hz', samples))
    deltas = []
    for repeat in range(2):
        base, candidate = (records[(arm, repeat)] for arm in ('numpy', 'native'))
        deltas.append({k: candidate[k] - base[k] for k in ('wall_ns', 'cpu_ns', 'wall_minus_cpu_ns', 'prefill_s')})
    return dict(exact_requests=len(rows), case=case, pairs=deltas,
                rows=[dict(arm=key[0], repeat=key[1], **records[key]) for key in order])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes())), indent=2))
