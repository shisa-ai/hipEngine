"""Reconcile Hy4 copy attribution with an independent ROCm trace."""
import argparse
from collections import Counter
import json
from pathlib import Path


PAYLOADS = {'activation', 'indices', 'route_weights', 'result', 'attn_factor'}


def verify(host, trace, overlap, reference):
    case, = [c for c in reference['cases'] if c['id'] == host['case']]
    assert len(case['tokens']) == 512
    expected, = {tuple(row['output_ids'][:9]) for run in reference['runs'] for row in run['rows']
                 if row['case'] == case['id']}
    assert tuple(host['ids']) == tuple(trace['host']['output_ids']) == expected
    assert trace['host']['case'] == case['id'] and trace['host']['decode_transitions'] == 8
    assert set(host['phases']) == set(trace['phases']) == set(overlap) == {'prefill', 'decode'}
    result = {}
    for phase, data in host['phases'].items():
        ops, copies = data['ops'], data['copies']
        assert set(copies) <= ops.keys()
        counts, sizes, role_bytes = Counter(), Counter(), Counter()
        for role, payloads in copies.items():
            for payload, sample in payloads.items():
                assert payload in PAYLOADS
                calls, count_bytes = sample['calls'], sample['bytes']
                assert type(calls) is int and calls > 0
                assert type(count_bytes) is int and count_bytes >= calls
                counts[payload] += calls
                sizes[payload] += count_bytes
                role_bytes[role] += count_bytes
        prefill = phase == 'prefill'
        head_launches = trace['phases'][phase]['dispatches']['kernel']
        assert head_launches.get('gguf_q8_0_head_fourrows_f32_kernel', 0) == (1344 if prefill else 0)
        assert head_launches.get('gguf_q8_0_head_pairrows_f32_kernel', 0) == (0 if prefill else 672)
        chain = copies.get('gpu/attn_value_to_output', {})
        factors = chain.get('attn_factor', {}).get('calls', 0)
        assert counts['attn_factor'] == factors == head_launches.get('hipengine_mtp_mul_f32_kernel', 0)
        if factors:
            assert prefill and factors == 672
            assert {payload: stat['calls'] for payload, stat in chain.items()} == {
                'activation': factors, 'attn_factor': factors, 'result': factors,
            }
        trace_calls = trace['phases'][phase]['dispatches']['hip_api']['hipMemcpy']
        assert counts.total() == trace_calls == overlap[phase]['copy_api_calls']
        assert 0 < overlap[phase]['copy_events'] <= trace_calls
        result[phase] = dict(copy_calls=trace_calls, device_copy_events=overlap[phase]['copy_events'],
                             calls_by_payload=dict(counts), bytes_by_payload=dict(sizes),
                             bytes_total=sizes.total(), top_roles=dict(role_bytes.most_common(8)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('host', 'trace', 'overlap', 'reference'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(*(json.loads(p.read_bytes()) for p in vars(args).values())), indent=2))
