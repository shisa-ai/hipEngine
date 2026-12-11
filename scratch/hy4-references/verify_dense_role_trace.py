"""Join Hy4 dense projection markers to ROCm kernel dispatches by HIP launch ID."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

from reduce_phase_profile import rows

FAMILY = 'gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel'
PREFIX = 'hy4:dense:'


def interval(row):
    return int(row['Start_Timestamp']), int(row['End_Timestamp'])


def attribute(markers, calls, kernels):
    prefill, = (row for row in markers if row['Function'] == 'prefill')
    lo, hi = interval(prefill)
    thread = prefill['Thread_Id']
    ranges = sorted((interval(row), row['Function'][len(PREFIX):]) for row in markers
                    if row['Function'].startswith(PREFIX) and row['Thread_Id'] == thread)
    assert ranges and len(ranges) == sum(r['Function'].startswith(PREFIX) for r in markers)
    starts = [start for (start, _), _ in ranges]
    assert all(lo <= start < end <= hi for (start, end), _ in ranges)
    assert all(a[0][1] <= b[0][0] for a, b in zip(ranges, ranges[1:]))
    labels = {}
    assigned = set()
    for row in calls:
        if row['Function'] != 'hipLaunchKernel' or row['Thread_Id'] != thread:
            continue
        start, end = interval(row)
        idx = bisect_right(starts, start) - 1
        if idx >= 0 and start < ranges[idx][0][1]:
            assert start < end <= ranges[idx][0][1] and idx not in assigned
            correlation = row['Correlation_Id']
            assert correlation not in labels
            labels[correlation] = ranges[idx][1]
            assigned.add(idx)
    assert len(assigned) == len(ranges)

    stats = defaultdict(lambda: dict(launches=0, kernel_ns=0))
    seen = set()
    for row in kernels:
        start, end = interval(row)
        correlation = row['Correlation_Id']
        if not (lo <= start < hi and FAMILY in row['Kernel_Name']):
            assert correlation not in labels
            continue
        assert start < end <= hi and correlation not in seen
        label = labels[correlation]
        _, batch, k, n = label.rsplit(':', 3)
        batch, k, n = map(int, (batch, k, n))
        assert batch == 32 and k % 32 == 0 and n % 8 == 0
        assert tuple(int(row[f'Grid_Size_{axis}']) for axis in 'XYZ') == (n // 8 * 128, batch // 4, 1)
        seen.add(correlation)
        stats[label]['launches'] += 1
        stats[label]['kernel_ns'] += end - start
    assert seen == labels.keys()
    return dict(stats)


def verify(root, profile, previous):
    earlier = previous['rocm_trace']
    for name in ('case', 'prompt_tokens', 'decode_transitions', 'output_ids'):
        assert profile['host'][name] == earlier['host'][name], name
    assert profile['host']['prompt_tokens'] == 512
    for phase in ('prefill', 'decode'):
        for field in ('kernel', 'memory_copy'):
            assert profile['phases'][phase]['dispatches'][field] == earlier['phases'][phase]['dispatches'][field]
        assert profile['phases'][phase]['dispatches']['hip_api']['hipMemcpy'] == previous['summary'][phase]['copy_calls']
    breakdown = attribute(*(rows(root, kind) for kind in ('marker_api', 'hip_api', 'kernel')))
    prefill = profile['phases']['prefill']
    launches = sum(v['launches'] for v in breakdown.values())
    assert launches == prefill['dispatches']['kernel'][FAMILY]
    time = sum(v['kernel_ns'] for v in breakdown.values())
    assert time == prefill['event_duration_sums_ns']['kernel'][FAMILY]
    roles = defaultdict(lambda: dict(launches=0, kernel_ns=0))
    for label, shape in breakdown.items():
        role = label.split(':', 1)[0]
        for field, value in shape.items():
            roles[role][field] += value
    return dict(launches=launches, kernel_ns=time,
                by_role=dict(sorted(roles.items(), key=lambda row: -row[1]['kernel_ns'])), by_shape=breakdown)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'profile', 'previous'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = verify(args.trace, json.loads(args.profile.read_bytes()), json.loads(args.previous.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
