"""Verify fixed-width Q8_0 attention output replay and traced dispatches."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
import re
from statistics import geometric_mean, median

from dense_q8_fixed_width_screen import KERNEL, harness


def verify(screen, traced, reference, dispatches, *, aligned_scale=False):
    arms = ('bytes', 'aligned') if aligned_scale else ('runtime', 'fixed')
    candidate_kernel = 'hy4_q8_aligned_scale_kernel' if aligned_scale else KERNEL
    saved = reference['screen']
    assert screen['controls'] == traced['controls'] == saved['controls'] and len(saved['controls']) == 2

    def key(row):
        return row['case'], row['layer'], row['offset'], row['role']

    expected = {key(row): row for row in saved['rows'] if row['role'] == 'attn_output'}
    assert len(expected) == 16
    widths = Counter(row['k'] for row in expected.values())
    assert widths == {8192: 8, 16384: 8}

    def timing(run):
        assert len(run['rows']) == len(expected) and {key(row) for row in run['rows']} == expected.keys()
        groups = defaultdict(list)
        for row in run['rows']:
            for field in ('rows', 'k', 'n', 'input_sha256', 'output_sha256'):
                assert row[field] == expected[key(row)][field], (key(row), field)
            assert row['rows'] == 32 and row['n'] == 3072
            samples = row['samples_ns']
            assert samples.keys() == set(arms)
            assert all(len(s) == harness.REPEATS and all(type(t) is int and t > 0 for t in s)
                       for s in samples.values())
            ratio = median(samples[arms[0]]) / median(samples[arms[1]])
            assert isclose(row['speedup'], ratio, rel_tol=1e-12)
            groups['all'].append(ratio)
            groups[str(row['k'])].append(ratio)
        return {k: dict(operands=len(v), speedup=geometric_mean(v), wins=sum(r > 1 for r in v))
                for k, v in groups.items()}

    events = defaultdict(list)
    tags = r'<float, float, 8, 8, 4, (?:true|1), (?:true|1), int, (?:true|1)'
    for row in dispatches:
        symbol = row['Kernel_Name']
        if candidate_kernel in symbol:
            if aligned_scale:
                assert re.search(candidate_kernel + tags + '>', symbol), symbol
                label = arms[1]
            else:
                match = re.search(candidate_kernel + tags + r', (8192|16384)>', symbol)
                assert match, symbol
                label = match[1]
            assert tuple(int(row[f'Grid_Size_{axis}']) for axis in 'XYZ') == (49152, 8, 1)
        elif re.search(harness.KERNEL + tags + '>', symbol):
            label = arms[0]
        else:
            continue
        ns = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        assert ns > 0 and tuple(int(row[f'Workgroup_Size_{axis}']) for axis in 'XYZ') == (128, 1, 1)
        events[label].append((int(row['VGPR_Count']), int(row['Scratch_Size']), int(row['LDS_Block_Size'])))
    assert len(events[arms[0]]) >= len(expected) * (harness.REPEATS + 1)
    if aligned_scale:
        assert len(events[arms[1]]) == len(expected) * harness.REPEATS
    else:
        assert all(len(events[str(k)]) == count * harness.REPEATS for k, count in widths.items())
    trace = {k: dict(launches=len(v), vgprs=sorted({r[0] for r in v}),
                     scratch_bytes=sorted({r[1] for r in v}), lds_bytes=sorted({r[2] for r in v}))
             for k, v in events.items()}
    return dict(exact_operands=len(expected), timing=timing(screen), traced_timing=timing(traced), trace=trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--aligned-scale', action='store_true', help='verify the aligned scale-load variant')
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f), aligned_scale=args.aligned_scale)
    print(json.dumps(result, indent=2, allow_nan=False))
