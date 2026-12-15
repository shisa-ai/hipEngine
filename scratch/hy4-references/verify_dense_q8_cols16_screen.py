"""Verify the Hy4 Q8_0 column-tile replay and its kernel trace."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import isclose
from pathlib import Path
import re
from statistics import geometric_mean, median

from dense_q8_cols16_screen import ARMS, KERNEL, LAYERS, OFFSETS, REPEATS, ROLES


def verify(screen, traced, reference, dispatches):
    cases = {case['id'] for case in reference['cases'] if len(case['tokens']) == 545}
    assert len(cases) == 2
    expected = {name: list(next(iter(ids))) for name in cases if len(ids := {
        tuple(row['output_ids'][:3]) for row in reference['rows'] if row['case'] == name
    }) == 1}
    assert screen['controls'] == traced['controls'] == expected and len(expected) == len(cases)
    keys = {(case, layer, offset, role) for case in cases for layer in LAYERS for offset in OFFSETS for role in ROLES}

    def key(row):
        return tuple(row[field] for field in ('case', 'layer', 'offset', 'role'))

    saved = {key(row): row for row in screen['rows']}

    def timing(run):
        assert len(run['rows']) == len(keys) and {key(row) for row in run['rows']} == keys
        groups = defaultdict(list)
        for row in run['rows']:
            for field in ('rows', 'k', 'n', 'input_sha256', 'output_sha256'):
                assert row[field] == saved[key(row)][field], (key(row), field)
            assert row['rows'] == 32 and {row['k'], row['n']} in ({3072, 8192}, {3072, 16384})
            assert (row['k'] == 3072) == (row['role'] == 'attn_gate')
            assert all(len(bytes.fromhex(row[field])) == 32 for field in ('input_sha256', 'output_sha256'))
            samples = row['samples_ns']
            assert tuple(samples) == ARMS
            assert all(len(ns) == REPEATS and all(type(n) is int and n > 0 for n in ns) for ns in samples.values())
            ratio = median(samples[ARMS[0]]) / median(samples[ARMS[1]])
            assert isclose(row['speedup'], ratio, rel_tol=1e-12)
            groups['all'].append(ratio)
            groups[row['role']].append(ratio)
            groups[f"{row['role']}:{row['k']}:{row['n']}"].append(ratio)
        return {name: dict(operands=len(values), speedup=geometric_mean(values),
                           wins=sum(v > 1 for v in values)) for name, values in sorted(groups.items())}

    plain, profiled = timing(screen), timing(traced)
    records = defaultdict(list)
    grids = Counter()
    variants = {'cols8': (KERNEL, 8), 'cols16': ('hy4_q8_cols16_kernel', 16)}
    for row in dispatches:
        for arm, (kernel, cols) in variants.items():
            tag = rf'{kernel}<float, float, 8, {cols}, 4, (?:true|1), (?:true|1), int, (?:true|1)>'
            if not re.search(tag, row['Kernel_Name']):
                continue
            duration = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
            assert duration > 0 and int(row['Workgroup_Size_X']) == 128
            records[arm].append((duration, int(row['VGPR_Count']), int(row['Scratch_Size']),
                                 int(row['LDS_Block_Size'])))
            if arm == 'cols16':
                assert int(row['Grid_Size_Y']) == 8 and int(row['Grid_Size_Z']) == 1
                grids[int(row['Grid_Size_X'])] += 1
    assert grids == Counter({n // 16 * 128: count * REPEATS
                             for n, count in Counter(row['n'] for row in traced['rows']).items()})
    assert len(records['cols8']) >= len(keys) * (REPEATS + 1)
    trace = {arm: dict(launches=len(events), vgprs=sorted({r[1] for r in events}),
                       scratch_bytes=sorted({r[2] for r in events}), lds_bytes=sorted({r[3] for r in events}))
             for arm, events in records.items()}
    return dict(exact_operands=len(keys), timing=plain, traced_timing=profiled, trace=trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as stream:
        summary = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                         csv.DictReader(stream))
    print(json.dumps(summary, indent=2, allow_nan=False))
