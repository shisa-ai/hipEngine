"""Verify fixed-width Hy4 decode replays against saved operands and the GPU trace."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
import re
from statistics import geometric_mean, median

from wavecol_decode_fixed_screen import ARMS, STEM
from wavecol_decode_header_screen import REPEATS, replay_order


def verify(screen, traced, reference, events):
    control, *candidates = ARMS
    saved = reference['screen']
    fields = ('case', 'position', 'layer', 'role', 'x_rows', 'rows', 'k', 'n', 'output_sha256')

    def identity(run):
        return sorted(tuple(row[k] for k in fields) for row in run['rows'])

    assert len(saved['rows']) == 36
    assert identity(screen) == identity(traced) == identity(saved)
    assert screen['controls'] == traced['controls'] == saved['controls']
    roles = ('gate', 'up', 'down')
    for run in (screen, traced):
        for row in run['rows']:
            samples = row['samples_ns']
            assert set(samples) == set(ARMS)
            assert all(len(values) == REPEATS and min(values) > 0 for values in samples.values())
            for arm in candidates:
                assert isclose(row['speedup'][arm], median(samples[control]) / median(samples[arm]))
        for arm in candidates:
            for role in roles:
                assert isclose(run['summary'][arm][role], geometric_mean(
                    row['speedup'][arm] for row in run['rows'] if row['role'] == role))

    stems = {a: STEM + ('' if a == control else '_' + a) + '_f32_kernel' for a in ARMS}
    names = {a: re.compile(rf'{stem}<\s*(?:true|1)\s*,\s*(?:true|1)\s*>') for a, stem in stems.items()}
    dispatches = []
    for row in events:
        matches = [a for a in ARMS if names[a].search(row['Kernel_Name'])]
        if not matches:
            continue
        arm, = matches
        duration = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        assert duration > 0 and row['Scratch_Size'] == '0'
        assert (row['Workgroup_Size_X'], row['Grid_Size_X'], row['Grid_Size_Y']) == ('128', '49152', '16')
        dispatches.append((arm, duration, int(row['VGPR_Count'])))
    counts = Counter(a for a, _, _ in dispatches)
    assert all(counts[a] == 36 * (REPEATS + 1) for a in candidates)
    assert counts[control] == 36 * (REPEATS + 1) + 2 * 2 * 41 * 3
    sequence = [*ARMS, *(a for i in range(REPEATS) for a in replay_order(ARMS, i)), control]
    speeds = {a: {role: [] for role in roles} for a in candidates}
    i = 0
    for row in traced['rows']:
        while dispatches[i + 1][0] == control:
            i += 1
        group = dispatches[i:i + len(sequence)]
        assert [a for a, _, _ in group] == sequence
        timed = {a: median(d for arm, d, _ in group[len(ARMS):-1] if arm == a) for a in ARMS}
        for a in candidates:
            speeds[a][row['role']].append(timed[control] / timed[a])
        i += len(sequence)
    assert all(a == control for a, _, _ in dispatches[i:])
    return dict(exact_projections=36, dispatches=dict(counts),
                vgprs={a: sorted({r for arm, _, r in dispatches if arm == a}) for a in ARMS},
                kernel_speedup={a: {r: geometric_mean(v) for r, v in rows.items()} for a, rows in speeds.items()},
                launch_readback_speedup={'untraced': screen['summary'], 'traced': traced['summary']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f))
    print(json.dumps(result, indent=2, allow_nan=False))
