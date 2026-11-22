"""Verify untraced/traced Hy4 decode header replays and summarize matched dispatches."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('bytes', 'aligned')
KERNELS = ('gguf_q4_k_selected_wavecol_f32_kernel(',
           'gguf_q4_k_selected_wavecol_aligned_decode_f32_kernel(')
ROLES = ('gate', 'up', 'down')
REPEATS = 12


def verify(screen, traced, reference, trace, *, arms=ARMS, kernels=KERNELS, production_steps=3):
    control, candidate = arms
    cases = {c['id']: c for c in reference['cases'] if len(c['tokens']) == 129}
    assert len(cases) == 2
    targets = {(name, p, layer, role) for name in cases for p in (129, 130)
               for layer in (1, 21, 41) for role in ROLES}
    shape = ('case', 'position', 'layer', 'role', 'x_rows', 'rows', 'k', 'n', 'output_sha256')
    outputs = []
    for run in (screen, traced):
        rows = run['rows']
        assert len(rows) == len(targets)
        assert {tuple(r[key] for key in shape[:4]) for r in rows} == targets
        assert set(run['controls']) == cases.keys()
        for name in cases:
            assert {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == name} == {
                tuple(run['controls'][name])}
        for row in rows:
            assert (row['rows'], row['k'], row['n']) == (16, 1536, 1536)
            assert row['x_rows'] == (16 if row['role'] == 'down' else 1)
            assert len(bytes.fromhex(row['output_sha256'])) == 32
            samples = row['samples_ns']
            assert set(samples) == set(arms)
            assert all(len(v) == REPEATS and min(v) > 0 for v in samples.values())
            assert isclose(row['speedup'], median(samples[control]) / median(samples[candidate]))
        for role in ROLES:
            assert isclose(run['summary'][role], geometric_mean(r['speedup'] for r in rows if r['role'] == role))
        outputs.append([tuple(r[key] for key in shape) for r in rows])
    assert outputs[0] == outputs[1]

    dispatches = []
    for run in trace:
        for arm, symbol in zip(arms, kernels, strict=True):
            if symbol not in run['Kernel_Name']:
                continue
            duration = int(run['End_Timestamp']) - int(run['Start_Timestamp'])
            assert duration > 0 and run['Scratch_Size'] == '0'
            assert (run['Workgroup_Size_X'], run['Grid_Size_X'], run['Grid_Size_Y']) == ('128', '49152', '16')
            dispatches.append((arm, duration, int(run['VGPR_Count'])))
    counts = Counter(arm for arm, _, _ in dispatches)
    assert counts[candidate] == len(targets) * (REPEATS + 1)
    # Count only production steps that already use the control kernel.
    assert counts[control] == counts[candidate] + 2 * production_steps * 41 * 3
    sequence = [*arms, *(arm for i in range(REPEATS) for arm in (arms if i % 2 == 0 else arms[::-1])), control]
    speeds = {role: [] for role in ROLES}
    durations = {arm: [] for arm in arms}
    i = 0
    for row in traced['rows']:
        while dispatches[i + 1][0] == control:
            i += 1
        group = dispatches[i:i + len(sequence)]
        assert [arm for arm, _, _ in group] == sequence
        per_arm = {arm: [d for a, d, _ in group[2:-1] if a == arm] for arm in arms}
        for arm, values in per_arm.items():
            durations[arm].extend(values)
        speeds[row['role']].append(median(per_arm[control]) / median(per_arm[candidate]))
        i += len(sequence)
    assert all(arm == control for arm, _, _ in dispatches[i:])
    return dict(exact_projections=len(targets), dispatches=dict(counts),
                vgprs={arm: sorted({regs for a, _, regs in dispatches if a == arm}) for arm in arms},
                measured_dispatch_median_ns={arm: median(values) for arm, values in durations.items()},
                kernel_speedup={role: geometric_mean(values) for role, values in speeds.items()},
                launch_readback_speedup={'untraced': screen['summary'], 'traced': traced['summary']})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    with a.trace.open(newline='') as f:
        print(json.dumps(verify(*(json.loads(p.read_bytes()) for p in (a.screen, a.traced, a.reference)),
                                csv.DictReader(f)), indent=2, allow_nan=False))
