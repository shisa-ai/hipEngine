"""Check the Hy4 paired-expert unroll replay against saved outputs and dispatch counts."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
import re
from statistics import geometric_mean, median

ARMS = ('dynamic', 'unroll2', 'unroll6')
ROLES = ('gate_up', 'down')
KERNEL = 'gguf_q4_k_selected_wavecol_pairrows_f32'


def verify(screen, traced, reference, trace, *, arms=ARMS, fixed_blocks=None, uniform_header=False, dpp=False,
           hoist=False, routebranch=False):
    def key(row):
        return tuple(row[k] for k in ('case', 'offset', 'layer', 'role'))

    saved = reference['screen']
    assert screen['controls'] == traced['controls'] == saved['controls'] and len(saved['controls']) == 2
    expected = {key(r): r for r in saved['rows']}
    assert len(expected) == 36

    def summarize(run):
        assert len(run['rows']) == 36 and {key(r) for r in run['rows']} == expected.keys()
        ratios = {(arm, role): [] for arm in arms[1:] for role in ROLES}
        for row in run['rows']:
            ref = expected[key(row)]
            for field in ('rows', 'x_rows', 'pairs', 'n', 'k', 'output_sha256'):
                assert row[field] == ref[field], (key(row), field)
            assert row['exact'] is True and row['k'] == 1536
            assert len(bytes.fromhex(row['output_sha256'])) == 32
            samples = row['samples_ns']
            assert set(samples) == set(arms)
            assert all(len(ns) == 12 and all(type(t) is int and t > 0 for t in ns)
                       for ns in samples.values())
            for arm in arms[1:]:
                ratio = median(samples['dynamic']) / median(samples[arm])
                assert isclose(row['speedup'][arm], ratio, rel_tol=1e-12)
                ratios[arm, row['role']].append(ratio)
        result = {}
        for arm in arms[1:]:
            result[arm] = {}
            for role in ROLES:
                values = ratios[arm, role]
                assert len(values) == 18
                result[arm][role] = dict(speedup=geometric_mean(values), wins=sum(x > 1 for x in values))
        assert run['summary'] == result
        return result

    timing, traced_timing = summarize(screen), summarize(traced)
    kernels = {arm: KERNEL + ('' if arm == 'dynamic' else f'_{arm}') + '_kernel' for arm in arms}
    events = {arm: [] for arm in arms}
    tags = r'\s*(?:true|1)\s*,\s*(?:true|1)'
    if fixed_blocks is not None:
        tags += rf'\s*,\s*{fixed_blocks}'
    if uniform_header:
        tags += r'\s*,\s*(?:true|1)'
    if dpp:
        assert uniform_header and fixed_blocks == 6
        tags += r'\s*,\s*(?:true|1)'
    if hoist:
        assert dpp
        tags += r'\s*,\s*(?:true|1)'
    if routebranch:
        assert hoist
        tags += r'\s*,\s*(?:true|1)'
    for row in trace:
        name = row['Kernel_Name']
        if KERNEL not in name:
            continue
        arm, = [a for a, symbol in kernels.items() if f'{symbol}<' in name]
        assert re.search(rf'_kernel<{tags}\s*>\s*\(', name), name
        assert tuple(int(row[f'Workgroup_Size_{axis}']) for axis in 'XYZ') == (128, 1, 1)
        ns = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        assert ns > 0
        events[arm].append((ns, int(row['VGPR_Count']), int(row['Scratch_Size'])))
    # One correctness pass and twelve timed passes; the control also feeds generation.
    assert all(len(events[arm]) == 3 * 18 * 13 for arm in arms[1:])
    assert len(events['dynamic']) > 3 * 18 * 13
    resources = {arm: dict(launches=len(rows), median_ns=median(r[0] for r in rows),
                           vgprs=sorted({r[1] for r in rows}), scratch_bytes=sorted({r[2] for r in rows}))
                 for arm, rows in events.items()}
    return dict(exact_operands=36, timing=timing, traced_timing=traced_timing, trace=resources)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f))
    print(json.dumps(result, indent=2, allow_nan=False))
