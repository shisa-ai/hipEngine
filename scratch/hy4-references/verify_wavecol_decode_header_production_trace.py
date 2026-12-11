"""Verify that an unmodified Hy4 request selects aligned experts only in decode."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
from statistics import median


def verify(run, reference, trace, *, uniform=False, fixed=False):
    assert run['engine'] == 'hipengine' and run['status'] == 'complete'
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256', 'warmup'):
        assert run[key] == reference[key], key
    case, = run['cases']
    row, = run['rows']
    saved_case, = [r for r in reference['cases'] if r['id'] == case['id']]
    assert case == saved_case and len(case['tokens']) == 65
    assert run['outputs'] == 3 and row['prefill_rows'] == 32 and row['arm'] == 'default' and row['repeat'] == 0
    saved = [r['output_ids'][:3] for r in reference['rows'] if r['case'] == case['id']]
    assert len(saved) == 4 and all(row['output_ids'] == output for output in saved)

    flag = r'(true|false|1|0)'
    tags = rf'{flag}\s*,\s*{flag}' if uniform or fixed else flag
    if fixed:
        tags += r'\s*,\s*(0|6)'
    symbol = re.compile(rf'gguf_q4_k_selected_wavecol_f32_kernel<\s*{tags}\s*>\s*\(')
    candidate = 'unroll6' if fixed else 'uniform' if uniform else 'aligned'
    durations = {candidate: [], 'bytes': []}
    groups = []
    names = {}
    vgprs = {arm: set() for arm in durations}
    for event in trace:
        name = event['Kernel_Name']
        match = symbol.search(name)
        if not match:
            assert 'gguf_q4_k_selected_wavecol_f32_kernel' not in name, name
            continue
        aligned = match[1] in ('true', '1')
        if uniform or fixed:
            assert (match[2] in ('true', '1')) == aligned, name
        if fixed:
            assert (match[3] == '6') == aligned, name
        arm = candidate if aligned else 'bytes'
        ns = int(event['End_Timestamp']) - int(event['Start_Timestamp'])
        assert ns > 0 and int(event['Scratch_Size']) == 0
        assert [int(event[f'Workgroup_Size_{axis}']) for axis in 'XYZ'] == [128, 1, 1]
        assert [int(event[f'Grid_Size_{axis}']) for axis in 'XYZ'] == [49152, 16, 1]
        names[arm] = name
        vgprs[arm].add(int(event['VGPR_Count']))
        durations[arm].append(ns)
        groups.append(arm)
    # Warmup and timed requests each issue one singleton prefill step and two decode steps.
    assert groups == (['bytes'] * (3 * 41) + [candidate] * (2 * 3 * 41)) * 2
    return dict(dispatches=dict(Counter(groups)), symbols=names, vgprs={a: sorted(v) for a, v in vgprs.items()},
                median_ns={a: median(v) for a, v in durations.items()}, output_ids=row['output_ids'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--uniform', action='store_true', help='require scalar headers during decode')
    mode.add_argument('--fixed', action='store_true', help='require the fully unrolled scalar-header decode kernel')
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()), csv.DictReader(f),
                        uniform=args.uniform, fixed=args.fixed)
    print(json.dumps(result, indent=2, allow_nan=False))
