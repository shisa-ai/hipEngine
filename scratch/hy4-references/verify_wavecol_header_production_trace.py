"""Verify aligned paired-expert dispatch through unmodified Hy4 generation."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

KERNEL = 'gguf_q4_k_selected_wavecol_pairrows_f32_kernel'


def verify(run, reference, trace, *, shift=False, unroll=False, uniform=False, dpp=False, hoist=False,
           routebranch=False):
    assert run['engine'] == 'hipengine' and run['status'] == 'complete'
    assert run['power_at_start'] == run['power_at_end'] == reference['power_at_start']
    for key in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                'model_shards', 'environment', 'prompt_fixture_sha256'):
        assert run[key] == reference[key], key
    case, = run['cases']
    row, = run['rows']
    saved_case, = [c for c in reference['cases'] if c['id'] == case['id']]
    assert case == saved_case and row['case'] == case['id']
    assert len(case['tokens']) == 65 and row['prefill_rows'] == 32
    assert run['outputs'] == 3 and row['arm'] == 'default' and row['repeat'] == 0
    assert run['warmup'] == 'same shape once per case per arm'
    saved_rows = [r for r in reference['rows'] if r['case'] == case['id']]
    assert len(saved_rows) == 4
    assert all(row['output_ids'] == r['output_ids'][:3] for r in saved_rows)

    durations = []
    names, vgprs, scratch = set(), set(), set()
    for event in trace:
        name = event['Kernel_Name']
        if KERNEL not in name:
            continue
        true = r'(?:true|1)'
        flags = 6 if routebranch else 5 if hoist else 4 if dpp else 3 if uniform else 2 if unroll or shift else 1
        params = [true] * flags
        if unroll or uniform or dpp or hoist or routebranch:
            params.insert(2, '6')
        tags = r'\s*,\s*'.join(params)
        assert re.search(rf'{KERNEL}<\s*{tags}\s*>\s*\(', name), name
        assert [int(event[f'Workgroup_Size_{axis}']) for axis in 'XYZ'] == [128, 1, 1]
        ns = int(event['End_Timestamp']) - int(event['Start_Timestamp'])
        assert ns > 0
        durations.append(ns)
        names.add(name)
        vgprs.add(int(event['VGPR_Count']))
        scratch.add(int(event['Scratch_Size']))
    # One warmup and one measured request; no paired dispatch for singleton/decode.
    assert len(durations) == 2 * 3 * 41 * (len(case['tokens']) // 32)
    assert len(names) == 1 and scratch == {0}
    return dict(aligned_launches=len(durations), byte_fallback_launches=0, kernel=names.pop(),
                median_ns=median(durations), vgprs=sorted(vgprs), scratch_bytes=sorted(scratch),
                output_ids=row['output_ids'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--shift', action='store_true', help='require the aligned shift specialization')
    mode.add_argument('--unroll', action='store_true', help='require the fixed six-block kernel')
    mode.add_argument('--uniform', action='store_true', help='require the six-block scalar header kernel')
    mode.add_argument('--dpp', action='store_true', help='require the scalar header kernel with lane-shift reduction')
    mode.add_argument('--hoist', action='store_true', help='require the shared header base with lane-shift reduction')
    mode.add_argument('--routebranch', action='store_true', help='require the specialized singleton and pair loops')
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()),
                        csv.DictReader(f), shift=args.shift, unroll=args.unroll, uniform=args.uniform, dpp=args.dpp,
                        hoist=args.hoist, routebranch=args.routebranch)
    print(json.dumps(result, indent=2, allow_nan=False))
