"""Verify that the default Hy4 trace uses eight-row tiles only during prefill."""
import argparse
from collections import Counter
import json
from pathlib import Path

from reduce_phase_profile import rows

FAMILY = 'gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel'
TILE8 = f'{FAMILY}<float,float,8,8,8,true,true,int,true>'
TILE4 = f'{FAMILY}<float,float,8,8,4,true,true,int,true>'


def verify(root, profile, previous):
    prior = previous['rocm_trace']
    for field in ('case', 'prompt_tokens', 'decode_transitions', 'output_ids'):
        assert profile['host'][field] == prior['host'][field], field
    assert profile['host']['prompt_tokens'] == 512
    phases = ('prefill', 'decode')
    for phase in phases:
        current, baseline = (report['phases'][phase]['dispatches'] for report in (profile, prior))
        for field in ('kernel', 'memory_copy'):
            assert current[field] == baseline[field], (phase, field)
        assert current['hip_api']['hipMemcpy'] == baseline['hip_api']['hipMemcpy']

    markers = rows(root, 'marker_api')
    spans = {}
    for phase in phases:
        marker, = (r for r in markers if r['Function'] == phase)
        spans[phase] = tuple(int(marker[f'{edge}_Timestamp']) for edge in ('Start', 'End'))

    counts = Counter()
    kernel_ns = Counter()
    for event in rows(root, 'kernel'):
        symbol = ''.join(event['Kernel_Name'].split())
        if FAMILY not in symbol:
            continue
        start, end = (int(event[f'{edge}_Timestamp']) for edge in ('Start', 'End'))
        phase = next((name for name, (lo, hi) in spans.items() if lo <= start < hi), None)
        if phase is None:
            continue  # Warm-up.
        assert phase == 'prefill' and start < end <= spans[phase][1]
        assert tuple(int(event[f'Workgroup_Size_{axis}']) for axis in 'XYZ') == (128, 1, 1)
        if TILE8 in symbol:
            assert tuple(int(event[f'Grid_Size_{axis}']) for axis in 'XYZ') == (49152, 4, 1)
            assert int(event['VGPR_Count']) == 120 and int(event['LDS_Block_Size']) == 1024
            tile = 'rows8'
        else:
            assert TILE4 in symbol, symbol
            assert int(event['VGPR_Count']) == 80 and int(event['LDS_Block_Size']) == 512
            tile = 'rows4'
        assert int(event['Scratch_Size']) == 0
        counts[tile] += 1
        kernel_ns[tile] += end - start
    assert counts == {'rows4': 6272, 'rows8': 672}
    assert counts.total() == profile['phases']['prefill']['dispatches']['kernel'][FAMILY]
    assert kernel_ns.total() == profile['phases']['prefill']['event_duration_sums_ns']['kernel'][FAMILY]
    return {'prefill_launches': dict(counts), 'prefill_kernel_ns': dict(kernel_ns),
            'decode_dispatch_unchanged': True, 'copy_counts_unchanged': True,
            'output_ids': profile['host']['output_ids']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('trace', 'profile', 'previous'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = verify(args.trace, json.loads(args.profile.read_bytes()), json.loads(args.previous.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
