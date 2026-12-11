"""Verify production dense Q8_0 dispatch from a public Hy4 generation trace."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from dense_q8_checked_ab import counts_for

TILED = 'gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel'
SINGLE = 'gguf_k_pack8_prefill_out_kernel<float,float,8>'
CHECKED = f'{TILED}<float,float,8,8,4,true,true,int,true>'


def verify(run, reference, trace):
    assert run['status'] == 'complete' and run['engine'] == 'hipengine'
    for field in ('host', 'backend', 'kernel', 'hipcc', 'quant', 'kv', 'context', 'concurrency',
                  'model_shards', 'environment', 'prompt_fixture_sha256', 'warmup', 'power_at_start'):
        assert run[field] == reference[field], field
    assert run['power_at_start'] == run['power_at_end']
    case, = run['cases']
    row, = run['rows']
    (saved,) = [c for c in reference['cases'] if c['id'] == case['id']]
    assert saved == case and row['case'] == case['id']
    depth = len(case['tokens'])
    assert (depth, run['outputs'], row['prefill_rows'], row['arm'], row['repeat']) == (65, 3, 32, 'default', 0)
    expected_ids = {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case['id']}
    assert expected_ids == {tuple(row['output_ids'])}
    counts = Counter()
    registers = set()
    for event in trace:
        name = ''.join(event['Kernel_Name'].split())
        if TILED in name:
            assert CHECKED in name, event['Kernel_Name']
            assert int(event['Scratch_Size']) == 0
            registers.add(int(event['VGPR_Count']))
            counts['complete_tiles'] += 1
        elif SINGLE in name:
            counts['singleton_tiles'] += 1
        else:
            continue
        assert int(event['End_Timestamp']) > int(event['Start_Timestamp'])
        assert [int(event[f'Workgroup_Size_{axis}']) for axis in 'XYZ'] == [128, 1, 1]
    assert counts == {key: 2 * n for key, n in counts_for(depth, run['outputs']).items()}
    return dict(dispatches=dict(counts), checked_kernel=CHECKED, vgprs=sorted(registers),
                scratch_bytes=0, output_ids=row['output_ids'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()), csv.DictReader(f))
    print(json.dumps(result, indent=2, allow_nan=False))
