"""Validate the Hy4 resident attention-output replay and its multiply launches."""
import argparse
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

from attn_output_resident_screen import ARMS, LAYERS, OFFSETS, REPEATS


def verify(run, traced, reference, events):
    cases = {case['id'] for case in reference['cases'] if len(case['tokens']) == 545}
    assert len(cases) == 2
    expected_cases = {(case, offset, layer) for case in cases for offset in OFFSETS for layer in LAYERS}
    expected_controls = {}
    for case in cases:
        ids, = {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case}
        expected_controls[case] = list(ids)

    summaries = {}
    replay_counts = Counter()
    for label, packet in (('unprofiled', run), ('profiled', traced)):
        assert packet['controls'] == expected_controls
        rows = packet['rows']
        assert len(rows) == len(expected_cases)
        assert {(r['case'], r['offset'], r['layer']) for r in rows} == expected_cases
        for row in rows:
            t, heads, rank = row['shape']
            assert (t, rank) == (32, 512) and heads == (64 if row['layer'] == 20 else 32)
            assert row['gate_shape'] == [t, heads * 256] and row['output_shape'] == [t, 3072]
            x_bytes, gate_bytes, y_bytes = (t * heads * rank * 4, t * heads * 256 * 4, t * 3072 * 4)
            upload, download = 'HOST_TO_DEVICE', 'DEVICE_TO_HOST'
            common = [[upload, x_bytes], [upload, gate_bytes], [download, y_bytes]]
            assert row['copies'] == {'resident': common, 'host': [common[0], [download, gate_bytes], *common[1:]]}
            for field in ('operand_sha256', 'gate_sha256', 'output_sha256'):
                assert len(bytes.fromhex(row[field])) == 32
            samples = row['samples_ns']
            assert set(samples) == set(ARMS)
            assert all(len(v) == REPEATS and all(type(n) is int and n > 0 for n in v) for v in samples.values())
            ratio = median(samples['host']) / median(samples['resident'])
            assert isclose(row['speedup'], ratio)
            if label == 'profiled':
                # One copy-plan check, two warmups, then REPEATS timed calls.
                replay_counts[t * heads * 256] += REPEATS + 3
        groups = {'all': rows, **{str(h): [r for r in rows if r['shape'][1] == h] for h in (32, 64)}}
        summaries[label] = {k: dict(cases=len(v), speedup=geometric_mean(r['speedup'] for r in v),
                                    wins=sum(r['speedup'] > 1 for r in v)) for k, v in groups.items()}

    fields = ('case', 'offset', 'layer', 'shape', 'gate_shape', 'output_shape',
              'operand_sha256', 'gate_sha256', 'output_sha256', 'copies')
    for r, s in zip(run['rows'], traced['rows'], strict=True):
        assert all(r[k] == s[k] for k in fields)

    samples = []
    grids = Counter()
    for event in events:
        if 'hipengine_mtp_mul_f32_kernel' not in event['Kernel_Name']:
            continue
        ns = int(event['End_Timestamp']) - int(event['Start_Timestamp'])
        assert ns > 0 and int(event['Scratch_Size']) == 0
        assert tuple(int(event[f'Workgroup_Size_{axis}']) for axis in 'XYZ') == (256, 1, 1)
        assert tuple(int(event[f'Grid_Size_{axis}']) for axis in 'YZ') == (1, 1)
        grids[int(event['Grid_Size_X'])] += 1
        samples.append(ns)
    assert grids == replay_counts
    return dict(exact_operands=len(expected_cases), timing=summaries,
                trace=dict(multiply_launches=len(samples), grids=dict(grids), median_ns=median(samples)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as stream:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.run, args.traced, args.reference)),
                        csv.DictReader(stream))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
