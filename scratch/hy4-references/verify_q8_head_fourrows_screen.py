"""Verify the Hy4 four-token head projection replay and its kernel trace."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

from q8_head_fourrows_screen import ARMS, LAYERS, OFFSETS, ROLES, SAMPLES


def verify(run, traced, ref, events):
    cases = {c['id'] for c in ref['cases'] if len(c['tokens']) == 545}
    assert len(cases) == 2
    expected_cases = {(case, offset, f'blk.{layer}.{role}') for case in cases
                      for offset in OFFSETS for layer in LAYERS for role in ROLES}
    fixtures = run['fixtures']
    assert traced['fixtures'] == fixtures and len(fixtures) == 4
    summary = {}
    for label, packet in (('unprofiled', run), ('profiled', traced)):
        assert set(packet['controls']) == cases
        for case, ids in packet['controls'].items():
            assert {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case} == {tuple(ids)}
        rows = packet['rows']
        assert len(rows) == len(expected_cases) == 36
        assert {(r['case'], r['offset'], r['tensor']) for r in rows} == expected_cases
        for r in rows:
            t, h, k = r['shape']
            assert t == 32 and h in (32, 64)
            dims = {'attn_k_b.weight': (192, 512), 'attn_v_b.weight': (512, 256)}
            assert (k, r['n']) == dims[r['tensor'].split('.', 2)[2]]
            for f in ('operand_sha256', 'output_sha256'):
                assert len(bytes.fromhex(r[f])) == 32
            samples = r['samples_ns']
            assert set(samples) == set(ARMS)
            assert all(len(s) == SAMPLES and all(type(n) is int and n > 0 for n in s) for s in samples.values())
            assert isclose(r['speedup'], median(samples['pair']) / median(samples['four']))
        groups = {'all': rows}
        groups.update({f'{role}:{h}': [r for r in rows if r['tensor'].endswith(role) and r['shape'][1] == h]
                       for role in ROLES for h in (32, 64)})
        assert all(groups.values())
        summary[label] = {g: dict(cases=len(rs), speedup=geometric_mean(r['speedup'] for r in rs),
                                  wins=sum(r['speedup'] > 1 for r in rs)) for g, rs in groups.items()}
    for r, s in zip(run['rows'], traced['rows'], strict=True):
        assert all(r[f] == s[f] for f in ('case', 'offset', 'tensor', 'shape', 'n', 'operand_sha256', 'output_sha256'))
    samples = {arm: [] for arm in ARMS}
    for e in events:
        arm = next((a for a in ARMS if f'gguf_q8_0_head_{a}rows_f32_kernel(' in e['Kernel_Name']), None)
        if arm is None:
            continue
        assert tuple(int(e[f'Workgroup_Size_{a}']) for a in 'XYZ') == (128, 1, 1)
        ns = int(e['End_Timestamp']) - int(e['Start_Timestamp'])
        assert ns > 0
        if arm == 'four':
            assert int(e['Grid_Size_Z']) in (1, 2, 8)
        samples[arm].append((ns, int(e['VGPR_Count']), int(e['Scratch_Size']), int(e['LDS_Block_Size'])))
    assert len(samples['four']) == 36 * (SAMPLES + 2) + len(fixtures)
    assert len(samples['pair']) > len(samples['four'])
    trace = {arm: dict(launches=len(values), median_ns=median(v[0] for v in values),
                       vgprs=sorted({v[1] for v in values}), scratch_bytes=sorted({v[2] for v in values}),
                       lds_bytes=sorted({v[3] for v in values})) for arm, values in samples.items()}
    return dict(exact_operands=36, exact_fixtures=len(fixtures), timing=summary, trace=trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'traced', 'reference', 'trace'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(x.read_bytes()) for x in (args.run, args.traced, args.reference)), csv.DictReader(f))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
