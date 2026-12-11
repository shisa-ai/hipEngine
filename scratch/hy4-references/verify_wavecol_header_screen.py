"""Verify exact Hy4 Q4_K header replay and candidate kernel dispatch."""
import argparse
import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

ARMS = ('bytes', 'words')
KERNEL = 'gguf_q4_k_selected_wavecol_pairrows_f32'


def verify(screen, traced, reference, trace_path):
    def key(row):
        return tuple(row[k] for k in ('case', 'offset', 'layer', 'role'))

    controls = reference['screen']['controls']
    assert screen['controls'] == traced['controls'] == controls and len(controls) == 2
    baseline = {key(r): r for r in reference['screen']['rows']}
    assert len(baseline) == 36
    expected_keys = {(c, p, l, r) for c in controls for p in (0, 64, 96)
                     for l in (1, 21, 41) for r in ('gate_up', 'down')}
    assert set(baseline) == expected_keys

    def validate(run):
        rows = run['rows']
        assert len(rows) == 36 and {key(r) for r in rows} == expected_keys
        speedups = defaultdict(list)
        paired = defaultdict(list)
        for r in rows:
            ref = baseline[key(r)]
            for field in ('rows', 'x_rows', 'pairs', 'n', 'k', 'output_sha256'):
                assert r[field] == ref[field], (key(r), field)
            assert r['exact'] is True and len(bytes.fromhex(r['output_sha256'])) == 32
            samples = r['samples_ns']
            assert set(samples) == set(ARMS)
            for values in samples.values():
                assert len(values) == 12 and all(type(x) is int and x > 0 for x in values)
            ratio = median(samples['bytes']) / median(samples['words'])
            assert isclose(ratio, r['speedup']['words'], rel_tol=1e-12)
            speedups[r['role']].append(ratio)
            paired[r['role']].extend(b / w for b, w in zip(samples['bytes'], samples['words'], strict=True))
        result = {}
        for role, ratios in speedups.items():
            assert len(ratios) == 18
            speedup = geometric_mean(ratios)
            wins = sum(x > 1 for x in ratios)
            assert run['summary']['words'][role] == dict(speedup=speedup, wins=wins)
            result[role] = dict(speedup=speedup, operand_wins=wins, operands=len(ratios),
                                paired_wins=sum(x > 1 for x in paired[role]), pairs=len(paired[role]))
        return result

    timing = validate(screen)
    validate(traced)
    events = defaultdict(list)
    with trace_path.open(newline='') as f:
        for r in csv.DictReader(f):
            name = r['Kernel_Name']
            if f'{KERNEL}_words_kernel(' in name:
                arm = 'words'
            elif f'{KERNEL}_kernel(' in name:
                arm = 'bytes'
            else:
                continue
            assert tuple(int(r['Workgroup_Size_' + axis]) for axis in 'XYZ') == (128, 1, 1)
            ns = int(r['End_Timestamp']) - int(r['Start_Timestamp'])
            assert ns > 0
            events[arm].append((ns, int(r['VGPR_Count']), int(r['Scratch_Size'])))
    # Each of 18 input sets has two gate/up and one down launch per arm,
    # for one correctness pass plus 12 timed passes. Stock also generates.
    assert len(events['words']) == (2 + 1) * 18 * 13
    assert len(events['bytes']) > len(events['words'])
    trace = {arm: dict(launches=len(rows), median_ns=median(r[0] for r in rows),
                       vgprs=sorted({r[1] for r in rows}), scratch_bytes=sorted({r[2] for r in rows}))
             for arm, rows in events.items()}
    return dict(exact_operands=36, timing=timing, trace=trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                            args.trace), indent=2, allow_nan=False))
