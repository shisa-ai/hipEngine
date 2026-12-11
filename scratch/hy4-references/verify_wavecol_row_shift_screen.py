"""Verify paired Hy4 Q4_K row-shift timing and dispatch against the saved header screen."""
import argparse
from collections import defaultdict
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median


def verify(screen, traced, reference, trace_path):
    def key(row):
        return tuple(row[field] for field in ('case', 'offset', 'layer', 'role'))

    saved = reference['screen']
    assert screen['controls'] == traced['controls'] == saved['controls']
    expected = {key(r): r for r in saved['rows']}
    assert len(expected) == 36 and len(saved['controls']) == 2

    def timings(run):
        assert len(run['rows']) == 36 and {key(r) for r in run['rows']} == expected.keys()
        ratios = defaultdict(list)
        wins = defaultdict(int)
        for r in run['rows']:
            for field in ('rows', 'x_rows', 'pairs', 'n', 'k', 'output_sha256'):
                assert r[field] == expected[key(r)][field], (key(r), field)
            assert r['exact'] is True and len(bytes.fromhex(r['output_sha256'])) == 32
            assert (r['rows'], r['x_rows']) == (512, 32 if r['role'] == 'gate_up' else 512)
            # The reused replay harness calls these arms bytes and words; both read aligned headers.
            samples = r['samples_ns']
            assert set(samples) == {'bytes', 'words'}
            for ns in samples.values():
                assert len(ns) == 12 and all(type(x) is int and x > 0 for x in ns)
            divide, shift = (samples[k] for k in ('bytes', 'words'))
            ratio = median(divide) / median(shift)
            assert isclose(ratio, r['speedup']['words'], rel_tol=1e-12)
            ratios[r['role']].append(ratio)
            wins[r['role']] += sum(d > s for d, s in zip(divide, shift, strict=True))
        result = {}
        for role, values in ratios.items():
            assert len(values) == 18
            speedup, operand_wins = geometric_mean(values), sum(x > 1 for x in values)
            assert run['summary']['words'][role] == dict(speedup=speedup, wins=operand_wins)
            result[role] = dict(speedup=speedup, operand_wins=operand_wins, operands=len(values),
                                paired_wins=wins[role], pairs=12 * len(values))
        return result

    timing, traced_timing = timings(screen), timings(traced)
    events = defaultdict(list)
    prefix = 'gguf_q4_k_selected_wavecol_pairrows_f32'
    with trace_path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            name = row['Kernel_Name']
            if prefix not in name:
                continue
            arm = 'shift' if prefix + '_shift_kernel<true>(' in name else 'divide'
            assert arm == 'shift' or prefix + '_kernel<true>(' in name, name
            assert tuple(int(row[f'Workgroup_Size_{a}']) for a in 'XYZ') == (128, 1, 1)
            ns = int(row['End_Timestamp']) - int(row['Start_Timestamp'])
            assert ns > 0
            events[arm].append((ns, int(row['VGPR_Count']), int(row['Scratch_Size'])))
    # The control also feeds generation; its raw kernel median is not a paired measurement.
    assert len(events['shift']) == 3 * 18 * 13 and len(events['divide']) > len(events['shift'])
    trace = {arm: dict(launches=len(rows), median_ns=median(r[0] for r in rows),
                       vgprs=sorted({r[1] for r in rows}), scratch_bytes=sorted({r[2] for r in rows}))
             for arm, rows in events.items()}
    return dict(exact_operands=36, timing=timing, traced_timing=traced_timing, trace=trace)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                            args.trace), indent=2, allow_nan=False))
