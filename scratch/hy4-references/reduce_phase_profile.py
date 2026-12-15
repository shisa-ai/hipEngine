"""Reduce the two Hy4 request windows without double-counting overlapping trace events."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from scripts.gguf_c1_decode_attribution import _union_ns
from scripts.rocprof_marker_breakdown import family


def rows(root, stem):
    path, = root.rglob(f'*_{stem}_trace.csv')
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def reduce(root, host):
    markers = {r['Function']: (int(r['Start_Timestamp']), int(r['End_Timestamp']))
               for r in rows(root, 'marker_api') if r['Function'] in host['wall_ns']}
    assert set(markers) == {'prefill', 'decode'}
    assert markers['prefill'][1] <= markers['decode'][0]
    kinds = {'kernel': 'Kernel_Name', 'hip_api': 'Function', 'memory_copy': 'Direction'}
    tables = {kind: rows(root, kind) for kind in kinds}
    result = {}
    for phase, (lo, hi) in markers.items():
        assert hi > lo and abs((hi - lo) / host['wall_ns'][phase] - 1) < 0.01
        intervals = {}
        counts = {}
        sums = {}
        for kind, header in kinds.items():
            intervals[kind] = []
            counts[kind], sums[kind] = Counter(), Counter()
            for r in tables[kind]:
                start, stop = max(lo, int(r['Start_Timestamp'])), min(hi, int(r['End_Timestamp']))
                if stop <= start:
                    continue
                key = family(r[header]) if kind == 'kernel' else r[header].split('(')[0]
                intervals[kind].append((start, stop))
                counts[kind][key] += 1
                sums[kind][key] += stop - start
            assert intervals[kind], (phase, kind)
        device = intervals['kernel'] + intervals['memory_copy']
        device_union = _union_ns(device)
        combined = _union_ns(device + intervals['hip_api'])
        residual = hi - lo - combined
        assert 0 < device_union <= combined <= hi - lo and residual >= 0
        result[phase] = dict(wall_ns=hi-lo, device_union_ns=device_union,
                             hip_api_without_device_ns=combined-device_union,
                             unattributed_ns=residual,
                             dispatches=counts, event_duration_sums_ns=sums)
    return dict(performance_claim=False, host=host, phases=result)


if __name__ == '__main__':
    root, inputs, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(reduce(root, json.loads(inputs.read_text())), indent=2) + '\n')
