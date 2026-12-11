"""Separate HIP copy-call wall time from device activity in a Hy4 ROCm trace."""
import argparse
import json
from pathlib import Path

from reduce_phase_profile import rows
from scripts.gguf_c1_decode_attribution import _union_ns


def split_copy_time(calls, kernels, copies):
    call_ns = _union_ns(calls)
    kernel_ns = _union_ns(kernels)
    device_ns = _union_ns(kernels + copies)
    # Subtract the common time from each union; give kernels priority if a
    # copy and kernel overlap. These are timeline overlaps, not causal waits.
    with_kernel = call_ns + kernel_ns - _union_ns(calls + kernels)
    with_device = call_ns + device_ns - _union_ns(calls + kernels + copies)
    assert 0 <= with_kernel <= with_device <= call_ns
    return dict(copy_api_ns=call_ns, overlapping_kernel_ns=with_kernel,
                overlapping_copy_only_ns=with_device - with_kernel,
                without_device_activity_ns=call_ns - with_device)


def summarize(root):
    markers = [r for r in rows(root, 'marker_api') if r['Function'] in ('prefill', 'decode')]
    assert len(markers) == 2 and {r['Function'] for r in markers} == {'prefill', 'decode'}
    calls = [r for r in rows(root, 'hip_api') if r['Function'] == 'hipMemcpy']
    kernels = rows(root, 'kernel')
    copies = rows(root, 'memory_copy')
    result = {}
    for marker in markers:
        lo, hi = (int(marker[k]) for k in ('Start_Timestamp', 'End_Timestamp'))
        assert lo < hi

        def clip(events):
            windows = [(max(lo, int(e['Start_Timestamp'])), min(hi, int(e['End_Timestamp'])))
                       for e in events]
            return [(start, end) for start, end in windows if start < end]

        c, k, d = map(clip, (calls, kernels, copies))
        assert c and k and d
        result[marker['Function']] = dict(copy_api_calls=len(c), copy_events=len(d),
                                          copy_device_union_ns=_union_ns(d),
                                          **split_copy_time(c, k, d))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.trace_dir), indent=2))
