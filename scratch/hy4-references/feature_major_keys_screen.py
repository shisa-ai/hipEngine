"""Replay a feature-major Hy4 attention key cache on contiguous causal prefixes."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import threaded_mla_screen as capture

ARMS = ('row_major', 'feature_major')
REPEATS = 12
CAPACITY = 1024


def measure(calls, attend, _pool2, _pool4):
    _, keys, latent, sinks, scale = calls[-1]
    start = len(keys) - len(calls)
    lengths = [len(k) for _, k, _, _, _ in calls]
    assert lengths == list(range(start + 1, len(keys) + 1))
    assert keys.flags.c_contiguous and keys.dtype == np.float32 and len(keys) <= CAPACITY
    assert all(k.ctypes.data == keys.ctypes.data and v.ctypes.data == latent.ctypes.data
               and b is sinks and s == scale for _, k, v, b, s in calls)

    # Model a persistent cache; earlier chunks already populated the prefix.
    # Retain a fixed leading dimension rather than repacking each prefix.
    packed = np.empty((CAPACITY, keys.shape[1]), dtype=keys.dtype, order='F')
    packed[:start] = keys[:start]
    out = np.empty((len(calls), calls[0][0].shape[0], latent.shape[-1]), dtype=keys.dtype)

    def run(arm):
        if arm == 'row_major':
            for j, operands in enumerate(calls):
                out[j] = attend(*operands)
        else:
            # No row is overwritten on this prefix path. The updated cache is
            # read only through each query's original causal prefix.
            packed[start:len(keys)] = keys[start:]
            for j, (q, k, v, b, s) in enumerate(calls):
                out[j] = attend(q, packed[:len(k)], v, b, s)

    outputs = {}
    for arm in ARMS:
        run(arm)
        assert np.isfinite(out).all()
        outputs[arm] = out.copy()
    left, right = (outputs[arm] for arm in ARMS)
    delta = right.astype(np.float64) - left
    samples = {arm: [] for arm in ARMS}
    for repeat in range(REPEATS):
        for arm in ARMS if repeat % 2 == 0 else ARMS[::-1]:
            t0 = perf_counter_ns()
            run(arm)
            samples[arm].append(perf_counter_ns() - t0)
            np.testing.assert_array_equal(out.view('u4'), outputs[arm].view('u4'))
    q = np.stack([row[0] for row in calls])
    return dict(heads=q.shape[1], lengths=lengths, capacity=CAPACITY,
                input_sha256=sha256(q.tobytes() + keys.tobytes()).hexdigest(),
                output_sha256=sha256(left.tobytes()).hexdigest(),
                candidate_sha256=sha256(right.tobytes()).hexdigest(),
                incremental_write_bytes=keys[start:].nbytes,
                bitwise_equal=bool(np.array_equal(left.view('u4'), right.view('u4'))),
                max_abs=float(np.max(np.abs(delta))), rms=float(np.sqrt(np.mean(delta**2))),
                samples_ns=samples,
                speedup={'feature_major': median(samples['row_major']) / median(samples['feature_major'])})


if __name__ == '__main__':
    with patch.multiple(capture, measure=measure, __doc__=__doc__):
        capture.main()
