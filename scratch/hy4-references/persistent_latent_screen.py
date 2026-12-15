"""Measure a contiguous Hy4 value cache including the new row writes."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import threaded_mla_screen as capture

ARMS = ('strided', 'contiguous')
REPEATS = 12


def measure(calls, attend, _pool2, _pool4):
    _, keys, latent, sinks, scale = calls[-1]
    start = len(keys) - len(calls)
    lengths = [len(k) for _, k, _, _, _ in calls]
    assert lengths == list(range(start + 1, len(keys) + 1))
    assert not latent.flags.c_contiguous and latent.strides == keys.strides
    assert all(k.ctypes.data == keys.ctypes.data and v.ctypes.data == latent.ctypes.data
               and b is sinks and s == scale for _, k, v, b, s in calls)

    # The prefix was written by previous chunks in this model of a persistent
    # cache. Do not charge a whole-prefix copy to the current chunk.
    values = np.empty(latent.shape, dtype=latent.dtype)
    values[:start] = latent[:start]
    values[start:].fill(np.nan)
    queries = [q for q, *_ in calls]
    out = np.empty((len(calls), queries[0].shape[0], latent.shape[-1]), dtype=latent.dtype)

    def run(arm):
        use_contiguous = arm == 'contiguous'
        for j, q in enumerate(queries):
            pos = start + j
            if use_contiguous:
                values[pos] = latent[pos]
            active = (values if use_contiguous else latent)[:pos + 1]
            out[j] = attend(q, keys[:pos + 1], active, sinks, scale)

    run('strided')
    assert np.isfinite(out).all()
    expected = out.copy().view('u4')
    run('contiguous')
    np.testing.assert_array_equal(out.view('u4'), expected)
    samples = {arm: [] for arm in ARMS}
    for repeat in range(REPEATS):
        for arm in ARMS if repeat % 2 == 0 else ARMS[::-1]:
            t0 = perf_counter_ns()
            run(arm)
            samples[arm].append(perf_counter_ns() - t0)
            np.testing.assert_array_equal(out.view('u4'), expected)
    q = np.stack(queries)
    return dict(heads=q.shape[1], lengths=lengths, input_sha256=sha256(q.tobytes() + keys.tobytes()).hexdigest(),
                output_sha256=sha256(expected.tobytes()).hexdigest(), incremental_write_bytes=latent[start:].nbytes,
                samples_ns=samples, speedup={'contiguous': median(samples['strided']) / median(samples['contiguous'])})


if __name__ == '__main__':
    with patch.multiple(capture, measure=measure, __doc__=__doc__):
        capture.main()
