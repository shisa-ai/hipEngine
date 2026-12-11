"""Screen one packed latent plane per causal Hy4 attention chunk."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import threaded_mla_screen as capture

REPEATS = 12
ARMS = ('strided', 'packed')


def measure(calls, attend, _pool2, _pool4):
    _, keys, latent, _, _ = calls[-1]
    lengths = [len(k) for _, k, _, _, _ in calls]
    assert lengths == list(range(len(keys) - len(calls) + 1, len(keys) + 1))
    assert not latent.flags.c_contiguous and latent.strides == keys.strides
    assert all(k.ctypes.data == keys.ctypes.data and v.ctypes.data == latent.ctypes.data
               for _, k, v, _, _ in calls)

    def run(arm):
        values = np.ascontiguousarray(latent) if arm == 'packed' else None
        return np.stack([attend(q, k, v if values is None else values[:len(k)], sink, scale)
                         for q, k, v, sink, scale in calls])

    expected = run('strided')
    candidate = run('packed')
    assert candidate.shape == expected.shape and all(np.isfinite(x).all() for x in (expected, candidate))
    diff = candidate.astype(np.float64) - expected
    bitwise = bool(np.array_equal(expected.view('u4'), candidate.view('u4')))
    samples = {arm: [] for arm in ARMS}
    for repeat in range(REPEATS):
        for arm in (ARMS if repeat % 2 == 0 else ARMS[::-1]):
            start = perf_counter_ns()
            out = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(out.view('u4'), (expected if arm == 'strided' else candidate).view('u4'))
            del out
    q = np.stack([c[0] for c in calls])
    return dict(heads=q.shape[1], lengths=lengths, input_sha256=sha256(q.tobytes() + keys.tobytes()).hexdigest(),
                output_sha256=sha256(expected.tobytes()).hexdigest(),
                packed_sha256=sha256(candidate.tobytes()).hexdigest(), packed_bytes=latent.nbytes,
                bitwise_equal=bitwise, max_abs=float(np.max(np.abs(diff))),
                samples_ns=samples, speedup={'packed': median(samples['strided']) / median(samples['packed'])})


if __name__ == '__main__':
    with patch.object(capture, 'measure', measure):
        capture.main()
