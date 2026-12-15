"""Compare serial and four-worker wrapped Hy4 attention in public requests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
import os
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench
from wrapped_mla_screen import ARMS, WORKERS, parallel

ENGINE = 'hy4-wrapped-mla-ab'


def main():
    if os.environ.get('OPENBLAS_NUM_THREADS') != '1' or os.environ.get('OMP_NUM_THREADS') != '1':
        raise RuntimeError('this comparison requires single-threaded BLAS')
    assert len(os.sched_getaffinity(0)) >= WORKERS
    native = bench.native
    serial = Hy4Session._attend_chunk

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate, \
             ThreadPoolExecutor(WORKERS, thread_name_prefix='hy4-wrap-ab') as pool:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                wrap_ns = worker_calls = projections = 0
                digest, counts = sha256(), Counter()
                first = None
                logits = Hy4Session._logits

                def observe(s, x):
                    nonlocal first, projections
                    value = logits(s, x)
                    assert np.isfinite(value).all()
                    digest.update(memoryview(value).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return value

                def attend(s, layer, positions, query, latent, kr, index, sinks, scale, base):
                    nonlocal wrap_ns, worker_calls
                    keys = s.keys[layer]
                    pos = int(positions[0])
                    if (index is not None or not s.cfg.sliding[layer] or pos < len(keys)
                            or len(query) != s.weights.prefill_rows or not WORKERS <= len(query) <= len(keys)):
                        return serial(s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    assert pos == s.position and len(keys) == 512
                    counts[pos] += 1
                    start = perf_counter_ns()
                    if arm == 'workers4':
                        value = parallel(keys, positions, query, latent, kr, sinks, scale, pool)
                        worker_calls += 1
                    else:
                        value = serial(s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    wrap_ns += perf_counter_ns() - start
                    return value

                with patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Session, '_attend_chunk', attend):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                assert counts == {pos: 30 for pos in range(512, len(tokens) - 31, 32)}
                assert worker_calls == (sum(counts.values()) if arm == 'workers4' else 0)
                return dict(row, wrapped_calls=dict(counts), parallel_calls=worker_calls, wrapped_ns=wrap_ns,
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
