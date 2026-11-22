"""Compare serial Hy4 attention with combined stable and wrapped worker paths."""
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
from threaded_mla_ab import MIN_PREFIX, attend_prefixes, reason
from wrapped_mla_screen import ARMS, WORKERS, parallel

ENGINE = 'hy4-combined-mla-ab'


def route(session, layer, start, rows, index):
    path = reason(session, layer, start, rows)
    keys = session.keys[layer]
    if path == 'wrap' and index is None and session.cfg.sliding[layer] and rows <= len(keys) <= start:
        return 'wrapped'
    return 'stable' if path == 'eligible' else path


def main():
    caps = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'GOTO_NUM_THREADS', 'MKL_NUM_THREADS',
            'BLIS_NUM_THREADS', 'OPENBLAS_DEFAULT_NUM_THREADS', 'OMP_THREAD_LIMIT')
    assert len(os.sched_getaffinity(0)) >= WORKERS
    native = bench.native
    serial = Hy4Session._attend_chunk

    @contextmanager
    def native_ab(args):
        if args.engine == ENGINE + '-uncapped':
            if any(key in os.environ for key in caps):
                raise RuntimeError('the uncapped comparison requires BLAS thread overrides to be unset')
        elif os.environ.get('OPENBLAS_NUM_THREADS') != '1' or os.environ.get('OMP_NUM_THREADS') != '1':
            raise RuntimeError('the capped comparison requires single-threaded BLAS')
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate, \
             ThreadPoolExecutor(WORKERS, thread_name_prefix='hy4-combined-ab') as pool:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                paths, active, times = Counter(), Counter(), Counter()
                projections = 0
                first = None
                digest = sha256()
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
                    pos = int(positions[0])
                    assert pos == s.position
                    path = route(s, layer, pos, len(query), index)
                    paths[path] += 1
                    args = (s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    if path not in ('stable', 'wrapped'):
                        return serial(*args)
                    start = perf_counter_ns()
                    if arm == 'serial':
                        result = serial(*args)
                    elif path == 'stable':
                        result = attend_prefixes(*args, pool)
                    else:
                        result = parallel(s.keys[layer], positions, query, latent, kr, sinks, scale, pool)
                    times[path] += perf_counter_ns() - start
                    if arm == 'workers4':
                        active[path] += 1
                    return result

                with patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Session, '_attend_chunk', attend):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                assert len(tokens) % 32 == 1 and len(tokens) in (321, 577)
                clipped = 30 * len(range(512, len(tokens) - 31, 32))
                full = len(tokens) // 32
                expected = {'short': 42 * (MIN_PREFIX // 32),
                            'stable': 42 * (full - MIN_PREFIX // 32) - clipped}
                if clipped:
                    expected['wrapped'] = clipped
                assert paths == expected
                assert active == ({k: n for k, n in expected.items() if k != 'short'}
                                  if arm == 'workers4' else {})
                return dict(row, attention_routes=dict(paths), parallel_calls=dict(active),
                            attention_stage_ns=dict(times), prefill_logits_sha256=first,
                            logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS, ENGINE + '-uncapped': ARMS}), \
         patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
