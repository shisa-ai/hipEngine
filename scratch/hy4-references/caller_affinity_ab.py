"""Compare caller CPU affinity through public Hy4 generation without changing router placement."""
import os
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-caller-affinity-ab'
ARMS = ('default', 'local4')


def local_cores(allowed, root=Path('/sys/devices/system/cpu')):
    domains = {}
    for cpu in sorted(allowed):
        node = root / f'cpu{cpu}'
        cache, = (p for p in (node / 'cache').glob('index*') if (p / 'level').read_text().strip() == '3')
        domain = (cache / 'shared_cpu_list').read_text().strip()
        core = (node / 'topology/thread_siblings_list').read_text().strip()
        domains.setdefault(domain, {}).setdefault(core, cpu)
    groups = sorted(tuple(cpus.values()) for cpus in domains.values() if len(cpus) >= 4)
    if not groups:
        raise RuntimeError('need four allowed physical cores sharing one L3 cache')
    return set(groups[0][:4])


@contextmanager
def caller_affinity(mask):
    previous = os.sched_getaffinity(0)
    if mask != previous:
        os.sched_setaffinity(0, mask)
    try:
        if os.sched_getaffinity(0) != mask:
            raise RuntimeError('requested inference caller affinity is unavailable')
        yield
    finally:
        if os.sched_getaffinity(0) != previous:
            os.sched_setaffinity(0, previous)


def main():
    native = bench.native
    original = Hy4Weights._project_router_tiles
    allowed = os.sched_getaffinity(0)
    local = local_cores(allowed)
    assert local < allowed

    @contextmanager
    def native_ab(args):
        pool = worker_masks = None
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                nonlocal pool, worker_masks
                assert arm in ARMS and os.sched_getaffinity(0) == allowed
                mask = allowed if arm == 'default' else local
                digest = sha256()
                projections = router_calls = 0
                first = None
                logits = Hy4Session._logits

                def observe_router(w, matrix, x):
                    nonlocal router_calls, pool, worker_masks
                    assert w._threaded_router
                    if pool is None:
                        assert arm == 'default'  # The harness warms this arm first.
                        result = original(w, matrix, x)
                        pool = w._router_pool
                        assert pool is not None
                        # Force all workers to start before narrowing the caller's
                        # mask; a newly created thread would inherit that mask.
                        ready = Barrier(4, timeout=10)

                        def worker_mask():
                            ready.wait()
                            return sorted(os.sched_getaffinity(0))

                        jobs = [pool.submit(worker_mask) for _ in range(4)]
                        worker_masks = [job.result(timeout=12) for job in jobs]
                        assert worker_masks == [sorted(allowed)] * 4
                    else:
                        assert w._router_pool is pool
                        result = original(w, matrix, x)
                    router_calls += 1
                    return result

                def observe_logits(s, hidden):
                    nonlocal first, projections
                    value = logits(s, hidden)
                    assert np.isfinite(value).all()
                    digest.update(memoryview(value).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return value

                with caller_affinity(mask), patch.object(Hy4Session, '_logits', observe_logits), \
                     patch.object(Hy4Weights, '_project_router_tiles', observe_router):
                    row = generate(tokens, outputs, arm)
                assert os.sched_getaffinity(0) == allowed
                assert projections == outputs and row['prefill_rows'] == 32
                chunks, tail = divmod(len(tokens), 32)
                assert router_calls == 41 * (chunks + (tail > 1))
                return dict(row, caller_cpus=sorted(mask), available_cpus=sorted(allowed),
                            router_worker_cpus=worker_masks, router_calls=router_calls,
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
