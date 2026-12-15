"""Pair serial and four-worker Hy4 host attention in public greedy requests."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from hashlib import sha256
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime import hy4_runner as runner
from scripts import hy4_ar_bench as bench

ENGINE = 'threaded-mla-ab'
ARMS = ('serial', 'workers4')
MIN_PREFIX = 128
WORKERS = 4


def reason(session, layer, start, rows):
    end = start + rows
    if rows != session.weights.prefill_rows or rows < WORKERS:
        return 'partial'
    if start < MIN_PREFIX:
        return 'short'
    if end > len(session.keys[layer]):
        return 'wrap'
    if layer in session.pools and end > session.cfg.index_top_k:
        return 'sparse'
    return 'eligible'


def attend_prefixes(session, layer, positions, query, latent, kr, index, sinks, scale, base, pool):
    rank = session.cfg.kv_rank
    start = int(positions[0])
    end = start + len(query)
    keys = session.keys[layer]
    # Cache slots are disjoint in this chunk. Each query reads only its old
    # causal prefix. Indexer updates still run in token order before dispatch.
    keys[start:end, :rank] = latent
    keys[start:end, rank:] = kr
    if index is not None:
        values, gates, first, queries, weights = index
        assert first >= len(query)
        for j, pos in enumerate(positions):
            selected = session._indexer_select(layer, int(pos), base, values[j], gates[j], None, None)
            assert selected == slice(0, int(pos) + 1)
    out = np.empty_like(latent, shape=(*query.shape[:2], rank))

    def span(lo, hi):
        for j in range(lo, hi):
            active = keys[:start + j + 1]
            out[j] = runner.mla_attend(query[j], active, active[:, :rank], sinks, scale)

    edges = [len(query) * j // WORKERS for j in range(WORKERS + 1)]
    jobs = [pool.submit(span, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    wait(jobs)
    for job in jobs:
        job.result()
    return out


def main():
    assert os.environ.get('OPENBLAS_NUM_THREADS') == os.environ.get('OMP_NUM_THREADS') == '1'
    assert len(os.sched_getaffinity(0)) >= WORKERS
    native = bench.native
    session = runner.Hy4Session
    serial = session._attend_chunk

    @contextmanager
    def native_ab(args):
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        with native(native_args) as generate, ThreadPoolExecutor(WORKERS) as pool:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                paths, geometry = Counter(), set()
                projections, digest = 0, sha256()
                logits = session._logits

                def observe(s, x):
                    nonlocal projections
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    projections += 1
                    return out

                def attend(s, layer, positions, query, latent, kr, index, sinks, scale, base):
                    start = int(positions[0])
                    rows = len(query)
                    selected = reason(s, layer, start, rows)
                    follow = selected == 'eligible' and arm == 'workers4'
                    paths['threaded' if follow else selected] += 1
                    geometry.add((layer, len(s.keys[layer]), layer in s.pools, s.cfg.index_top_k))
                    args = (s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    return attend_prefixes(*args, pool) if follow else serial(*args)

                with patch.object(session, '_attend_chunk', attend), patch.object(session, '_logits', observe):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs
                will_run = Counter()
                width = row['prefill_rows']
                assert len(geometry) == 42 and width == 32
                for start in range(0, len(tokens), width):
                    rows = min(len(tokens) - start, width)
                    if rows == 1:
                        continue
                    end = start + rows
                    for _, slots, indexed, top_k in geometry:
                        if rows != width:
                            will_run['partial'] += 1
                        elif start < MIN_PREFIX:
                            will_run['short'] += 1
                        elif end > slots:
                            will_run['wrap'] += 1
                        elif indexed and end > top_k:
                            will_run['sparse'] += 1
                        else:
                            will_run['eligible' if arm == 'serial' else 'threaded'] += 1
                assert paths == will_run
                return dict(row, paths=dict(paths), logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
