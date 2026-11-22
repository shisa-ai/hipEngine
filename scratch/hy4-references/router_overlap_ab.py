"""Measure overlap of Hy4's host router and independent routed-input projection."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-router-overlap-ab'
ARMS = ('serial', 'overlap')


def main():
    native, feedforward, linear = bench.native, Hy4Session._feedforward, Hy4Weights.linear

    @contextmanager
    def native_ab(args):
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        # Coordinate on a different thread than the existing router worker pool.
        # All HIP calls remain on the inference thread.
        with native(native_args) as generate, ThreadPoolExecutor(max_workers=1) as coordinator:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                scope = None
                eligible = overlaps = consumed = overlap_ns = 0
                projections = 0
                digest = sha256()
                first_digest = None
                logits = Hy4Session._logits

                def observe(s, x):
                    nonlocal projections, first_digest
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                def ffn(s, layer, x):
                    nonlocal scope, eligible
                    if (x.ndim != 2 or len(x) != s.weights.prefill_rows or layer < s.cfg.dense_layers):
                        return feedforward(s, layer, x)
                    assert scope is None and s.position + len(x) <= s._prompt_length == len(tokens)
                    prefix = f'blk.{layer}.'
                    w = s.weights
                    a, b = prefix + 'ffn_gate_inp.weight', prefix + 'ffn_routed_down.weight'
                    assert a in w._host and b in w._device and w._threaded_router
                    eligible += 1
                    scope = [w, x, a, b, None]
                    try:
                        out = feedforward(s, layer, x)
                        assert scope[4] is None
                        return out
                    finally:
                        scope = None

                def project(w, name, x, indices=None):
                    nonlocal overlaps, consumed, overlap_ns
                    if scope is None or arm == 'serial' or name not in scope[2:4]:
                        return linear(w, name, x, indices)
                    assert w is scope[0] and x is scope[1] and indices is None
                    if name == scope[2]:
                        assert scope[4] is None

                        def host_router():
                            start = perf_counter_ns()
                            result = linear(w, name, x)
                            return result, start, perf_counter_ns()

                        future = coordinator.submit(host_router)
                        try:
                            start = perf_counter_ns()
                            scope[4] = linear(w, scope[3], x)
                            end = perf_counter_ns()
                        finally:
                            result, cpu_start, cpu_end = future.result()
                        overlaps += 1
                        overlap_ns += max(0, min(end, cpu_end) - max(start, cpu_start))
                        return result
                    assert scope[4] is not None
                    staged = scope[4]
                    scope[4] = None
                    consumed += 1
                    return staged

                with patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Session, '_feedforward', ffn), \
                     patch.object(Hy4Weights, 'linear', project):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                assert eligible == 41 * (len(tokens) // 32)
                assert overlaps == consumed == (eligible if arm == 'overlap' else 0)
                return dict(row, eligible_calls=eligible, overlapped_calls=overlaps,
                            consumed_calls=consumed, projection_overlap_ns=overlap_ns,
                            prefill_logits_sha256=first_digest, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
