"""Compare serial and four-worker Hy4 activation through public generation."""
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
from threaded_activation_screen import apply

ENGINE = 'hy4-threaded-activation-ab'
ARMS = ('serial', 'workers4')


def main():
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) >= 4
    native = bench.native
    serial = Hy4Session._prefill_expert_activation

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate, \
             ThreadPoolExecutor(max_workers=3, thread_name_prefix='hy4-activation-ab') as pool:
            def call(tokens, outputs, arm):
                widths = Counter()
                digest = sha256()
                projections = activation_ns = threaded_calls = allocations = scratch_bytes = 0
                first_digest = None
                logits = Hy4Session._logits

                def observe(s, hidden):
                    nonlocal projections, first_digest
                    out = logits(s, hidden)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if not projections:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                def activation(s, gate, up, limit):
                    nonlocal activation_ns, threaded_calls, allocations, scratch_bytes
                    assert gate.ndim == 3 and len(gate) > 1 and gate.shape == up.shape
                    assert gate.dtype == up.dtype == np.float32
                    assert s.position + len(gate) <= s._prompt_length == len(tokens)
                    widths[len(gate)] += 1
                    before = s._activation_scratch
                    start = perf_counter_ns()
                    if len(gate) == s.weights.prefill_rows and arm == 'workers4':
                        assert gate.flags.c_contiguous and up.flags.c_contiguous
                        size = gate.size
                        scratch = before
                        if scratch is None or scratch[0].size < size:
                            scratch = tuple(np.empty(size, dtype=dtype) for dtype in (np.float32,) * 3 + (np.bool_,))
                            s._activation_scratch = scratch
                        views = tuple(buf[:size].reshape(gate.shape) for buf in scratch)
                        out = apply(pool, 4, gate, up, limit, views)
                        threaded_calls += 1
                    else:
                        out = serial(s, gate, up, limit)
                    activation_ns += perf_counter_ns() - start
                    if s._activation_scratch is not before:
                        allocations += 1
                        scratch_bytes = sum(buf.nbytes for buf in s._activation_scratch)
                    return out

                with patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Session, '_prefill_expert_activation', activation):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                chunks, tail = divmod(len(tokens), 32)
                expected = {32: 41 * chunks} if chunks else {}
                if tail > 1:
                    expected[tail] = 41
                assert widths == expected
                assert threaded_calls == (41 * chunks if arm == 'workers4' else 0)
                assert allocations == int(bool(expected))
                assert scratch_bytes == 13 * max(expected, default=0) * 16 * 1536
                return dict(row, chunk_widths=widths, activation_ns=activation_ns,
                            threaded_calls=threaded_calls, scratch_allocations=allocations,
                            scratch_bytes=scratch_bytes, cpu_affinity=cpus,
                            prefill_logits_sha256=first_digest, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
