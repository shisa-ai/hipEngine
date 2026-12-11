"""Compare request-local Hy4 prefill activation scratch against the previous CPU path."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from expert_activation_screen import reference
from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-expert-activation-ab'
ARMS = ('reference', 'scratch')


def main():
    native = bench.native
    original_activation = Hy4Session._prefill_expert_activation

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                digest = sha256()
                projections, first_digest = 0, None
                widths = Counter()
                allocations = scratch_bytes = activation_ns = 0
                original_logits = Hy4Session._logits

                def observe(s, hidden):
                    nonlocal projections, first_digest
                    out = original_logits(s, hidden)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                def activation(s, gate, up, limit):
                    nonlocal allocations, scratch_bytes, activation_ns
                    assert gate.ndim == 3 and len(gate) > 1
                    assert gate.dtype == up.dtype == np.float32
                    assert s.position + len(gate) <= s._prompt_length == len(tokens)
                    widths[len(gate)] += 1
                    scratch = s._activation_scratch
                    start = perf_counter_ns()
                    if arm == 'scratch':
                        out = original_activation(s, gate, up, limit)
                    else:
                        out = reference(gate, up, limit)
                    activation_ns += perf_counter_ns() - start
                    if s._activation_scratch is not scratch:
                        allocations += 1
                        scratch_bytes = sum(buf.nbytes for buf in s._activation_scratch)
                    return out

                with patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Session, '_prefill_expert_activation', activation):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs
                width = row['prefill_rows']
                chunks, tail = divmod(len(tokens), width)
                expected = {width: 41 * chunks} if chunks else {}
                if tail > 1:
                    expected[tail] = 41
                assert widths == expected
                assert allocations == int(arm == 'scratch' and bool(expected))
                assert scratch_bytes == 13 * max(expected, default=0) * 16 * 1536 * int(arm == 'scratch')
                return dict(row, chunk_widths=widths, activation_ns=activation_ns,
                            scratch_allocations=allocations, scratch_bytes=scratch_bytes,
                            prefill_logits_sha256=first_digest, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
