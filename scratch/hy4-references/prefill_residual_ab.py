"""Measure Hy4 request-owned residual scratch against the allocating update."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-prefill-residual-ab'
ARMS = ('allocate', 'reuse')


def main():
    native = bench.native
    reuse = Hy4Session._prefill_residual

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                calls = fallbacks = projections = 0
                first = session = None
                digest = sha256()
                logits = Hy4Session._logits

                def update(s, x, delta, post):
                    nonlocal calls, fallbacks, session
                    if session is None:
                        session = s
                    assert s is session
                    calls += 1
                    if arm == 'allocate':
                        return x + delta[:, None, :] * post[..., None]
                    result = reuse(s, x, delta, post)
                    fallbacks += result is not x
                    return result

                def observe(s, x):
                    nonlocal first, projections
                    result = logits(s, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with patch.object(Hy4Session, '_prefill_residual', update), \
                     patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, arm)
                width = row['prefill_rows']
                chunks, tail = divmod(len(tokens), width)
                assert width == 32 and projections == outputs and session is not None
                assert calls == 2 * session.cfg.layers * (chunks + (tail > 1))
                scratch = session._residual_scratch
                if arm == 'allocate':
                    assert scratch is None
                else:
                    assert fallbacks == 0 and scratch.size == width * session.cfg.hc * session.cfg.hidden
                return dict(row, residual_calls=calls, residual_fallbacks=fallbacks,
                            scratch_bytes=0 if scratch is None else scratch.nbytes,
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
