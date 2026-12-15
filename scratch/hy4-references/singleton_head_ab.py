"""Measure Hy4 implicit singleton head indexing through public generation."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.core.hip import HipRuntime
from hipengine.core.runtime import MemcpyKind
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-singleton-head-ab'
ARMS = ('explicit', 'implicit')


def main():
    native, project, attend = bench.native, Hy4Weights.project_heads, Hy4Session._attention

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                phase, owner = None, None
                copy = HipRuntime.memcpy
                calls, uploads, bytes_uploaded = Counter(), Counter(), Counter()
                projections = 0
                digest, first = sha256(), None
                logits = Hy4Session._logits

                def attention(s, layer, x):
                    nonlocal phase
                    assert phase is None
                    phase = 'decode' if s.position >= len(tokens) else 'prefill'
                    try:
                        return attend(s, layer, x)
                    finally:
                        phase = None

                def observe_copy(rt, dst, src, size, kind):
                    if owner is not None and rt is owner.runtime and dst == owner._indices and kind == MemcpyKind.HOST_TO_DEVICE:
                        uploads[phase] += 1
                        bytes_uploaded[phase] += size
                    return copy(rt, dst, src, size, kind)

                def heads(w, name, x):
                    nonlocal owner
                    if phase is None:
                        assert len(x) > 1
                        return project(w, name, x)
                    assert len(x) == 1 and w._head_pairs is not None and owner is None
                    calls[phase] += 1
                    owner = w
                    try:
                        if arm == 'implicit':
                            return project(w, name, x)
                        return w.linear(name, x[0], np.arange(x.shape[1]))[None]
                    finally:
                        owner = None

                def observe_logits(s, x):
                    nonlocal projections, first
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(HipRuntime, 'memcpy', observe_copy), \
                     patch.object(Hy4Session, '_attention', attention), \
                     patch.object(Hy4Session, '_logits', observe_logits), \
                     patch.object(Hy4Weights, 'project_heads', heads):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                assert calls['decode'] == 84 * (outputs - 1)
                assert calls['prefill'] == 84 * (len(tokens) % 32 == 1)
                assert uploads == (calls if arm == 'explicit' else Counter())
                return dict(row, singleton_calls=dict(calls), head_index_uploads=dict(uploads),
                            head_index_bytes=dict(bytes_uploaded), prefill_logits_sha256=first,
                            logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
