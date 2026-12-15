"""Compare 32- and 64-token Hy4 prompt chunks on the current production kernels."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime import hy4_weights
from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-prefill-width64-ab'
WIDTHS = {'rows32': 32, 'rows64': 64}


def main():
    native = bench.native
    original_init = hy4_weights.Hy4Weights.__init__
    chunk = Hy4Session.prefill_chunk

    @contextmanager
    def native_ab(args):
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            original_init(self, *a, **kw)
            owner = self

        # Allocate the same scratch in both arms. The wider guard also keeps
        # the existing tiled kernels eligible for the 64-row arm.
        with patch.object(hy4_weights, 'HY4_PREFILL_ROWS', max(WIDTHS.values())), \
             patch.object(hy4_weights.Hy4Weights, '__init__', capture), \
             native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            assert owner is not None and owner.prefill_rows == 32
            assert owner._head_pairs is not None and owner._pair_rows is not None

            def call(tokens, outputs, arm):
                width = WIDTHS[arm]
                sizes = []
                digest = sha256()
                projections = 0
                first = None
                logits = Hy4Session._logits

                def observe_chunk(s, ids, **kw):
                    assert s.weights is owner and s.position == sum(sizes)
                    sizes.append(len(ids))
                    return chunk(s, ids, **kw)

                def observe_logits(s, x):
                    nonlocal first, projections
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(owner, 'prefill_rows', width), \
                     patch.object(Hy4Session, 'prefill_chunk', observe_chunk), \
                     patch.object(Hy4Session, '_logits', observe_logits):
                    row = generate(tokens, outputs, arm)
                full, tail = divmod(len(tokens), width)
                assert sizes == [width] * full + ([tail] if tail else [])
                assert projections == outputs and row['prefill_rows'] == width
                return dict(row, chunk_sizes=sizes, prefill_logits_sha256=first,
                            logits_sha256=digest.hexdigest())

            yield call

    assert hy4_weights.HY4_PREFILL_ROWS == 32
    with patch.dict(bench.AB_ARMS, {ENGINE: tuple(WIDTHS)}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
