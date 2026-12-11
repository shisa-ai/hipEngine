"""Compare 16- and 32-token chunks without changing Hy4 production dispatch."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-prefill-width16-ab'
WIDTHS = {'rows32': 32, 'rows16': 16}


def main():
    native = bench.native
    init = Hy4Weights.__init__
    chunk = Hy4Session.prefill_chunk

    @contextmanager
    def variants(args):
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            init(self, *a, **kw)
            owner = self

        # The native hipengine arm leaves all production kernels enabled.
        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert owner is not None and owner.prefill_rows == 32
            assert all(leaf is not None for leaf in (owner._head_pairs, owner._pair_rows, owner._decode_wavecol))

            def call(tokens, outputs, arm):
                width = WIDTHS[arm]
                sizes = []
                digest = sha256()
                first = None
                projections = 0
                logits = Hy4Session._logits

                def observe_chunk(s, ids, **kw):
                    assert s.weights is owner and s.position == sum(sizes)
                    sizes.append(len(ids))
                    return chunk(s, ids, **kw)

                def observe_logits(s, x):
                    nonlocal first, projections
                    result = logits(s, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    if not projections:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with (patch.object(owner, 'prefill_rows', width),
                      patch.object(Hy4Session, 'prefill_chunk', observe_chunk),
                      patch.object(Hy4Session, '_logits', observe_logits)):
                    row = generate(tokens, outputs, arm)
                count, tail = divmod(len(tokens), width)
                assert sizes == [width] * count + ([tail] if tail else [])
                assert projections == outputs and row['prefill_rows'] == width
                return dict(row, chunk_sizes=sizes, prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: tuple(WIDTHS)}), patch.object(bench, 'native', variants):
        bench.main()


if __name__ == '__main__':
    main()
