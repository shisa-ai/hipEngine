"""Compare batched Hy4 expert selection with the previous row-by-row selector."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime import hy4_runner as runner
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-expert-selection-ab'
ARMS = ('scalar', 'batch')


def select_rows(logits, bias, k, scale):
    return tuple(map(np.stack, zip(*(runner.select_experts(row, bias, k, scale) for row in logits))))


def main():
    native = bench.native
    select_batch = runner._select_experts_chunk

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                chunk_widths = Counter()
                digest = sha256()
                projections, prefill_digest = 0, None
                original_logits = runner.Hy4Session._logits
                select = {'scalar': select_rows, 'batch': select_batch}[arm]

                def observe(s, hidden):
                    nonlocal projections, prefill_digest
                    out = original_logits(s, hidden)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        prefill_digest = digest.hexdigest()
                    projections += 1
                    return out

                def selection(logits, bias, k, scale):
                    assert logits.ndim == 2 and len(logits) > 1
                    chunk_widths[len(logits)] += 1
                    return select(logits, bias, k, scale)

                with patch.object(runner.Hy4Session, '_logits', observe), \
                     patch.object(runner, '_select_experts_chunk', selection):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs
                width = row['prefill_rows']
                chunks, tail = divmod(len(tokens), width)
                expected = {width: 41 * chunks}
                if tail > 1:
                    expected[tail] = 41
                assert chunk_widths == expected
                return dict(row, chunk_widths=chunk_widths, prefill_logits_sha256=prefill_digest,
                            logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
