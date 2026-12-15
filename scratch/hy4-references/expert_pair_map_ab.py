"""Compare stable expert route-map builders through public Hy4 generation."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from expert_pair_map_screen import scan_pair_map
from hipengine.runtime import hy4_weights
from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-expert-pair-map-ab'
ARMS = ('repeat', 'scan')


def main():
    native = bench.native
    repeat = hy4_weights._expert_pair_map

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                build = dict(zip(ARMS, (repeat, scan_pair_map), strict=True))[arm]
                widths = Counter()
                logits_digest, map_digest = sha256(), sha256()
                first = None
                projections = map_ns = 0
                logits = Hy4Session._logits

                def observe_map(ids):
                    nonlocal map_ns
                    assert ids.ndim == 2 and len(ids) > 1
                    start = perf_counter_ns()
                    out = build(ids)
                    map_ns += perf_counter_ns() - start
                    widths[len(ids)] += 1
                    map_digest.update(len(out).to_bytes(4, 'little'))
                    map_digest.update(memoryview(out).cast('B'))
                    return out

                def observe_logits(s, x):
                    nonlocal first, projections
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    logits_digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first = logits_digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(hy4_weights, '_expert_pair_map', observe_map), \
                     patch.object(Hy4Session, '_logits', observe_logits):
                    row = generate(tokens, outputs, arm)
                assert row['prefill_rows'] == 32 and projections == outputs
                chunks, tail = divmod(len(tokens), 32)
                expected = {32: 2 * 41 * chunks} if chunks else {}
                if tail > 1:
                    expected[tail] = 2 * 41
                assert widths == expected
                return dict(row, map_widths=dict(widths), map_ns=map_ns, map_sha256=map_digest.hexdigest(),
                            prefill_logits_sha256=first, logits_sha256=logits_digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
