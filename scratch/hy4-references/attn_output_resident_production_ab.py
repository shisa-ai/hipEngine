"""Measure Hy4's default prefill attention output against its host fallback."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

from attn_output_resident_ab import ARMS, COPY, dispatch, expected_copies
from hipengine.core.hip import HipRuntime
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import mtp_mul_f32
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-attn-output-resident-production-ab'


def main():
    native, init, attention = bench.native, Hy4Weights.__init__, Hy4Weights.prefill_attention_output

    @contextmanager
    def variants(args):
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            init(self, *a, **kw)
            owner = self

        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert owner is not None and owner.prefill_rows == 32 and owner._head_fourrows is not None
            assert owner._attn_mul is mtp_mul_f32
            logits = Hy4Session._logits

            def call(tokens, outputs, arm):
                assert arm in ARMS
                counts, sizes, heads, routes = Counter(), Counter(), Counter(), Counter()
                active = False
                tail_ns = 0
                digest = sha256()
                first = None
                projected = 0

                def observe_copy(rt, dst, src, size, kind):
                    if active:
                        assert rt is owner.runtime and size > 0
                        name = MemcpyKind(kind).name
                        counts[name] += 1
                        sizes[name] += size
                    return COPY(rt, dst, src, size, kind)

                def tail(w, *a):
                    nonlocal active, tail_ns
                    assert not active and w is owner
                    _, _, v, _ = a
                    before = counts['DEVICE_TO_HOST']
                    start = perf_counter_ns()
                    active = True
                    try:
                        return attention(w, *a)
                    finally:
                        active = False
                        tail_ns += perf_counter_ns() - start
                        heads[str(v.shape[1])] += 1
                        copies = counts['DEVICE_TO_HOST'] - before
                        assert copies in (1, 2)
                        routes['resident' if copies == 1 else 'host'] += 1

                def observe_logits(s, x):
                    nonlocal first, projected
                    out = logits(s, x)
                    digest.update(memoryview(out).cast('B'))
                    if not projected:
                        first = digest.hexdigest()
                    projected += 1
                    return out

                with (patch.object(Hy4Weights, 'prefill_attention_output', tail),
                      patch.object(Hy4Session, '_logits', observe_logits),
                      patch.object(HipRuntime, 'memcpy', observe_copy)):
                    if arm == 'host':
                        with patch.object(owner, '_attn_mul', None):
                            row = generate(tokens, outputs, arm)
                    else:
                        row = generate(tokens, outputs, arm)
                copies = {kind: [cnt, sizes[kind]] for kind, cnt in counts.items()}
                chunks = len(tokens) // 32
                assert copies == expected_copies(len(tokens), arm)
                assert heads == {'32': 12 * chunks, '64': 30 * chunks}
                assert routes == {arm: 42 * chunks} and projected == outputs
                return dict(row, copies=copies, head_chains=dict(heads), routes=dict(routes), chain_ns=tail_ns,
                            logits_sha256=digest.hexdigest(), prefill_logits_sha256=first)

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def verify_dispatch(rows, depth, outputs):
    for row in rows:
        assert row['routes'] == {row['arm']: 42 * (depth // 32)}
    return dispatch(rows, depth, outputs)


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-attn-output-resident-ab',
                  control_arm='host', arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
