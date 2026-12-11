"""Compare scalar and stable partial Hy4 routing in public generation."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

from hipengine.runtime import hy4_runner as runner
from scripts import hy4_ar_bench as bench
from partial_router_screen import batched, self_check
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-partial-router-ab'
ARMS = ('scalar', 'partial')
DEPTHS = (321, 577)


def main(*, production=False):
    native, default = bench.native, runner._select_experts_chunk
    if production:
        scalar, partial = runner._select_experts_chunk_scalar, default
    else:
        scalar = getattr(runner, '_select_experts_chunk_scalar', default)

        def partial(raw, bias, k, scale):
            return batched(raw, bias, k, scale, partial=True)

    selectors = dict(scalar=scalar, partial=partial)
    self_check()

    @contextmanager
    def variants(args):
        with native(args) as run:
            logits = runner.Hy4Session._logits

            def call(prompt, outputs, arm):
                assert arm in ARMS
                calls = selection_ns = 0
                first = None
                routes = sha256()
                selector = selectors[arm]

                def observed_logits(session, x):
                    nonlocal first
                    out = logits(session, x)
                    if first is None:
                        first = sha256(memoryview(out).cast('B')).hexdigest()
                    return out

                def select(raw, bias, k, scale):
                    nonlocal calls, selection_ns
                    assert raw.shape == (32, 512) and k == 16
                    start = perf_counter_ns()
                    result = selector(raw, bias, k, scale)
                    selection_ns += perf_counter_ns() - start
                    calls += 1
                    for item in result:
                        routes.update(memoryview(item).cast('B'))
                    return result

                with (patch.object(runner.Hy4Session, '_logits', observed_logits),
                      patch.object(runner, '_select_experts_chunk', select)):
                    row = run(prompt, outputs, arm)
                assert first is not None and calls == 41 * (len(prompt) // 32)
                return dict(row, prefill_logits_sha256=first, selector=arm, selector_calls=calls,
                            selector_ns=selection_ns, routes_sha256=routes.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def dispatch(rows, depth, outputs):
    calls = 41 * (depth // 32)
    for row in rows:
        assert row['selector'] == row['arm'] and row['selector_calls'] == calls
        assert 0 < row['selector_ns'] < row['prefill_s'] * 1e9
        assert len(bytes.fromhex(row['routes_sha256'])) == 32
    assert len({row['routes_sha256'] for row in rows}) == 1
    return dict(selector_calls=calls)


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-offset32-down-ab',
                  control_arm='dynamic', arms=ARMS, depths=DEPTHS, outputs=9, verify_dispatch=dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
