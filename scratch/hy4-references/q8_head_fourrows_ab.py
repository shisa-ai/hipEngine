"""Compare two- and four-token Hy4 Q8_0 head tiles in public generation."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from q8_head_fourrows_screen import ARMS, build
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-head-fourrows-ab'


def main():
    native, init, project = bench.native, Hy4Weights.__init__, Hy4Weights.project_heads

    @contextmanager
    def variants(args):
        candidate = build(args.output.resolve().parent)
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            init(self, *a, **kw)
            owner = self

        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert owner is not None and owner.prefill_rows == 32
            control = owner._head_pairs
            assert control is not None
            logits = Hy4Session._logits

            def call(tokens, outputs, arm):
                assert arm in ARMS
                counts = Counter()
                role = None
                digest, first = sha256(), None
                projections = 0

                def observe_project(w, name, x):
                    nonlocal role
                    assert w is owner and role is None
                    role = name.split('.', 2)[2]
                    assert role in ('attn_k_b.weight', 'attn_v_b.weight')
                    try:
                        return project(w, name, x)
                    finally:
                        role = None

                def launch(x, w, out, t, h, k, n, *, runtime, library):
                    assert role is not None
                    variant = 'four' if arm == 'four' and t >= 4 and t % 4 == 0 else 'pair'
                    counts[f'{variant}:{role}:{t}'] += 1
                    if variant == 'four':
                        return candidate(x, w, out, t, h, k, n, runtime=runtime)
                    return control(x, w, out, t, h, k, n, runtime=runtime, library=library)

                def observe_logits(s, x):
                    nonlocal first, projections
                    result = logits(s, x)
                    digest.update(memoryview(result).cast('B'))
                    if not projections:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with (patch.object(owner, '_head_pairs', launch),
                      patch.object(Hy4Weights, 'project_heads', observe_project),
                      patch.object(Hy4Session, '_logits', observe_logits)):
                    row = generate(tokens, outputs, arm)
                assert first is not None and projections == outputs
                assert counts == expected_counts(len(tokens), outputs, arm)
                return dict(row, head_launches=dict(counts), logits_sha256=digest.hexdigest(),
                            prefill_logits_sha256=first)

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def expected_counts(depth, outputs, arm):
    chunks, tail = divmod(depth, 32)
    assert chunks and tail == 1
    return {key: count for site in ('attn_k_b.weight', 'attn_v_b.weight')
            for key, count in ((f'{arm}:{site}:32', 42 * chunks), (f'pair:{site}:1', 42 * outputs))}


def verify_dispatch(rows, depth, outputs):
    dispatch = {arm: expected_counts(depth, outputs, arm) for arm in ARMS}
    for row in rows:
        assert row['head_launches'] == dispatch[row['arm']]
    return dict(head_launches=dispatch)


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-decode-fixed-ab', control_arm='unroll6',
                  arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
