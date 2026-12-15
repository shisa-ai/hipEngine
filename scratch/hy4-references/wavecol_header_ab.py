"""Compare paired Q4_K header loads through public Hy4 generation."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from wavecol_header_screen import ARMS, bind, build_words

ENGINE = 'hy4-expert-header-ab'


def main(*, engine=ENGINE, arms=ARMS, build_candidate=build_words, candidate_role=None,
         bind_control=bind, registered_pair=None):
    assert candidate_role in (None, 'gate_up', 'down')
    native = bench.native
    stage = Hy4Weights._stage_expert_routes

    @contextmanager
    def native_ab(args):
        args.output.parent.mkdir(parents=True, exist_ok=True)
        candidate = build_candidate(args.output.resolve().parent)
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in arms
                launches = Counter()
                candidate_launches = Counter()
                digest = sha256()
                first = None
                projections = 0
                logits = Hy4Session._logits

                def observe_stage(w, codec, n, ids):
                    launch, opts = stage(w, codec, n, ids)
                    if launch is not w._pair_rows:
                        return launch, opts
                    assert codec == Q.Q4_K and ids.ndim == 2 and len(ids) > 1 and ids.shape[1] > 1
                    if registered_pair is not None:
                        assert launch is registered_pair and ids.shape == (32, 16)
                    parent = bind_control(w._libraries[codec])

                    def issue(x, routes, weight, out, x_rows, rows, experts, k, n, *,
                              pair_count, runtime, library):
                        assert weight % 16 == 0 and rows == ids.size
                        assert library is w._libraries[codec]
                        assert x_rows in (len(ids), ids.size)
                        if registered_pair is not None:
                            assert k == n == 1536
                        role = 'down' if x_rows == rows else 'gate_up'
                        launches[role] += 1
                        use_candidate = arm == arms[1] and candidate_role in (None, role)
                        fn = candidate if use_candidate else parent
                        if use_candidate:
                            candidate_launches[role] += 1
                        status = fn(x, routes, weight, out, x_rows, rows, experts, k, n, pair_count, 0)
                        if status:
                            runtime.check(status)

                    return issue, opts

                def observe_logits(session, x):
                    nonlocal first, projections
                    result = logits(session, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with patch.object(Hy4Weights, '_stage_expert_routes', observe_stage), \
                     patch.object(Hy4Session, '_logits', observe_logits):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                full, tail = divmod(len(tokens), row['prefill_rows'])
                assert tail == 1
                chains = 41 * full
                assert launches == {'gate_up': 2 * chains, 'down': chains}
                selected = ({role: count for role, count in launches.items() if candidate_role in (None, role)}
                            if arm == arms[1] else {})
                assert candidate_launches == selected
                extra = dict(candidate_launches=dict(candidate_launches)) if candidate_role is not None else {}
                return dict(row, paired_kernel=arm, paired_launches=dict(launches),
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest(), **extra)

            yield call

    with patch.dict(bench.AB_ARMS, {engine: arms}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
