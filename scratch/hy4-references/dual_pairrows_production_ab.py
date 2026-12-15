"""Compare production Hy4 paired-route dispatch against its two-launch fallback."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dual_pairrows_ab import ARMS, ENGINE
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_dual_f32
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench


def main():
    native = bench.native
    init, pair, stage = Hy4Weights.__init__, Hy4Weights.selected_pair, Hy4Weights._stage_expert_routes

    @contextmanager
    def native_ab(args):
        owner = None

        def capture_owner(w, *a, **kw):
            nonlocal owner
            init(w, *a, **kw)
            assert owner is None
            owner = w

        with patch.object(Hy4Weights, '__init__', capture_owner), \
             native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            assert owner is not None
            dual = owner._dual_pair_rows
            assert dual is gguf_q4_k_selected_wavecol_pairrows_dual_f32

            def call(tokens, outputs, arm):
                assert arm in ARMS
                scoped = False
                paired = raw = launches = projections = 0
                first, digest = None, sha256()
                logits = Hy4Session._logits

                def observe_pair(w, gate, up, x, ids):
                    nonlocal scoped
                    assert w is owner and not scoped
                    scoped = ids.ndim == 2 and len(ids) > 1
                    try:
                        return pair(w, gate, up, x, ids)
                    finally:
                        scoped = False

                def count_launch(*a, **kw):
                    nonlocal launches
                    assert scoped
                    launches += 1
                    return dual(*a, **kw)

                def observe_stage(w, q, n, ids):
                    nonlocal paired, raw
                    launch, opts = stage(w, q, n, ids)
                    if not scoped:
                        return launch, opts
                    if not opts:
                        raw += 1
                        return launch, opts
                    assert launch is w._pair_rows
                    paired += 1
                    if arm == 'dual':
                        return launch, opts

                    def count_separate(*a, **kw):
                        nonlocal launches
                        launches += 1
                        return launch(*a, **kw)

                    return count_separate, opts

                def observe_logits(s, x):
                    nonlocal first, projections
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(owner, '_dual_pair_rows', count_launch if arm == 'dual' else None), \
                     patch.object(Hy4Weights, 'selected_pair', observe_pair), \
                     patch.object(Hy4Weights, '_stage_expert_routes', observe_stage), \
                     patch.object(Hy4Session, '_logits', observe_logits):
                    row = generate(tokens, outputs, arm)
                full, tail = divmod(len(tokens), 32)
                assert row['prefill_rows'] == 32 and projections == outputs
                assert paired > 0 and paired + raw == 41 * (full + (tail > 1))
                assert launches == paired * (1 if arm == 'dual' else 2)
                return dict(row, paired_chains=paired, raw_chains=raw, paired_gate_up_launches=launches,
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
