"""Compare separate and dual paired-route gate/up launches through Hy4 generation."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_pairrows_dual_f32 as dual,
)
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-dual-pairrows-ab'
ARMS = ('separate', 'dual')


def main():
    native = bench.native
    selected = Hy4Weights.selected_pair
    stage = Hy4Weights._stage_expert_routes

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                paired = launches = raw = 0
                scope = None
                projections = 0
                first, digest = None, sha256()
                logits = Hy4Session._logits

                def observe_pair(w, gate, up, x, ids):
                    nonlocal scope
                    if ids.ndim != 2 or len(ids) <= 1:
                        return selected(w, gate, up, x, ids)
                    assert scope is None and gate.endswith('.ffn_gate_exps.weight')
                    assert up.endswith('.ffn_up_exps.weight')
                    scope = (w, ids)
                    try:
                        return selected(w, gate, up, x, ids)
                    finally:
                        scope = None

                def observe_stage(w, codec, n, ids):
                    nonlocal paired, raw, launches
                    launch, opts = stage(w, codec, n, ids)
                    if scope is None:
                        return launch, opts
                    assert w is scope[0] and ids is scope[1] and codec == Q.Q4_K
                    if not opts:
                        raw += 1
                        return launch, opts
                    assert launch is w._pair_rows
                    paired += 1
                    pending = None

                    def launch_pair(x, route_map, weight, out, *shape, **kwargs):
                        nonlocal pending, launches
                        if pending is None:
                            pending = (x, route_map, weight, out, shape, kwargs)
                            if arm == 'separate':
                                launch(x, route_map, weight, out, *shape, **kwargs)
                                launches += 1
                            return
                        px, pm, gate, first_out, geom, first_kw = pending
                        assert x == px and route_map == pm and shape == geom and kwargs == first_kw
                        assert out == first_out + ids.size * n * 4
                        if arm == 'dual':
                            dual(x, route_map, gate, weight, first_out, *shape, **kwargs)
                        else:
                            launch(x, route_map, weight, out, *shape, **kwargs)
                        launches += 1

                    return launch_pair, opts

                def observe_logits(s, x):
                    nonlocal first, projections
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(Hy4Weights, 'selected_pair', observe_pair), \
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
