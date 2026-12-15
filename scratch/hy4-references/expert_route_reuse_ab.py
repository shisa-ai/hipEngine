"""Benchmark scoped expert route reuse during public Hy4 decode."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-expert-route-decode-ab'
PRODUCTION_ENGINE = 'hy4-expert-route-decode-production-ab'
ARMS = ('restage', 'reuse')


def main():
    native = bench.native
    original_ffn = Hy4Session._feedforward
    original_stage = Hy4Weights._stage_expert_routes

    @contextmanager
    def native_ab(args):
        production = args.engine == PRODUCTION_ENGINE
        original_tail = Hy4Weights._routed_tail if production else None
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        with native(native_args) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                scope = None
                chain_count = route_uploads = reused_uploads = 0
                digest = sha256()
                projections, first_digest = 0, None
                original_logits = Hy4Session._logits

                def observe(s, x):
                    nonlocal projections, first_digest
                    out = original_logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                def stage(w, codec, n, ids):
                    nonlocal route_uploads, reused_uploads
                    if scope is None:
                        return original_stage(w, codec, n, ids)
                    assert scope['owner'] is w and codec == Q.Q4_K and ids.ndim == 1
                    assert scope['calls'] < 2
                    scope['calls'] += 1
                    if scope['calls'] == 1:
                        scope['ids'] = ids
                    else:
                        assert ids is scope['ids']
                        if not production and arm == 'reuse':
                            reused_uploads += 1
                            return w._selected_launch(codec, n), {}
                    result = original_stage(w, codec, n, ids)
                    assert not result[1], 'decode must stage plain expert indices'
                    route_uploads += 1
                    return result

                def tail(w, down, up, x, ids, weights, *, reuse_routes=False):
                    nonlocal reused_uploads
                    assert original_tail is not None
                    if scope is not None:
                        assert reuse_routes and scope['calls'] == 1 and ids is scope['ids']
                        reuse_routes = arm == 'reuse'
                        reused_uploads += int(reuse_routes)
                    else:
                        assert not reuse_routes, 'prefill must not reuse routes'
                    return original_tail(w, down, up, x, ids, weights, reuse_routes=reuse_routes)

                def feedforward(s, layer, x):
                    nonlocal scope, chain_count
                    if s.position < len(tokens) or layer < s.cfg.dense_layers:
                        return original_ffn(s, layer, x)
                    assert scope is None and x.ndim == 1
                    scope = dict(owner=s.weights, calls=0, ids=None)
                    try:
                        out = original_ffn(s, layer, x)
                        assert scope['calls'] == (1 if production and arm == 'reuse' else 2)
                        chain_count += 1
                        return out
                    finally:
                        scope = None

                with ExitStack() as stack:
                    stack.enter_context(patch.object(Hy4Session, '_feedforward', feedforward))
                    stack.enter_context(patch.object(Hy4Session, '_logits', observe))
                    stack.enter_context(patch.object(Hy4Weights, '_stage_expert_routes', stage))
                    if production:
                        stack.enter_context(patch.object(Hy4Weights, '_routed_tail', tail))
                    row = generate(tokens, outputs, arm)
                assert chain_count == 41 * (outputs - 1) and projections == outputs
                assert reused_uploads == (chain_count if arm == 'reuse' else 0)
                assert route_uploads + reused_uploads == 2 * chain_count
                return dict(row, expert_chains=chain_count, staged_route_uploads=route_uploads,
                            reused_route_uploads=reused_uploads, prefill_logits_sha256=first_digest,
                            logits_sha256=digest.hexdigest(), production_arm='reuse' if production else 'restage')

            yield call

    with patch.dict(bench.AB_ARMS, dict.fromkeys((ENGINE, PRODUCTION_ENGINE), ARMS)), \
         patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
