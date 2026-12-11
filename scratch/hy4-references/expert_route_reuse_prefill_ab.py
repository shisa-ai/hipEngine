"""Compare request-scoped reuse of Hy4 expert maps during multi-token prefill."""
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

ENGINE = 'hy4-expert-route-prefill-ab'
ARMS = ('restage', 'reuse')


def main():
    native, original_ffn, original_stage = bench.native, Hy4Session._feedforward, Hy4Weights._stage_expert_routes

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                scope = None
                paired = Counter()
                chains = uploads = reused = projections = saved_bytes = 0
                digest = sha256()
                first_digest = None
                logits = Hy4Session._logits

                def observe(s, x):
                    nonlocal projections, first_digest
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                def stage(w, codec, n, ids):
                    nonlocal uploads, reused, saved_bytes
                    if scope is None:
                        return original_stage(w, codec, n, ids)
                    assert w is scope['owner'] and codec == Q.Q4_K and ids.ndim == 2
                    if scope['ids'] is None:
                        launch, opts = original_stage(w, codec, n, ids)
                        scope.update(ids=ids, opts=opts, width=len(ids))
                        paired['paired' if opts else 'raw'] += 1
                        uploads += 1
                        return launch, opts
                    assert not scope['done'] and ids is scope['ids']
                    scope['done'] = True
                    opts = scope['opts']
                    if arm == 'reuse':
                        reused += 1
                        saved_bytes += opts['pair_count'] * 12 if opts else ids.size * 8
                        return (w._pair_rows if opts else w._selected_launch(codec, n)), opts
                    launch, restaged = original_stage(w, codec, n, ids)
                    assert opts == restaged
                    uploads += 1
                    return launch, restaged

                def ffn(s, layer, x):
                    nonlocal scope, chains
                    if x.ndim != 2 or layer < s.cfg.dense_layers or s.position >= len(tokens):
                        return original_ffn(s, layer, x)
                    assert scope is None and s.position + len(x) <= s._prompt_length == len(tokens)
                    scope = dict(owner=s.weights, ids=None, done=False)
                    try:
                        out = original_ffn(s, layer, x)
                        assert scope['done'] and scope['width'] == len(x)
                        chains += 1
                        return out
                    finally:
                        scope = None

                with patch.object(Hy4Session, '_feedforward', ffn), \
                     patch.object(Hy4Session, '_logits', observe), \
                     patch.object(Hy4Weights, '_stage_expert_routes', stage):
                    row = generate(tokens, outputs, arm)
                full, tail = divmod(len(tokens), row['prefill_rows'])
                assert row['prefill_rows'] == 32 and projections == outputs
                assert chains == 41 * (full + (tail > 1)) and sum(paired.values()) == chains
                assert reused == (chains if arm == 'reuse' else 0) and uploads + reused == 2 * chains
                return dict(row, expert_chains=chains, route_layouts=dict(paired),
                            staged_route_uploads=uploads, reused_route_uploads=reused,
                            saved_route_bytes=saved_bytes, prefill_logits_sha256=first_digest,
                            logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
