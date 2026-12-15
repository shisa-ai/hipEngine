"""Compare registered Hy4 head tiling against the paired fallback."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hipengine.kernels import launch_census
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    gguf_q8_0_head_fourrows_f32, gguf_q8_0_head_pairrows_f32,
)
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from q8_head_fourrows_ab import ARMS, expected_counts, verify_dispatch
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-head-fourrows-production-ab'
SYMBOLS = {
    'hipengine_gguf_q8_0_head_pairrows_f32': 'pair',
    'hipengine_gguf_q8_0_head_fourrows_f32': 'four',
}


def main():
    native, init, project = bench.native, Hy4Weights.__init__, Hy4Weights.project_heads
    record = launch_census.record_launch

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
            assert owner is not None and owner.prefill_rows == 32
            assert owner._head_pairs is gguf_q8_0_head_pairrows_f32
            assert owner._head_fourrows is gguf_q8_0_head_fourrows_f32
            logits = Hy4Session._logits

            def call(tokens, outputs, arm):
                assert arm in ARMS
                counts = Counter()
                role = None
                digest = sha256()
                first = None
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

                def observe_launch(quant, symbol, rows, in_features, out_features, num_experts=1):
                    variant = SYMBOLS.get(symbol)
                    if variant is not None:
                        assert role and rows % num_experts == 0
                        counts[f'{variant}:{role}:{rows // num_experts}'] += 1
                    return record(quant, symbol, rows, in_features, out_features, num_experts)

                def observe_logits(s, x):
                    nonlocal first, projections
                    result = logits(s, x)
                    digest.update(memoryview(result).cast('B'))
                    if not projections:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with (patch.object(Hy4Weights, 'project_heads', observe_project),
                      patch.object(launch_census, 'record_launch', observe_launch),
                      patch.object(Hy4Session, '_logits', observe_logits)):
                    if arm == 'pair':
                        with patch.object(owner, '_head_fourrows', None):
                            row = generate(tokens, outputs, arm)
                    else:
                        row = generate(tokens, outputs, arm)
                assert first is not None and projections == outputs
                assert counts == expected_counts(len(tokens), outputs, arm)
                return dict(row, head_launches=dict(counts), logits_sha256=digest.hexdigest(),
                            prefill_logits_sha256=first)

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-head-fourrows-ab', control_arm='pair',
                  arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    import sys

    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
