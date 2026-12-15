"""Compare Hy4's registered attention output tile with its four-row fallback."""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from dense_q8_rows8_ab import ARMS, CHECKED, verify_dispatch
from hipengine.kernels.hip_gfx1100.quant.gguf_k_gemv import (
    gguf_q8_0_gemv_coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out as ROWS8,
)
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-attn-output-rows8-production-ab'


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-attn-output-rows8-ab',
                  control_arm='rows4', arms=ARMS, verify_dispatch=verify_dispatch)


def main():
    native, init = bench.native, Hy4Weights.__init__
    select = Hy4Weights._attention_output_launch

    @contextmanager
    def variants(args):
        weights = None

        def capture(self, *a, **kw):
            nonlocal weights
            assert weights is None
            init(self, *a, **kw)
            weights = self

        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert weights is not None and weights._attn_output_rows8 is ROWS8
            logits = Hy4Session._logits

            def call(tokens, outputs, arm):
                assert arm in ARMS
                calls, candidate = Counter(), Counter()
                first, digest, projections = None, sha256(), 0

                def choose(w, rows, k, n):
                    launch = select(w, rows, k, n)
                    assert w is weights
                    if rows == 32:
                        assert n == 3072 and k in (8192, 16384)
                        assert launch is (ROWS8 if arm == ARMS[1] else CHECKED)
                        calls[str(k)] += 1
                        if launch is ROWS8:
                            candidate[str(k)] += 1
                    else:
                        assert launch is not ROWS8
                    return launch

                def observe(session, x):
                    nonlocal first, projections
                    value = logits(session, x)
                    digest.update(memoryview(value).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return value

                fallback = nullcontext() if arm == ARMS[1] else patch.object(weights, '_attn_output_rows8', None)
                with (fallback,
                      patch.object(Hy4Weights, '_attention_output_launch', choose),
                      patch.object(Hy4Session, '_logits', observe)):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                row.update(arm=arm, output_projection_calls=dict(calls), candidate_calls=dict(candidate),
                           prefill_logits_sha256=first, logits_sha256=digest.hexdigest())
                verify_dispatch([row], len(tokens), outputs)
                return row

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, required=True, type=Path, metavar=('RUN', 'REFERENCE'))
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main()
