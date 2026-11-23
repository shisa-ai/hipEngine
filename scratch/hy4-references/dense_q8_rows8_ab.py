"""Compare four- and eight-row tiles for Hy4's prefill attention output."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dense_q8_rows8_screen import ARMS, build, harness, source
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-attn-output-rows8-ab'
SCREEN = bench.ROOT / 'benchmarks/results/2026-11-23-gfx1151-hy4-dense-rows8-screen.json'
PER_CHUNK = {'8192': 12, '16384': 30}  # 192 and 480 launches in the 512-token role trace.
CHECKED = harness.q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out


def verify_dispatch(rows, depth, _outputs):
    expected = {width: count * (depth // 32) for width, count in PER_CHUNK.items()}
    for row in rows:
        assert row['output_projection_calls'] == expected
        assert row['candidate_calls'] == (expected if row['arm'] == ARMS[1] else {})
    return dict(output_projection_calls=expected)


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-pair-routebranch-production-ab',
                  control_arm='routebranch', arms=ARMS, verify_dispatch=verify_dispatch)


def main():
    original_native, select = bench.native, Hy4Weights._dense_launch

    @contextmanager
    def native_ab(args):
        expected = json.loads(SCREEN.read_bytes())['candidate_sha256']
        if sha256(source(harness.q8._SOURCE.read_text()).encode()).hexdigest() != expected:
            raise RuntimeError('Eight-row tile source differs from the verified operator replay')
        candidate = build(args.output.resolve().parent)
        control = targets = None
        with original_native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                calls, candidate_calls = Counter(), Counter()
                first, digest = None, sha256()
                projections = 0
                logits = Hy4Session._logits

                def choose(w, codec, rows, k, n):
                    nonlocal control, targets
                    launch = select(w, codec, rows, k, n)
                    if codec != Q.Q8_0 or rows != 32 or n != 3072 or k not in (8192, 16384):
                        return launch
                    assert launch is CHECKED and harness.q8.q8_0_coltile_checked_int32_admissible(rows, k, n, 8, 8)
                    if targets is None:
                        targets = {ptr: str(shape[1]) for name, (ptr, shape, quant, _) in w._device.items()
                                   if name.endswith('.attn_output.weight') and quant == Q.Q8_0 and
                                   shape in ((3072, 8192), (3072, 16384))}
                        assert Counter(targets.values()) == PER_CHUNK
                        control = harness.bind(w._libraries[codec], harness.CONTROL)

                    def issue(x, weight, out, *shape, runtime, library):
                        width = targets.get(weight)
                        if width is None:
                            return launch(x, weight, out, *shape, runtime=runtime, library=library)
                        assert width == str(k) and shape == (rows, k, n) and library is w._libraries[codec]
                        calls[width] += 1
                        if arm == ARMS[1]:
                            candidate_calls[width] += 1
                        fn = candidate if arm == ARMS[1] else control
                        runtime.check(fn(x, weight, out, *shape, 128, 0))

                    return issue

                def observe(session, x):
                    nonlocal first, projections
                    value = logits(session, x)
                    assert np.isfinite(value).all()
                    digest.update(memoryview(value).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return value

                with patch.object(Hy4Weights, '_dense_launch', choose), patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                row.update(arm=arm, output_projection_calls=dict(calls), candidate_calls=dict(candidate_calls),
                           prefill_logits_sha256=first, logits_sha256=digest.hexdigest())
                verify_dispatch([row], len(tokens), outputs)
                return row

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, required=True, type=Path, metavar=('RUN', 'REFERENCE'))
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main()
