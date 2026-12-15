"""Compare 8- and 16-column tiles only for Hy4's narrow attention gate."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from dense_q8_cols16_screen import ARMS, CONTROL, bind, build, q8, source
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-attn-gate-cols16-ab'
SCREEN = bench.ROOT / 'benchmarks/results/2026-11-23-gfx1151-hy4-dense-cols16-screen.json'
GATE_SHAPE = (8192, 3072)
GATES_PER_CHUNK = 12  # The 512-token projection trace found 192 at this shape.
CHECKED = q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out


def verify_dispatch(rows, depth, _outputs):
    expected = GATES_PER_CHUNK * (depth // 32)
    for row in rows:
        assert row['narrow_gate_calls'] == expected
        assert row['candidate_calls'] == (expected if row['arm'] == ARMS[1] else 0)
    return dict(narrow_gate_calls=expected)


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-pair-routebranch-production-ab',
                  control_arm='routebranch', arms=ARMS, verify_dispatch=verify_dispatch)


def main():
    original_native, select = bench.native, Hy4Weights._dense_launch

    @contextmanager
    def native_ab(args):
        expected = json.loads(SCREEN.read_bytes())['candidate_sha256']
        if sha256(source(q8._SOURCE.read_text()).encode()).hexdigest() != expected:
            raise RuntimeError('Wider-tile source differs from the verified operator replay')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        candidate = build(args.output.resolve().parent)
        control = None
        targets = None
        with original_native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                gate_calls = candidate_calls = projections = 0
                first, digest = None, sha256()
                logits = Hy4Session._logits

                def choose(w, codec, rows, k, n):
                    nonlocal control, targets
                    launch = select(w, codec, rows, k, n)
                    if codec != Q.Q8_0 or rows != 32 or (n, k) != GATE_SHAPE:
                        return launch
                    assert launch is CHECKED
                    if targets is None:
                        targets = {ptr for name, (ptr, shape, quant, _) in w._device.items()
                                   if name.endswith('.attn_gate.weight') and shape == GATE_SHAPE and quant == codec}
                        assert len(targets) == GATES_PER_CHUNK
                        control = bind(w._libraries[codec], CONTROL)

                    def issue(x, weight, out, *shape, runtime, library):
                        nonlocal gate_calls, candidate_calls
                        if weight not in targets:
                            return launch(x, weight, out, *shape, runtime=runtime, library=library)
                        assert shape == (rows, k, n) and library is w._libraries[codec]
                        gate_calls += 1
                        fn = control
                        if arm == ARMS[1]:
                            candidate_calls += 1
                            fn = candidate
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
                row.update(arm=arm, narrow_gate_calls=gate_calls, candidate_calls=candidate_calls,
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
