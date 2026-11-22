"""Compare aligned and byte Q4_K headers on the public Hy4 decode path."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
from hipengine.kernels.registry import resolve
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify
from wavecol_decode_header_screen import SOURCE, aligned_source, bind

ARMS = ('bytes', 'aligned')
ENGINE = 'hy4-decode-header-ab'


def main():
    native, select, logits = bench.native, Hy4Weights._selected_launch, Hy4Session._logits

    @contextmanager
    def variants(args):
        source = args.output.parent / 'q4_k_aligned_decode.hip'
        text = aligned_source(SOURCE.read_text())
        if not source.exists():
            source.write_text(text)
        assert source.read_text() == text
        library = build_hip(sources=[source], family='hy4_q4_k_aligned_decode_diagnostic',
                            profile='decode', target_arch='gfx1151', output_name='hy4_q4_k_aligned_decode.so')
        candidate = bind(library, '_aligned')
        with native(args) as run:
            expected = resolve(backend='hip_gfx1151', layer='linear', quant='gguf_q4_k',
                               variant='selected_wavecol_gemv_f32_f32_out')
            step, digest = Hy4Session.step, Hy4Session._logits

            def call(prompt, outputs, arm):
                assert arm in ARMS
                active = False
                first = None
                launches = Counter()
                cache = {}

                def intercept(session, token, **kw):
                    nonlocal active
                    active = session.position >= len(prompt)
                    try:
                        return step(session, token, **kw)
                    finally:
                        active = False

                def observed_logits(session, x):
                    nonlocal first
                    out = digest(session, x)
                    if first is None:
                        assert not active
                        first = sha256(memoryview(out).cast('B')).hexdigest()
                    return out

                def selected(weights, codec, n):
                    parent = select(weights, codec, n)
                    if not active or codec != Q.Q4_K:
                        return parent
                    assert parent is expected and n == 1536
                    key = weights._libraries[codec]
                    if key not in cache:
                        cache[key] = bind(key) if arm == ARMS[0] else candidate
                    fn = cache[key]

                    def issue(x, ids, w, y, xr, rows, experts, k, n, *, runtime, library):
                        assert k == n == 1536 and rows == 16 and xr in (1, rows) and w % 16 == 0
                        launches['gate_up' if xr == 1 else 'down'] += 1
                        status = fn(x, ids, w, y, xr, rows, experts, k, n, 128, 0)
                        if status:
                            runtime.check(status)

                    return issue

                with (patch.object(Hy4Session, 'step', intercept),
                      patch.object(Hy4Session, '_logits', observed_logits),
                      patch.object(Hy4Weights, '_selected_launch', selected)):
                    row = run(prompt, outputs, arm)
                assert launches == expected_counts(outputs) and first is not None
                return dict(row, prefill_logits_sha256=first, decode_kernel=arm, decode_launches=dict(launches))

            yield call
        assert Hy4Session._logits is logits and Hy4Weights._selected_launch is select

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def expected_counts(outputs):
    return dict(gate_up=82 * (outputs - 1), down=41 * (outputs - 1))


def verify_dispatch(rows, depth, outputs):
    counts = expected_counts(outputs)
    for row in rows:
        assert row['decode_kernel'] == row['arm'] and row['decode_launches'] == counts
    return {'decode_launches': counts}


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-expert-header-ab',
                  control_arm='words', arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
