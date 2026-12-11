"""Compare the registered Hy4 aligned decode route with the byte-load fallback."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_aligned_gemv_f32_f32_out as aligned,
)
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from wavecol_decode_header_ab import ARMS, ENGINE, expected_counts


def main(*, engine=ENGINE, arms=ARMS, build_candidate=None, registered_uniform=None,
         bind_control=None, expected_default=None, control_launch=None):
    assert build_candidate is None or registered_uniform is None
    assert bind_control is None or build_candidate is not None
    assert control_launch is None or build_candidate is None
    native, select = bench.native, Hy4Weights._decode_expert_launch

    @contextmanager
    def variants(args):
        candidate = build_candidate(args.output.parent) if build_candidate is not None else None
        with native(args) as run:
            digest = Hy4Session._logits

            def call(prompt, outputs, arm):
                assert arm in arms
                launches = Counter()
                first = None
                controls = {}

                def observed_logits(session, x):
                    nonlocal first
                    out = digest(session, x)
                    if first is None:
                        first = sha256(memoryview(out).cast('B')).hexdigest()
                    return out

                def selected(weights, codec, n, ids, parent):
                    default = select(weights, codec, n, ids, parent)
                    assert default is (expected_default or registered_uniform or aligned)
                    assert codec == Q.Q4_K and ids.ndim == 1 and ids.size == 16 and n == 1536
                    control = control_launch or (aligned if registered_uniform is not None else parent)
                    fn = default if arm == arms[1] else control
                    if candidate is not None:
                        from wavecol_decode_header_screen import bind

                        library = weights._libraries[codec]
                        if library not in controls:
                            controls[library] = (bind_control(library) if bind_control is not None
                                                 else bind(library, aligned=True))
                        raw = candidate if arm == arms[1] else controls[library]

                    def issue(x, ip, w, y, xr, rows, experts, k, n, *, runtime, library):
                        assert rows == ids.size and k == n == 1536 and xr in (1, rows) and w % 16 == 0
                        launches['gate_up' if xr == 1 else 'down'] += 1
                        if candidate is None:
                            fn(x, ip, w, y, xr, rows, experts, k, n, runtime=runtime, library=library)
                        else:
                            status = raw(x, ip, w, y, xr, rows, experts, k, n, 128, 0)
                            if status:
                                runtime.check(status)

                    return issue

                with (patch.object(Hy4Session, '_logits', observed_logits),
                      patch.object(Hy4Weights, '_decode_expert_launch', selected)):
                    row = run(prompt, outputs, arm)
                assert launches == expected_counts(outputs) and first is not None
                return dict(row, prefill_logits_sha256=first, decode_kernel=arm, decode_launches=dict(launches))

            yield call

    with patch.dict(bench.AB_ARMS, {engine: arms}), patch.object(bench, 'native', variants):
        bench.main()


if __name__ == '__main__':
    main()
