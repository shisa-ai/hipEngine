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


def main():
    native, select = bench.native, Hy4Weights._decode_expert_launch

    @contextmanager
    def variants(args):
        with native(args) as run:
            digest = Hy4Session._logits

            def call(prompt, outputs, arm):
                assert arm in ARMS
                launches = Counter()
                first = None

                def observed_logits(session, x):
                    nonlocal first
                    out = digest(session, x)
                    if first is None:
                        first = sha256(memoryview(out).cast('B')).hexdigest()
                    return out

                def selected(weights, codec, n, ids, parent):
                    default = select(weights, codec, n, ids, parent)
                    assert default is aligned and codec == Q.Q4_K and ids.ndim == 1 and ids.size == 16 and n == 1536
                    fn = default if arm == 'aligned' else parent

                    def issue(x, ip, w, y, xr, rows, experts, k, n, **kw):
                        assert rows == ids.size and k == n == 1536 and xr in (1, rows) and w % 16 == 0
                        launches['gate_up' if xr == 1 else 'down'] += 1
                        fn(x, ip, w, y, xr, rows, experts, k, n, **kw)

                    return issue

                with (patch.object(Hy4Session, '_logits', observed_logits),
                      patch.object(Hy4Weights, '_decode_expert_launch', selected)):
                    row = run(prompt, outputs, arm)
                assert launches == expected_counts(outputs) and first is not None
                return dict(row, prefill_logits_sha256=first, decode_kernel=arm, decode_launches=dict(launches))

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


if __name__ == '__main__':
    main()
