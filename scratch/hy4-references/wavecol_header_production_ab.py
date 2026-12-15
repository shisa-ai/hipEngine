"""Compare the registered Hy4 paired kernel against a previous binary."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
import subprocess

import numpy as np

from hipengine.core.build import build_hip
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_f32
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from wavecol_header_screen import ARMS, SOURCE

ENGINE = 'hy4-expert-header-ab'
PARENT = '5a0657f49b33cadc3e0ab94b755f573f03c9a997'


def main(*, engine=ENGINE, arms=ARMS, parent_revision=PARENT, registered_pair=None,
         control_pair=gguf_q4_k_selected_wavecol_pairrows_f32, build_parent=False):
    native, stage = bench.native, Hy4Weights._stage_expert_routes
    default_pair = registered_pair or gguf_q4_k_selected_wavecol_pairrows_f32

    @contextmanager
    def native_ab(args):
        parent = None
        if registered_pair is None or build_parent:
            path = args.output.resolve().parent / 'q4_k_parent.hip'
            source = SOURCE.relative_to(bench.ROOT).as_posix()
            data = subprocess.check_output(['git', 'show', f'{parent_revision}:{source}'], cwd=bench.ROOT)
            if path.exists():
                assert path.read_bytes() == data
            else:
                path.write_bytes(data)
            parent = build_hip(sources=[path], family='hy4_q4_k_parent_diagnostic', profile='decode',
                               target_arch='gfx1151', output_name='hy4_q4_k_parent.so')
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in arms
                gate_up = down = projections = 0
                digest, first = sha256(), None
                logits = Hy4Session._logits

                def observe_stage(w, codec, n, ids):
                    launch, opts = stage(w, codec, n, ids)
                    if launch is not w._pair_rows:
                        return launch, opts
                    assert launch is default_pair
                    assert codec == Q.Q4_K and ids.ndim == 2 and len(ids) == 32

                    def issue(x, routes, weight, out, x_rows, rows, experts, k, n, *,
                              pair_count, runtime, library):
                        nonlocal gate_up, down
                        assert weight % 16 == 0 and rows == ids.size and library is w._libraries[codec]
                        if x_rows == rows:
                            down += 1
                        else:
                            assert x_rows == len(ids)
                            gate_up += 1
                        fn = control_pair if arm == arms[0] else launch
                        fn(x, routes, weight, out, x_rows, rows, experts, k, n, pair_count=pair_count,
                           runtime=runtime, library=(parent or library) if arm == arms[0] else library)

                    return issue, opts

                def observe_logits(session, x):
                    nonlocal first, projections
                    result = logits(session, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return result

                with patch.object(Hy4Weights, '_stage_expert_routes', observe_stage), \
                     patch.object(Hy4Session, '_logits', observe_logits):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                full, tail = divmod(len(tokens), row['prefill_rows'])
                assert tail == 1 and (gate_up, down) == (2 * 41 * full, 41 * full)
                return dict(row, paired_kernel=arm, paired_launches=dict(gate_up=gate_up, down=down),
                            prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {engine: arms}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
