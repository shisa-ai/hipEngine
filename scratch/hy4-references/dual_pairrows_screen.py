"""Screen a single HIP launch for Hy4's paired-route gate and up projections."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_dual_f32
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

LAYERS = (1, 21, 41)
OFFSETS = (0, 64, 96)
ARMS = ('separate', 'dual')


def measure(w, gate, up, x, ids, control):
    gp, shape, q, _ = w._device[gate]
    uptr, up_shape, up_q, _ = w._device[up]
    assert q == up_q == Q.Q4_K and shape == up_shape
    experts, n, k = shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, x_rows = w._selected_geometry(gate, shape, x, ids)
    assert x_rows == 32 and x.size <= w._max_input and 2 * rows * n <= w._max_output
    rt = w.runtime
    args = (x_rows, rows, experts, k, n)

    def run(arm):
        y = np.empty((2, *ids.shape, n), dtype=np.float32)
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch, opts = w._stage_expert_routes(q, n, ids)
        assert launch is w._pair_rows and opts['pair_count'] < rows
        kw = dict(runtime=rt, library=w._libraries[q], **opts)
        if arm == 'dual':
            gguf_q4_k_selected_wavecol_pairrows_dual_f32(w._input, w._indices, gp, uptr, w._output, *args, **kw)
        else:
            launch(w._input, w._indices, gp, w._output, *args, **kw)
            launch(w._input, w._indices, uptr, w._output + rows * n * 4, *args, **kw)
        rt.memcpy(y.ctypes.data, w._output, y.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return y, opts['pair_count']

    want = np.stack(control(w, gate, up, x, ids))
    assert np.isfinite(want).all()
    for arm in ARMS:
        y, _ = run(arm)
        np.testing.assert_array_equal(y.view('u4'), want.view('u4'))
    samples = {arm: [] for arm in ARMS}
    for i in range(12):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            y, pairs = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(y.view('u4'), want.view('u4'))
    return dict(rows=rows, pairs=pairs, k=k, n=n, samples_ns=samples, exact=True,
                output_sha256=sha256(want.tobytes()).hexdigest(),
                speedup=median(samples['separate']) / median(samples['dual']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if c['id'].endswith('-p129')]
    assert len(cases) == 2
    rows = []
    pair = Hy4Weights.selected_pair
    chunk = Hy4Session.prefill_chunk
    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=512, max_active_requests=1)) as llm:
        llm.prepare()
        for case in cases:
            pos = None
            seen = set()

            def observe_chunk(s, tokens, **kw):
                nonlocal pos
                pos = s.position
                try:
                    return chunk(s, tokens, **kw)
                finally:
                    pos = None

            def observe_pair(w, gate, up, x, ids):
                layer = int(gate.split('.')[1])
                if pos in OFFSETS and layer in LAYERS:
                    assert (pos, layer) not in seen
                    seen.add((pos, layer))
                    r = measure(w, gate, up, x, ids, pair)
                    rows.append(dict(case=case['id'], offset=pos, layer=layer, **r))
                return pair(w, gate, up, x, ids)

            with patch.object(Hy4Session, 'prefill_chunk', observe_chunk), patch.object(Hy4Weights, 'selected_pair', observe_pair):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            controls = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert controls == {out.generated_token_ids} and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, l) for p in OFFSETS for l in LAYERS}
            print(case['id'], len(seen), 'exact', flush=True)
    summary = dict(speedup=geometric_mean(r['speedup'] for r in rows), wins=sum(r['speedup'] > 1 for r in rows),
                   exact_rows=len(rows))
    with args.output.open('x') as f:
        json.dump(dict(rows=rows, summary=summary), f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
