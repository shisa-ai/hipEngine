"""Measure Q4_K paired-route workgroup size on real gate/up and down projections."""
import argparse
from contextlib import closing, ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

THREADS = (128, 64, 256)
OFFSETS = (0, 64, 96)
LAYERS = (1, 21, 41)
REPEATS = 12


def measure(w, names, x, ids):
    mats = [w._device[name] for name in names]
    _, (experts, n, k), qtype, _ = mats[0]
    assert qtype == Q.Q4_K and all(m[1:3] == mats[0][1:3] for m in mats)
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, x_rows = w._selected_geometry(names[0], mats[0][1], x, ids)
    assert rows == ids.size and x.size <= w._max_input
    rt = w.runtime
    size = rows * n * 4
    ys = {t: np.empty((len(names), rows, n), dtype=np.float32) for t in THREADS}
    assert ys[128].size <= w._max_output

    def run(t):
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch, opts = w._stage_expert_routes(qtype, n, ids)
        assert launch is w._pair_rows and opts['pair_count'] < rows
        for i, (ptr, _, _, _) in enumerate(mats):
            launch(w._input, w._indices, ptr, w._output + i * size, x_rows, rows, experts, k, n,
                   threads=t, runtime=rt, library=w._libraries[qtype], **opts)
        rt.memcpy(ys[t].ctypes.data, w._output, ys[t].nbytes, MemcpyKind.DEVICE_TO_HOST)
        return opts['pair_count']

    pairs = run(128)
    ref = ys[128].copy().view('u4')
    assert np.isfinite(ys[128]).all()
    for t in THREADS[1:]:
        assert run(t) == pairs
        np.testing.assert_array_equal(ys[t].view('u4'), ref)
    samples = {t: [] for t in THREADS}
    for repeat in range(REPEATS):
        shift = (repeat // 2) % len(THREADS)
        order = THREADS[shift:] + THREADS[:shift]
        for t in order if repeat % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            count = run(t)
            samples[t].append(perf_counter_ns() - start)
            assert count == pairs
            np.testing.assert_array_equal(ys[t].view('u4'), ref)
    return dict(rows=rows, x_rows=x_rows, pairs=pairs, n=n, k=k, exact=True,
                output_sha256=sha256(ref.tobytes()).hexdigest(), samples_ns=samples,
                speedup={t: median(samples[128]) / median(samples[t]) for t in THREADS[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(reference['model_shards'][0]['path']).resolve()
    cases = [c for c in reference['cases'] if c['id'].endswith('-p129')]
    assert len(cases) == 2
    pair, tail, chunk = Hy4Weights.selected_pair, Hy4Weights.routed_tail, Hy4Session.prefill_chunk
    rows, controls = [], {}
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

            def collect(w, names, x, ids, role):
                layer = int(names[0].split('.')[1])
                if pos in OFFSETS and layer in LAYERS and ids.ndim == 2 and len(ids) == 32:
                    key = (pos, layer, role)
                    assert key not in seen
                    seen.add(key)
                    rows.append(dict(case=case['id'], offset=pos, layer=layer, role=role, **measure(w, names, x, ids)))

            def observe_pair(w, gate, up, x, ids):
                collect(w, (gate, up), x, ids, 'gate_up')
                return pair(w, gate, up, x, ids)

            def observe_tail(w, down, up, x, ids, weights):
                collect(w, (down,), x, ids, 'down')
                return tail(w, down, up, x, ids, weights)

            with ExitStack() as stack:
                stack.enter_context(patch.object(Hy4Session, 'prefill_chunk', observe_chunk))
                stack.enter_context(patch.object(Hy4Weights, 'selected_pair', observe_pair))
                stack.enter_context(patch.object(Hy4Weights, 'routed_tail', observe_tail))
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            expected = {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case['id']}
            assert expected == {out.generated_token_ids} and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, l, role) for p in OFFSETS for l in LAYERS for role in ('gate_up', 'down')}
            controls[case['id']] = out.generated_token_ids
            print(case['id'], len(seen), 'bit-exact', flush=True)
    assert len(rows) == 36
    summary = {t: {role: dict(speedup=geometric_mean(r['speedup'][t] for r in rows if r['role'] == role),
                              wins=sum(r['speedup'][t] > 1 for r in rows if r['role'] == role))
                   for role in ('gate_up', 'down')} for t in THREADS[1:]}
    with args.output.open('x') as f:
        json.dump(dict(rows=rows, controls=controls, summary=summary), f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
