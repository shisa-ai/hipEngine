"""Screen reuse of Hy4 expert route uploads, keeping host activation unchanged."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.cpu_reference.hy4 import sigmoid
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights


ARMS = ('restage', 'reuse')
LAYERS = (1, 21, 41)
POSITIONS = (0, 256, 544, 577)


def measure(s, layer, x, ids, weights):
    w = s.weights
    p = f'blk.{layer}.'
    gate, up, down, final = (p + n + '.weight' for n in (
        'ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps', 'ffn_routed_up'))
    _, (experts, hidden, latent), codec, _ = w._device[gate]
    assert w._device[up][1:3] == ((experts, hidden, latent), codec)
    assert w._device[down][1:3] == ((experts, latent, hidden), codec)
    assert codec == Q.Q4_K and w._routed_sum is not None
    assert ids.dtype.kind in 'iu' and weights.dtype == np.float32 and ids.shape == weights.shape
    assert x.dtype == np.float32 and x.shape == (*ids.shape[:-1], latent)
    width = ids.size // ids.shape[-1]
    assert width in (1, 32)
    limit = s.cfg.clamps[layer]
    original_stage = w._stage_expert_routes
    memcpy = w.runtime.memcpy
    staged = None
    reuse = False
    calls = 0

    def stage(qtype, n, selected):
        nonlocal calls, staged
        calls += 1
        assert calls in (1, 2) and (qtype, n) == (codec, hidden if calls == 1 else latent)
        assert selected is ids  # One unmodified route array, scoped to this replay.
        if calls == 1 or not reuse:
            launch, opts = original_stage(qtype, n, selected)
            if calls == 1:
                staged = opts
            else:
                assert opts == staged
            return launch, opts
        # Paired routes use the same leaf at both output widths. Raw indices
        # use the down projection's normal geometry-based launcher.
        return (w._pair_rows if staged else w._selected_launch(qtype, n)), staged

    def run(arm):
        nonlocal calls, reuse, staged
        calls, reuse, staged = 0, arm == 'reuse', None
        with patch.object(w, '_stage_expert_routes', stage):
            g, u = w.selected_pair(gate, up, x, ids)
            g = np.minimum(g, limit)
            u = np.clip(u, -limit, limit)
            result = w.routed_tail(down, final, g * sigmoid(g) * u, ids, weights)
        assert calls == 2 and staged is not None and np.isfinite(result).all()
        return result, staged.get('pair_count', 0)

    outs, traffic, pair_counts = {}, {}, {}
    for arm in ARMS:
        copies = Counter()
        route_bytes = []

        def record(dst, src, size, kind):
            direction = MemcpyKind(kind)
            copies[direction.name] += 1
            if direction == MemcpyKind.HOST_TO_DEVICE and dst == w._indices:
                route_bytes.append(size)
            return memcpy(dst, src, size, kind)

        with patch.object(w.runtime, 'memcpy', record):
            outs[arm], pair_counts[arm] = run(arm)
        n = 2 if arm == 'restage' else 1
        assert copies == {'HOST_TO_DEVICE': 3 + n, 'DEVICE_TO_HOST': 2}
        assert route_bytes == [12 * pair_counts[arm] if pair_counts[arm] else ids.size * 8] * n
        traffic[arm] = dict(copies=dict(copies), route_upload_bytes=route_bytes)
    assert pair_counts[ARMS[0]] == pair_counts[ARMS[1]]
    samples = {arm: [] for arm in ARMS}
    expected = outs['restage']
    for arm in ARMS:
        np.testing.assert_array_equal(outs[arm].view('u4'), expected.view('u4'))
    for repeat in range(10):
        for arm in ARMS if repeat % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            result, count = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            assert count == pair_counts[arm]
            np.testing.assert_array_equal(result.view('u4'), expected.view('u4'))
    return dict(width=width, route_count=ids.size, pair_count=pair_counts['restage'], traffic=traffic,
                samples_ns=samples, output_sha256=sha256(expected.tobytes()).hexdigest(),
                speedup=median(samples['restage']) / median(samples['reuse']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 577]
    assert len(cases) == 2
    rows, controls = [], {}
    feedforward, pair, tail = Hy4Session._feedforward, Hy4Weights.selected_pair, Hy4Weights.routed_tail
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024)
    try:
        llm.prepare()
        for case in cases:
            pending = scope = None
            seen = set()

            def capture(s, layer, x):
                nonlocal scope
                if s.position not in POSITIONS or layer not in LAYERS:
                    return feedforward(s, layer, x)
                assert scope is None and pending is None and (s.position, layer) not in seen
                scope = s, layer
                try:
                    return feedforward(s, layer, x)
                finally:
                    scope = None

            def capture_pair(w, first, second, x, ids):
                nonlocal pending
                if scope is not None:
                    assert pending is None and first == f'blk.{scope[1]}.ffn_gate_exps.weight'
                    pending = x, ids
                return pair(w, first, second, x, ids)

            def capture_tail(w, down, up, x, ids, weights):
                nonlocal pending
                result = tail(w, down, up, x, ids, weights)
                if scope is not None:
                    s, layer = scope
                    assert pending is not None and pending[1] is ids
                    z, _ = pending
                    pending = None
                    with patch.object(Hy4Weights, 'selected_pair', pair), patch.object(Hy4Weights, 'routed_tail', tail):
                        row = measure(s, layer, z, ids, weights)
                    assert row['output_sha256'] == sha256(result.tobytes()).hexdigest()
                    seen.add((s.position, layer))
                    rows.append(dict(case=case['id'], position=s.position, layer=layer, **row))
                    print(case['id'], s.position, layer, row['speedup'], flush=True)
                return result

            with patch.object(Hy4Session, '_feedforward', capture), \
                 patch.object(Hy4Weights, 'selected_pair', capture_pair), patch.object(Hy4Weights, 'routed_tail', capture_tail):
                result, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:2]) for r in ref['rows'] if r['case'] == case['id']}
            assert result.generated_token_ids == expected and result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, i) for p in POSITIONS for i in LAYERS}
            controls[case['id']] = expected
    finally:
        llm.close()
    args.output.write_text(json.dumps(dict(controls=controls, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
