"""Screen reusable NumPy activation buffers on natural Hy4 prefill operands."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.kernels.cpu_reference.hy4 import sigmoid
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

LAYERS = (1, 21, 41)
POSITIONS = (0, 256, 544)
ARMS = ('reference', 'reuse', 'reuse_where')
REPEATS = 20


def reference(gate, up, limit):
    gate = np.minimum(gate, limit)
    up = np.clip(up, -limit, limit)
    return gate * sigmoid(gate) * up


def reuse(gate, up, limit, out, numerator, denominator, positive, *, use_where=False):
    np.minimum(gate, limit, out=out)
    np.abs(out, out=numerator)
    np.negative(numerator, out=numerator)
    np.exp(numerator, out=numerator)
    np.add(1, numerator, out=denominator)
    np.greater_equal(out, 0, out=positive)
    if use_where:
        np.divide(np.where(positive, 1, numerator), denominator, out=numerator)
    else:
        np.copyto(numerator, 1, where=positive)
        np.divide(numerator, denominator, out=numerator)
    np.multiply(out, numerator, out=out)
    np.clip(up, -limit, limit, out=numerator)
    np.multiply(out, numerator, out=out)
    return out


def measure(gate, up, limit):
    assert gate.shape == up.shape and gate.ndim == 3 and len(gate) == 32
    assert gate.dtype == up.dtype == np.float32
    assert gate.flags.c_contiguous and up.flags.c_contiguous
    scratch = (*[np.empty_like(gate) for _ in range(3)], np.empty(gate.shape, dtype=np.bool_))
    calls = {'reference': lambda: reference(gate, up, limit),
             'reuse': lambda: reuse(gate, up, limit, *scratch),
             'reuse_where': lambda: reuse(gate, up, limit, *scratch, use_where=True)}
    want = calls['reference']()
    assert np.isfinite(want).all()

    def check():
        for arm in ARMS[1:]:
            np.testing.assert_array_equal(calls[arm]().view('u4'), want.view('u4'))

    check()
    samples = {arm: [] for arm in ARMS}
    for i in range(REPEATS):
        shift = (i // 2) % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        for arm in order if i % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            result = calls[arm]()
            elapsed = perf_counter_ns() - start
            samples[arm].append(elapsed)
            assert result.shape == want.shape and result.dtype == want.dtype
            del result
    check()
    return want, dict(shape=gate.shape, limit=limit, samples_ns=samples,
                      operands_sha256=sha256(gate.tobytes() + up.tobytes()).hexdigest(),
                      output_sha256=sha256(want.tobytes()).hexdigest(),
                      speedup={arm: median(samples['reference']) / median(samples[arm]) for arm in ARMS[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 577]
    assert len(cases) == 2
    rows, controls = [], {}
    feedforward = Hy4Session._feedforward
    selected_pair = Hy4Weights.selected_pair
    routed_tail = Hy4Weights.routed_tail
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        for case in cases:
            tokens = case['tokens']
            llm.generate_detailed(tokens[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            scope, captured = None, None
            seen = set()

            def ffn(s, layer, x):
                nonlocal scope
                if s.position not in POSITIONS or layer not in LAYERS:
                    return feedforward(s, layer, x)
                assert scope is None and captured is None and (s.position, layer) not in seen
                scope = s.position, layer, s.cfg.clamps[layer]
                try:
                    return feedforward(s, layer, x)
                finally:
                    scope = None

            def pair(w, first, second, x, ids):
                nonlocal captured
                result = selected_pair(w, first, second, x, ids)
                if scope is not None:
                    assert first == f'blk.{scope[1]}.ffn_gate_exps.weight' and captured is None
                    captured = result
                return result

            def tail(w, down, up, x, ids, weights):
                nonlocal captured
                if scope is not None:
                    position, layer, limit = scope
                    assert down == f'blk.{layer}.ffn_down_exps.weight' and captured is not None
                    expected, stats = measure(*captured, limit)
                    captured = None
                    np.testing.assert_array_equal(expected.view('u4'), x.view('u4'))
                    rows.append(dict(case=case['id'], position=position, layer=layer, **stats))
                    seen.add((position, layer))
                return routed_tail(w, down, up, x, ids, weights)

            with patch.object(Hy4Session, '_feedforward', ffn), \
                 patch.object(Hy4Weights, 'selected_pair', pair), \
                 patch.object(Hy4Weights, 'routed_tail', tail):
                result, = llm.generate_detailed(tokens, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:2]) for r in ref['rows'] if r['case'] == case['id']}
            assert result.prompt_tokens == len(tokens) and result.generated_token_ids == expected
            assert result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, i) for p in POSITIONS for i in LAYERS}
            controls[case['id']] = expected
            print(case['id'], len(seen), 'exact activation samples', flush=True)
    finally:
        llm.close()
    args.output.write_text(json.dumps(dict(controls=controls, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
