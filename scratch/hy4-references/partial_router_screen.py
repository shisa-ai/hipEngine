"""Replay stable partial expert selection on unmodified Hy4 prefill logits."""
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
from hipengine.kernels.cpu_reference.hy4 import select_experts, sigmoid
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

LAYERS = (1, 21, 41)
OFFSETS = (0, 64, 96)
REPEATS = 12


def scalar(logits, bias, k, scale):
    return tuple(map(np.stack, zip(*(select_experts(row, bias, k, scale) for row in logits))))


def batched(logits, bias, k, scale, *, partial=False):
    prob = sigmoid(logits)
    scores = -(prob + bias)
    if partial and k < scores.shape[1]:
        # Find one extra route to detect ties spanning the cutoff. Sort candidate
        # IDs first so a stable key sort preserves the original expert order.
        indices = np.argpartition(scores, k, axis=1)[:, :k + 1].copy()
        indices.sort(axis=1)
        chosen = np.take_along_axis(scores, indices, axis=1)
        order = np.argsort(chosen, axis=1, kind='stable')
        ids = np.take_along_axis(indices, order[:, :k], axis=1)
        boundary = np.take_along_axis(chosen, order[:, k - 1:k + 1], axis=1)
        tied = ~(boundary[:, 0] < boundary[:, 1])
        if tied.any():
            ids[tied] = np.argsort(scores[tied], axis=1, kind='stable')[:, :k]
    else:
        ids = np.argsort(scores, axis=1, kind='stable')[:, :k].copy()
    weights = np.take_along_axis(prob, ids, axis=1)
    # Match the scalar divide in Python float before narrowing and multiplying.
    sums = weights.sum(axis=1).astype(np.float64)
    factors = (scale / np.maximum(sums, 6.103515625e-5)).astype(weights.dtype)
    return ids, weights * factors[:, None]


def arrays_exact(actual, expected):
    for a, b in zip(actual, expected, strict=True):
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a.view('u1'), b.view('u1'))


def self_check():
    rng = np.random.default_rng(980)
    logits = rng.standard_normal((32, 512), dtype=np.float32)[:, ::2]
    logits[0, :] = 0
    logits[1, ::2] = 100
    logits[2, :] = -100
    logits[3, :10] = 100
    logits[4, :4] = np.nan
    for bias in (0, np.zeros(256, np.float32), rng.standard_normal(256, dtype=np.float32)):
        for k in (1, 16, 255, 256):
            expected = scalar(logits, bias, k, 2.5)
            for partial in (False, True):
                arrays_exact(batched(logits, bias, k, 2.5, partial=partial), expected)


def replay(operands):
    logits, bias, k, scale = operands
    arms = {'scalar': lambda: scalar(*operands), 'full': lambda: batched(*operands),
            'partial': lambda: batched(*operands, partial=True)}
    assert logits.shape[0] == 32 and np.isfinite(logits).all()
    expected = arms['scalar']()
    for fn in arms.values():
        arrays_exact(fn(), expected)
    names = tuple(arms)
    timings = {a: [] for a in arms}
    for repeat in range(REPEATS):
        start_arm = (repeat // 2) % len(names)
        order = names[start_arm:] + names[:start_arm]
        for arm in order if repeat % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            output = arms[arm]()
            timings[arm].append(perf_counter_ns() - start)
            arrays_exact(output, expected)
    return dict(shape=logits.shape, k=k, samples_ns=timings,
                input_sha256=sha256(logits.tobytes() + np.asarray(bias).tobytes()).hexdigest(),
                output_sha256=sha256(expected[0].tobytes() + expected[1].tobytes()).hexdigest(),
                speedup={arm: median(timings['scalar']) / median(timings[arm]) for arm in names[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    self_check()
    reference = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(reference['model_shards'][0]['path']).resolve()
    cases = [c for c in reference['cases'] if len(c['tokens']) == 129]
    assert len(cases) == 2
    chunk, linear = Hy4Session.prefill_chunk, Hy4Weights.linear
    rows, controls = [], {}
    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=512, max_active_requests=1)) as llm:
        llm.prepare()
        for case in cases:
            offset, cfg = None, None
            collected = {}

            def observe_chunk(session, tokens, **kw):
                nonlocal offset, cfg
                offset, cfg = session.position, session.cfg
                try:
                    return chunk(session, tokens, **kw)
                finally:
                    offset, cfg = None, None

            def observe_linear(w, name, x, indices=None):
                out = linear(w, name, x, indices)
                if offset in OFFSETS and name.endswith('.ffn_gate_inp.weight'):
                    layer = int(name.split('.')[1])
                    if layer in LAYERS:
                        key = offset, layer
                        assert key not in collected and indices is None and out.shape == (32, cfg.experts)
                        bias = w.optional_host(f'blk.{layer}.exp_probs_b.bias', 0)
                        collected[key] = (out.copy(), np.asarray(bias).copy(), cfg.top_k, cfg.expert_scale)
                return out

            with (patch.object(Hy4Session, 'prefill_chunk', observe_chunk),
                  patch.object(Hy4Weights, 'linear', observe_linear)):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in reference['rows'] if r['case'] == case['id']}
            assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
            assert collected.keys() == {(pos, layer) for pos in OFFSETS for layer in LAYERS}
            controls[case['id']] = expected
            for (pos, layer), operands in collected.items():
                rows.append(dict(case=case['id'], offset=pos, layer=layer, **replay(operands)))
    summary = {arm: dict(speedup=geometric_mean(row['speedup'][arm] for row in rows),
                         wins=sum(row['speedup'][arm] > 1 for row in rows)) for arm in ('full', 'partial')}
    with args.output.open('x') as stream:
        json.dump(dict(rows=rows, controls=controls, summary=summary), stream, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
