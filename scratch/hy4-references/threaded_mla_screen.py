"""Time independent Hy4 host attention queries on actual prompt operands."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.runtime import hy4_runner as runner


def apply(attend, calls, pool=None, workers=1):
    out = np.empty((len(calls), calls[0][0].shape[0], calls[0][2].shape[1]), dtype=np.float32)

    def span(lo, hi):
        for j in range(lo, hi):
            out[j] = attend(*calls[j])

    if pool is None:
        span(0, len(calls))
    else:
        # Contiguous spans minimize executor overhead and preserve each GEMM's shape.
        edges = [len(calls) * i // workers for i in range(workers + 1)]
        jobs = [pool.submit(span, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
        for job in jobs:
            job.result()
    return out


def measure(calls, attend, pool2, pool4):
    lengths = [len(k) for _, k, _, _, _ in calls]
    _, keys, latent, sinks, scale = calls[-1]
    assert lengths == list(range(len(keys) - len(calls) + 1, len(keys) + 1))
    assert all(k.ctypes.data == keys.ctypes.data and v.ctypes.data == latent.ctypes.data
               and b is sinks and s == scale for _, k, v, b, s in calls)
    arms = dict(serial=lambda: apply(attend, calls),
                workers2=lambda: apply(attend, calls, pool2, 2),
                workers4=lambda: apply(attend, calls, pool4, 4))
    baseline = arms['serial']()
    assert np.isfinite(baseline).all()
    for fn in arms.values():
        for _ in range(2):
            np.testing.assert_array_equal(fn().view('u4'), baseline.view('u4'))
    names = tuple(arms)
    samples = {name: [] for name in names}
    for i in range(6):
        shift = i % len(names)
        order = names[shift:] + names[:shift]
        for arm in order if i < len(names) else order[::-1]:
            start = perf_counter_ns()
            arms[arm]()
            samples[arm].append(perf_counter_ns() - start)
    q = np.stack([c[0] for c in calls])
    return dict(heads=q.shape[1], lengths=lengths, input_sha256=sha256(q.tobytes() + keys.tobytes()).hexdigest(),
                output_sha256=sha256(baseline.tobytes()).hexdigest(), samples_ns=samples,
                speedup={a: median(samples['serial']) / median(samples[a]) for a in names[1:]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--uncapped-blas', action='store_true', help='require BLAS thread caps to be unset')
    args = parser.parse_args()
    caps = {name: os.environ.get(name) for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
                                                   'GOTO_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')}
    if args.uncapped_blas:
        assert all(value is None for value in caps.values()), caps
    else:
        assert caps['OPENBLAS_NUM_THREADS'] == caps['OMP_NUM_THREADS'] == '1', caps
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) >= 4
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if c['id'] in ('general_en_plan-p512', 'mixed_ja_en_review-p512')]
    layers, offsets = {0, 1, 20, 41}, {0, 224, 480}
    assert len(cases) == 2
    session, attend = runner.Hy4Session, runner.mla_attend
    attention = session._attention_chunk
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024)
    results, controls = [], {}
    try:
        llm.prepare()
        with ThreadPoolExecutor(2) as pool2, ThreadPoolExecutor(4) as pool4:
            for case in cases:
                calls = None
                seen = set()

                def run_attend(*operands):
                    if calls is not None:
                        calls.append(operands)
                    return attend(*operands)

                def run_attention(s, layer, x):
                    nonlocal calls
                    if s.position not in offsets or layer not in layers:
                        return attention(s, layer, x)
                    key = s.position, layer
                    assert len(x) == 32 and s.position + len(x) <= len(s.keys[layer]) and key not in seen
                    seen.add(key)
                    calls = []
                    try:
                        control = attention(s, layer, x)
                        assert len(calls) == len(x)
                        row = dict(case=case['id'], depth=s.position, layer=layer, **measure(calls, attend, pool2, pool4))
                        results.append(row)
                        print(case['id'], *key, row['speedup'], flush=True)
                        return control
                    finally:
                        calls = None

                with patch.object(session, '_attention_chunk', run_attention), patch.object(runner, 'mla_attend', run_attend):
                    result, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
                expected = {tuple(r['output_ids'][:3]) for r in ref['runs']['32']['rows'] if r['case'] == case['id']}
                assert expected == {result.generated_token_ids} and result.finish_details.sampler_mode == 'greedy_fast'
                assert seen == {(depth, layer) for depth in offsets for layer in layers}
                controls[case['id']] = result.generated_token_ids
    finally:
        llm.close()
    args.output.write_text(json.dumps(dict(cpus=cpus, blas_caps=caps, numpy=np.__version__,
                                            controls=controls, rows=results), indent=2) + '\n')


if __name__ == '__main__':
    main()
