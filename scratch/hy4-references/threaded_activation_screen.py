"""Time parallel Hy4 CPU expert activation on real prefill operands."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from expert_activation_screen import LAYERS, POSITIONS, reuse
from hipengine import LLM, SamplingParams
from hipengine.runtime.hy4_runner import Hy4Session

WORKERS = (1, 2, 4)
REPEATS = 18  # Equal representation of each arm in every slot.


def apply(pool, workers, gate, up, limit, scratch):
    """Share scratch by disjoint row slices; join before returning the output."""
    if workers == 1:
        return reuse(gate, up, limit, *scratch, use_where=True)

    def activate(lo, hi):
        rows = slice(lo, hi)
        reuse(gate[rows], up[rows], limit, *(a[rows] for a in scratch), use_where=True)

    edges = [i * len(gate) // workers for i in range(workers + 1)]
    jobs = []
    try:
        for i in range(1, workers):
            jobs.append(pool.submit(activate, edges[i], edges[i + 1]))
        activate(0, edges[1])
    finally:
        wait(jobs)
    for job in jobs:
        job.result()
    return scratch[0]


def digest(*arrays):
    h = sha256()
    for array in arrays:
        h.update(memoryview(array).cast('B'))
    return h.hexdigest()


def measure(pool, gate, up, limit, expected):
    assert gate.shape == up.shape == expected.shape == (32, 16, 1536)
    assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in (gate, up, expected))
    assert np.isfinite(expected).all()
    scratch = (*[np.empty_like(gate) for _ in range(3)], np.empty(gate.shape, dtype=bool))
    before = digest(gate, up)
    samples = {n: [] for n in WORKERS}
    for n in WORKERS:
        np.testing.assert_array_equal(apply(pool, n, gate, up, limit, scratch).view('u4'), expected.view('u4'))
    for i in range(REPEATS):
        shift = (i // 2) % len(WORKERS)
        order = WORKERS[shift:] + WORKERS[:shift]
        for n in order if i % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            out = apply(pool, n, gate, up, limit, scratch)
            samples[n].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
    assert digest(gate, up) == before
    return dict(shape=gate.shape, limit=limit, operands_sha256=before, output_sha256=digest(expected),
                samples_ns={str(n): times for n, times in samples.items()})


def summarize(rows, case_ids):
    assert len(case_ids) == 2
    expected = {(case, pos, layer) for case in case_ids for pos in POSITIONS for layer in LAYERS}
    assert len(rows) == len(expected) and {(r['case'], r['position'], r['layer']) for r in rows} == expected
    ratios = {str(n): [] for n in WORKERS[1:]}
    for row in rows:
        assert tuple(row['shape']) == (32, 16, 1536)
        assert all(len(bytes.fromhex(row[key])) == 32 for key in ('operands_sha256', 'output_sha256'))
        samples = row['samples_ns']
        assert set(samples) == {str(n) for n in WORKERS}
        assert all(len(ts) == REPEATS and all(type(t) is int and t > 0 for t in ts) for ts in samples.values())
        for n, group in ratios.items():
            group.append(median(samples['1']) / median(samples[n]))
    return {n: dict(speedup=geometric_mean(group), wins=sum(v > 1 for v in group),
                    min_speedup=min(group), max_speedup=max(group)) for n, group in ratios.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [case for case in ref['cases'] if len(case['tokens']) == 577]
    assert len(cases) == 2
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) >= 4
    original_ffn, original_act = Hy4Session._feedforward, Hy4Session._prefill_expert_activation
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    rows, controls = [], {}
    try:
        llm.prepare()
        with ThreadPoolExecutor(max_workers=3) as pool:
            for case in cases:
                name, tokens = case['id'], case['tokens']
                llm.generate_detailed(tokens[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
                scope = None
                seen = set()

                def ffn(s, layer, x):
                    nonlocal scope
                    if s.position not in POSITIONS or layer not in LAYERS:
                        return original_ffn(s, layer, x)
                    assert scope is None and (s.position, layer) not in seen
                    scope = (s.position, layer)
                    try:
                        return original_ffn(s, layer, x)
                    finally:
                        scope = None

                def activation(s, gate, up, limit):
                    baseline = original_act(s, gate, up, limit)
                    if scope is not None:
                        pos, layer = scope
                        rows.append(dict(case=name, position=pos, layer=layer,
                                         **measure(pool, gate, up, limit, baseline)))
                        seen.add(scope)
                    return baseline

                with patch.object(Hy4Session, '_feedforward', ffn), \
                     patch.object(Hy4Session, '_prefill_expert_activation', activation):
                    result, = llm.generate_detailed(tokens, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
                want, = {tuple(row['output_ids'][:2]) for row in ref['rows'] if row['case'] == name}
                assert result.prompt_tokens == len(tokens) and result.generated_token_ids == want
                assert result.finish_details.sampler_mode == 'greedy_fast'
                assert seen == {(pos, layer) for pos in POSITIONS for layer in LAYERS}
                controls[name] = want
                print(name, len(seen), 'bitwise activation comparisons', flush=True)
    finally:
        llm.close()
    report = dict(controls=controls, rows=rows, cpu_affinity=cpus, numpy_version=np.__version__,
                  summary=summarize(rows, controls))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
