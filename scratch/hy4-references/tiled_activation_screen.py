"""Screen serial cache tiling for Hy4's FP32 expert activation."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from expert_activation_screen import LAYERS, POSITIONS, reuse
from hipengine import LLM, SamplingParams
from hipengine.runtime.hy4_runner import Hy4Session
from threaded_activation_screen import digest

TILES = (8192, 16384, 32768)
ARMS = (0, *TILES)
REPEATS = 16


def tiled(gate, up, limit, out, work):
    """Write the full output but reuse the same temporary tile each time."""
    g, u, y = (a.reshape(-1) for a in (gate, up, out))
    tile = work[0].size
    for start in range(0, y.size, tile):
        stop = min(start + tile, y.size)
        n = stop - start
        reuse(g[start:stop], u[start:stop], limit, y[start:stop],
              *(a[:n] for a in work), use_where=True)
    return out


def measure(gate, up, limit, expected):
    assert gate.shape == up.shape == expected.shape == (32, 16, 1536)
    assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in (gate, up, expected))
    scratch = [np.empty(gate.shape, dtype=d) for d in (np.float32,) * 3 + (np.bool_,)]
    work = {tile: tuple(np.empty(tile, dtype=d) for d in (np.float32, np.float32, np.bool_))
            for tile in TILES}
    before = digest(gate, up)

    def run(tile):
        if tile == 0:
            return reuse(gate, up, limit, *scratch, use_where=True)
        return tiled(gate, up, limit, scratch[0], work[tile])

    for tile in ARMS:
        np.testing.assert_array_equal(run(tile).view('u4'), expected.view('u4'))
    samples = {str(tile): [] for tile in ARMS}
    for repeat in range(REPEATS):
        shift = (repeat // 2) % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        for tile in order if repeat % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            out = run(tile)
            samples[str(tile)].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
    assert digest(gate, up) == before
    return dict(shape=gate.shape, limit=limit, operands_sha256=before,
                output_sha256=digest(expected), samples_ns=samples)


def summarize(rows, controls):
    cases = {(name, pos, layer) for name in controls for pos in POSITIONS for layer in LAYERS}
    assert len(controls) == 2 and len(rows) == len(cases)
    assert {(r['case'], r['position'], r['layer']) for r in rows} == cases
    for row in rows:
        assert tuple(row['shape']) == (32, 16, 1536)
        assert all(len(bytes.fromhex(row[key])) == 32 for key in ('operands_sha256', 'output_sha256'))
        samples = row['samples_ns']
        assert set(samples) == set(map(str, ARMS))
        assert all(len(ts) == REPEATS and all(type(t) is int and t > 0 for t in ts) for ts in samples.values())

    def compare(tile):
        ratios = [median(r['samples_ns']['0']) / median(r['samples_ns'][str(tile)]) for r in rows]
        return dict(speedup=geometric_mean(ratios), wins=sum(v > 1 for v in ratios),
                    min_speedup=min(ratios), max_speedup=max(ratios),
                    reusable_scratch_bytes=4 * 32 * 16 * 1536 + 9 * tile)

    return {str(tile): compare(tile) for tile in TILES}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 577]
    assert len(cases) == 2
    ffn, activation = Hy4Session._feedforward, Hy4Session._prefill_expert_activation
    rows, controls = [], {}
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        for case in cases:
            name, tokens = case['id'], case['tokens']
            llm.generate_detailed(tokens[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            scope, seen = None, set()

            def capture_ffn(s, layer, x):
                nonlocal scope
                if s.position not in POSITIONS or layer not in LAYERS:
                    return ffn(s, layer, x)
                assert scope is None and (s.position, layer) not in seen
                scope = s.position, layer
                try:
                    return ffn(s, layer, x)
                finally:
                    scope = None

            def capture_activation(s, gate, up, limit):
                expected = activation(s, gate, up, limit)
                if scope is not None:
                    pos, layer = scope
                    rows.append(dict(case=name, position=pos, layer=layer, **measure(gate, up, limit, expected)))
                    seen.add(scope)
                return expected

            with patch.object(Hy4Session, '_feedforward', capture_ffn), \
                 patch.object(Hy4Session, '_prefill_expert_activation', capture_activation):
                result, = llm.generate_detailed(tokens, SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))
            want, = {tuple(row['output_ids'][:2]) for row in ref['rows'] if row['case'] == name}
            assert result.prompt_tokens == len(tokens) and result.generated_token_ids == want
            assert result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(pos, layer) for pos in POSITIONS for layer in LAYERS}
            controls[name] = want
            print(name, len(seen), 'bitwise activation comparisons', flush=True)
    finally:
        llm.close()
    report = dict(controls=controls, rows=rows, numpy_version=np.__version__, summary=summarize(rows, controls))
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report['summary']), flush=True)


if __name__ == '__main__':
    main()
