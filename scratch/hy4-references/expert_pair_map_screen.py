"""Screen stable paired-expert route-map construction on captured Hy4 routes."""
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
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights, _expert_pair_map

LAYERS = (1, 21, 41)
OFFSETS = (0, 64, 96)
ARMS = ('repeat', 'scan')
REPEATS = 48


def scan_pair_map(ids):
    flat = ids.ravel()
    order = flat.argsort(kind='stable')
    sorted_ids = flat[order]
    pos = np.arange(flat.size)
    starts = np.zeros_like(pos)
    starts[1:] = np.where(sorted_ids[1:] != sorted_ids[:-1], pos[1:], 0)
    np.maximum.accumulate(starts, out=starts)
    first = pos[((pos - starts) & 1) == 0]
    following = np.minimum(first + 1, flat.size - 1)
    out = np.empty((len(first), 3), dtype=np.int32)
    out[:, 0] = sorted_ids[first]
    out[:, 1] = order[first]
    out[:, 2] = np.where((following > first) & (sorted_ids[first] == sorted_ids[following]), order[following], -1)
    return out


def edge_check():
    rng = np.random.default_rng(108)
    for rows in (1, 2, 3, 7, 31, 32):
        n = rows * 16
        for ids in (np.zeros(n, dtype=np.int64), np.arange(n), np.arange(n) // 3,
                    rng.integers(0, 256, (rows, 32))[:, ::2],
                    rng.integers(0, 7, (16, rows)).T):
            np.testing.assert_array_equal(scan_pair_map(ids), _expert_pair_map(ids))
    for ids in (np.array([42]), np.array([1, 0, 1, 0, 1])):
        np.testing.assert_array_equal(scan_pair_map(ids), _expert_pair_map(ids))


def measure(ids):
    assert ids.shape == (32, 16) and ids.dtype == np.int64
    expected = _expert_pair_map(ids)
    calls = dict(zip(ARMS, (_expert_pair_map, scan_pair_map), strict=True))
    for f in calls.values():
        np.testing.assert_array_equal(f(ids), expected)
    samples = {arm: [] for arm in ARMS}
    for i in range(REPEATS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            out = calls[arm](ids)
            samples[arm].append(perf_counter_ns() - start)
            assert out.dtype == expected.dtype == np.int32 and out.flags.c_contiguous
            np.testing.assert_array_equal(out, expected)
    return dict(input_sha256=sha256(ids.tobytes()).hexdigest(), map_sha256=sha256(expected.tobytes()).hexdigest(),
                routes=ids.size, entries=len(expected), samples_ns=samples,
                speedup=median(samples['repeat']) / median(samples['scan']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ('model', 'reference', 'output'):
        p.add_argument(field, type=Path)
    args = p.parse_args()
    edge_check()
    ref = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(ref['model_shards'][0]['path']).resolve()
    cases = [c for c in ref['cases'] if c['id'].endswith('-p129')]
    assert len(cases) == 2
    chunk, pair = Hy4Session.prefill_chunk, Hy4Weights.selected_pair
    rows, controls = [], {}
    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=512, max_active_requests=1)) as llm:
        llm.prepare()
        for case in cases:
            pos = None
            seen = set()

            def observe_chunk(session, ids, **kw):
                nonlocal pos
                pos = session.position
                try:
                    return chunk(session, ids, **kw)
                finally:
                    pos = None

            def observe_pair(w, gate, up, x, ids):
                layer = int(gate.split('.')[1])
                if pos in OFFSETS and layer in LAYERS:
                    assert (pos, layer) not in seen
                    seen.add((pos, layer))
                    rows.append(dict(case=case['id'], offset=pos, layer=layer, **measure(ids)))
                return pair(w, gate, up, x, ids)

            with patch.object(Hy4Session, 'prefill_chunk', observe_chunk), \
                 patch.object(Hy4Weights, 'selected_pair', observe_pair):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            assert seen == {(pos, layer) for pos in OFFSETS for layer in LAYERS}
            assert out.prompt_tokens == 129 and out.finish_details.sampler_mode == 'greedy_fast'
            assert {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']} == {out.generated_token_ids}
            controls[case['id']] = out.generated_token_ids
    assert len(rows) == 18
    ratios = [r['speedup'] for r in rows]
    summary = dict(exact_maps=len(rows), speedup=geometric_mean(ratios), wins=sum(r > 1 for r in ratios),
                   median_saved_ns=median(median(r['samples_ns']['repeat']) - median(r['samples_ns']['scan']) for r in rows))
    with args.output.open('x') as f:
        json.dump(dict(rows=rows, controls=controls, summary=summary), f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
