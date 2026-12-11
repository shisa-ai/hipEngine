"""Replay Hy4 wrapped sliding attention with private ring snapshots per worker."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.runtime import hy4_runner as runner

WORKERS = 4
OFFSETS = (512, 544)
LAYERS = (2, 20, 40)
ARMS = ('serial', 'workers4')
REPEATS = 12


def parallel(keys, positions, query, latent, kr, sinks, scale, pool):
    rank = latent.shape[-1]
    slots = positions % len(keys)
    out = np.empty((*query.shape[:2], rank), dtype=np.float32)

    def span(lo, hi):
        ring = keys.copy()
        # Every slot is unique within this chunk. Publish only earlier rows
        # before starting this span, and keep the physical order for BLAS.
        ring[slots[:lo], :rank] = latent[:lo]
        ring[slots[:lo], rank:] = kr[:lo]
        for j in range(lo, hi):
            slot = slots[j]
            ring[slot, :rank], ring[slot, rank:] = latent[j], kr[j]
            out[j] = runner.mla_attend(query[j], ring, ring[:, :rank], sinks, scale)

    edges = [len(query) * j // WORKERS for j in range(WORKERS + 1)]
    jobs = [pool.submit(span, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])]
    wait(jobs)
    for job in jobs:
        job.result()
    keys[slots, :rank] = latent
    keys[slots, rank:] = kr
    return out


def synthetic_check(serial, pool):
    rng = np.random.default_rng(74)
    initial = rng.standard_normal((19, 10), dtype=np.float32)
    for start, rows in ((19, 4), (34, 7), (37, 19)):
        positions = np.arange(start, start + rows)
        query = rng.standard_normal((rows, 8, 10), dtype=np.float32)
        latent = rng.standard_normal((rows, 8), dtype=np.float32)
        kr = rng.standard_normal((rows, 2), dtype=np.float32)
        sinks = rng.standard_normal(8, dtype=np.float32)
        scale = np.float32(0.25)
        a, b = initial.copy(), initial.copy()
        s = SimpleNamespace(cfg=SimpleNamespace(kv_rank=8), keys=[a])
        expected = serial(s, 0, positions, query, latent, kr, None, sinks, scale, None)
        actual = parallel(b, positions, query, latent, kr, sinks, scale, pool)
        np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
        np.testing.assert_array_equal(a.view('u4'), b.view('u4'))


def measure(serial, sess, layer, positions, query, latent, kr, sinks, scale, base, pool):
    keys = sess.keys[layer]
    seed = keys.copy()
    assert len(positions) == 32 <= len(keys) == 512 and positions[0] >= len(keys)
    assert np.array_equal(positions, np.arange(positions[0], positions[0] + len(positions)))
    replay = SimpleNamespace(cfg=sess.cfg, keys={layer: np.empty_like(keys)})
    ring = replay.keys[layer]

    def run(arm):
        if arm == 'serial':
            return serial(replay, layer, positions, query, latent, kr, None, sinks, scale, base)
        return parallel(ring, positions, query, latent, kr, sinks, scale, pool)

    ring[:] = seed
    expected = run('serial')
    final = ring.copy()
    assert np.isfinite(expected).all()
    samples = {arm: [] for arm in ARMS}
    for i in range(REPEATS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            ring[:] = seed
            start = perf_counter_ns()
            y = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(y.view('u4'), expected.view('u4'))
            np.testing.assert_array_equal(ring.view('u4'), final.view('u4'))
    return expected, final, dict(samples_ns=samples, output_sha256=sha256(expected.tobytes()).hexdigest(),
                                 ring_sha256=sha256(final.tobytes()).hexdigest(), ring_bytes=ring.nbytes,
                                 speedup=median(samples['serial']) / median(samples['workers4']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    assert os.environ.get('OPENBLAS_NUM_THREADS') == os.environ.get('OMP_NUM_THREADS') == '1'
    assert len(os.sched_getaffinity(0)) >= WORKERS
    ref = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(ref['model_shards'][0]['path']).resolve()
    cases = [c for c in ref['cases'] if len(c['tokens']) == 577]
    assert len(cases) == 2
    serial = runner.Hy4Session._attend_chunk
    rows, controls = [], {}
    with ThreadPoolExecutor(WORKERS) as pool, closing(LLM(
            args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)) as llm:
        synthetic_check(serial, pool)
        llm.prepare()
        for case in cases:
            name = case['id']
            seen = set()

            def attend(sess, layer, positions, query, latent, kr, index, sinks, scale, base):
                offset = int(positions[0])
                if offset not in OFFSETS or layer not in LAYERS:
                    return serial(sess, layer, positions, query, latent, kr, index, sinks, scale, base)
                assert sess.cfg.sliding[layer] and index is None and (offset, layer) not in seen
                expected, final, stats = measure(serial, sess, layer, positions, query, latent, kr,
                                                 sinks, scale, base, pool)
                result = serial(sess, layer, positions, query, latent, kr, index, sinks, scale, base)
                np.testing.assert_array_equal(result.view('u4'), expected.view('u4'))
                np.testing.assert_array_equal(sess.keys[layer].view('u4'), final.view('u4'))
                seen.add((offset, layer))
                rows.append(dict(case=name, offset=offset, layer=layer, **stats))
                return result

            with patch.object(runner.Hy4Session, '_attend_chunk', attend):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            assert seen == {(offset, layer) for offset in OFFSETS for layer in LAYERS}
            assert out.prompt_tokens == 577 and out.finish_details.sampler_mode == 'greedy_fast'
            assert {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == name} == {out.generated_token_ids}
            controls[name] = out.generated_token_ids
            print(name, len(seen), 'bit-exact chunks', flush=True)
    assert len(rows) == 12
    summary = dict(exact_chunks=len(rows), speedup=geometric_mean(r['speedup'] for r in rows),
                   wins=sum(r['speedup'] > 1 for r in rows))
    with args.output.open('x') as f:
        json.dump(dict(rows=rows, controls=controls, summary=summary), f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
