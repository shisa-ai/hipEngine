"""Screen rocBLAS Hy4 latent attention on contiguous prefill prefixes."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from hipengine.core.runtime import MemcpyKind
from hipengine.runtime import hy4_runner as runner

LAYERS = (0, 1, 20, 41)
POSITIONS = (0, 224, 480)
REPEATS = 8


def reference(query, keys, lengths, rank, sinks, scale):
    out = np.empty((*query.shape[:2], rank), dtype=np.float32)
    for j, n in enumerate(lengths):
        out[j] = runner.mla_attend(query[j], keys[:n], keys[:n, :rank], sinks, scale)
    return out


def candidate(blas, rt, ptrs, query, keys, lengths, rank, sinks, scale):
    q_ptr, keys_ptr, scores_ptr, out_ptr = ptrs
    tokens, heads, hidden = query.shape
    key_count = len(keys)
    scores = np.empty((tokens, heads, key_count), dtype=np.float32)
    out = np.empty((tokens, heads, rank), dtype=np.float32)

    def upload(ptr, host):
        rt.memcpy(ptr, host.ctypes.data, host.nbytes, MemcpyKind.HOST_TO_DEVICE)

    def read(host, ptr):
        rt.memcpy(host.ctypes.data, ptr, host.nbytes, MemcpyKind.DEVICE_TO_HOST)

    upload(q_ptr, query)
    upload(keys_ptr, keys)
    blas.sgemm_rowmajor_nt(q_ptr, keys_ptr, scores_ptr, rows=tokens * heads,
                          in_features=hidden, out_features=key_count)
    read(scores, scores_ptr)
    denom = np.empty((tokens, heads), dtype=np.float32)
    for j, n in enumerate(lengths):
        active = scores[j, :, :n]
        active *= scale
        maximum = np.maximum(active.max(axis=1), sinks)
        active -= maximum[:, None]
        np.exp(active, out=active)
        denom[j] = active.sum(axis=1) + np.exp(sinks - maximum)
        scores[j, :, n:] = 0
    upload(scores_ptr, scores)
    # Column-major view of row-major keys: first rank rows are values, with
    # the RoPE suffix skipped by the leading dimension. Reuse keys for all queries.
    blas.sgemm_strided_batched(keys_ptr, scores_ptr, out_ptr,
                              m=rank, n=heads, k=key_count, lda=hidden, ldb=key_count, ldc=rank,
                              stride_a=0, stride_b=heads * key_count, stride_c=heads * rank,
                              batch=tokens, trans_a=False, trans_b=False)
    read(out, out_ptr)
    out /= denom[:, :, None]
    return out


def measure(blas, rt, query, keys, lengths, rank, sinks, scale):
    assert query.ndim == 3 and query.shape[2] == keys.shape[1]
    assert query.flags.c_contiguous and keys.flags.c_contiguous
    assert query.dtype == keys.dtype == sinks.dtype == np.float32
    assert tuple(lengths) == tuple(range(len(keys) - len(query) + 1, len(keys) + 1))
    tokens, heads, hidden = query.shape
    assert 0 < rank < hidden
    sizes = (query.nbytes, keys.nbytes, tokens * heads * len(keys) * 4, tokens * heads * rank * 4)
    with closing(DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=rt)) as arena:
        ptrs = [arena.allocate(size).ptr for size in sizes]
        args = (query, keys, lengths, rank, sinks, scale)
        calls = {'host': lambda: reference(*args), 'rocblas': lambda: candidate(blas, rt, ptrs, *args)}
        want = calls['host']()
        got = calls['rocblas']()
        assert np.isfinite(want).all() and np.isfinite(got).all()
        np.testing.assert_allclose(got, want, atol=2e-5, rtol=2e-4)
        samples = {name: [] for name in calls}
        for r in range(REPEATS):
            for name in tuple(calls) if r % 2 == 0 else tuple(reversed(calls)):
                start = perf_counter_ns()
                out = calls[name]()
                samples[name].append(perf_counter_ns() - start)
                expected = want if name == 'host' else got
                np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
                del out
    diff = got.astype(np.float64) - want
    return want, dict(query_shape=query.shape, key_shape=keys.shape, latent_rank=rank,
                      samples_ns=samples, h2d_bytes=sum(sizes[:3]), d2h_bytes=sum(sizes[2:]),
                      max_abs=float(np.max(np.abs(diff))), rms=float(np.sqrt(np.mean(np.square(diff)))),
                      operand_sha256=sha256(query.tobytes() + keys.tobytes() + sinks.tobytes()).hexdigest(),
                      host_output_sha256=sha256(want.tobytes()).hexdigest(),
                      rocblas_output_sha256=sha256(got.tobytes()).hexdigest(),
                      speedup=median(samples['host']) / median(samples['rocblas']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if c['id'] in ('general_en_plan-p512', 'mixed_ja_en_review-p512')]
    assert len(cases) == 2
    rows, controls = [], {}
    original_chunk = runner.Hy4Session._attend_chunk
    original_attend = runner.mla_attend
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        with closing(Rocblas.load()) as blas:
            version = blas.version_string()
            for case in cases:
                name, ids = case['id'], case['tokens']
                seen = set()
                llm.generate_detailed(ids[:32], SamplingParams(max_tokens=2, temperature=0, ignore_eos=True))

                def attend(s, layer, positions, query, latent, kr, index, sinks, scale, base):
                    args = (s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    pos = int(positions[0])
                    if pos not in POSITIONS or layer not in LAYERS:
                        return original_chunk(*args)
                    assert (pos, layer) not in seen and len(query) == 32
                    captured = []

                    def record(q, keys, v, bias, factor):
                        assert bias is sinks and factor == scale
                        assert v.ctypes.data == keys.ctypes.data and v.shape[1] == s.cfg.kv_rank
                        captured.append(keys)
                        return original_attend(q, keys, v, bias, factor)

                    with patch.object(runner, 'mla_attend', record):
                        baseline = original_chunk(*args)
                    assert len(captured) == len(query)
                    keys = captured[-1]
                    assert all(k.ctypes.data == keys.ctypes.data for k in captured)
                    oracle, stats = measure(blas, s.weights.runtime, query, keys, [len(k) for k in captured],
                                            s.cfg.kv_rank, sinks, scale)
                    np.testing.assert_array_equal(baseline.view('u4'), oracle.view('u4'))
                    seen.add((pos, layer))
                    rows.append(dict(case=name, position=pos, layer=layer, **stats))
                    return baseline

                with patch.object(runner.Hy4Session, '_attend_chunk', attend):
                    result, = llm.generate_detailed(ids, SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
                expected, = {tuple(r['output_ids'][:3]) for run in ref['runs'] for r in run['rows'] if r['case'] == name}
                assert result.prompt_tokens == 512 and result.generated_token_ids == expected
                assert result.finish_details.sampler_mode == 'greedy_fast'
                assert seen == {(p, l) for p in POSITIONS for l in LAYERS}
                controls[name] = expected
                print(name, len(seen), 'attention samples validated', flush=True)
    finally:
        llm.close()
    args.output.write_text(json.dumps(dict(rocblas_version=version, controls=controls, rows=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
