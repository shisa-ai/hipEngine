"""Compare Hy4's host-staged and device-resident Q-B → key-head projections."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.build import build_hip
from hipengine.core.hip import HipRuntime
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights

ARMS = ('host', 'resident')
LAYERS = (1, 20, 41)
OFFSETS = (0, 96, 480, 512)
SAMPLES = 12
H2D, D2H = MemcpyKind.HOST_TO_DEVICE, MemcpyKind.DEVICE_TO_HOST
PARENT = 'gguf_q8_0_head_fourrows_f32_kernel'
CANDIDATE = 'hy4_q8_resident_query_f32_kernel'
SYMBOL = 'hipengine_hy4_q8_resident_query_f32'


def replace_one(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


def build(directory):
    source = q8._SOURCE.read_text()
    start = source.index(f'__global__ void {PARENT}(')
    end = source.index('\ntemplate <typename out_t, int qtype>', start)
    body = source[start:end].replace(PARENT, CANDIDATE)
    # Keep the parent's arithmetic. Only change the source stride and publish
    # the untouched RoPE suffix once per head/tile, in a second output plane.
    for old, new in (
        ('int out_features) {', 'int out_features, int rope, float* __restrict__ suffix) {'),
        ('  const float* first = x + row * in_features;\n  const int64_t stride = static_cast<int64_t>(heads) * in_features;',
         '''  const int64_t pitch = static_cast<int64_t>(in_features) + rope;
  const float* first = x + row * pitch;
  const int64_t stride = heads * pitch;
  if (blockIdx.x == 0) {
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      for (int j = tid; j < rope; j += blockDim.x) {
        suffix[(row + r * static_cast<int64_t>(heads)) * rope + j] =
            first[r * stride + in_features + j];
      }
    }
  }'''),
    ):
        body = replace_one(body, old, new)
    source = source[:end] + '\n' + body + source[end:]
    source += f'''
extern "C" int {SYMBOL}(
    const float* x, const uint8_t* weight, float* out, int tokens,
    int heads, int k, int n, int rope, hipStream_t stream) {{
  if (!x || !weight || !out || tokens != 32 || heads <= 0 || heads > 65535 ||
      k != 192 || n != 512 || rope != 64) {{
    return static_cast<int>(hipErrorInvalidValue);
  }}
  const int64_t rows = static_cast<int64_t>(tokens) * heads;
  {CANDIDATE}<<<dim3(n / 8, heads, tokens / 4), 128, 0, stream>>>(
      x, weight, out, heads, k, n, rope, out + rows * n);
  return static_cast<int>(hipGetLastError());
}}
'''
    path = directory / 'resident_query.hip'
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    lib = build_hip(sources=[path], family='hy4_resident_query_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_resident_query.so')
    fn = getattr(lib, SYMBOL)
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int] * 5 + [ct.c_void_p]
    fn.restype = ct.c_int
    return fn, sha256(source.encode()).hexdigest()


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def screen(w, query_name, key_name, qr, q, expected, positions, base, fn):
    query_weight, (nq, kq), codec, _ = w._device[query_name]
    key_weight, (heads, n, k), key_codec, _ = w._device[key_name]
    tokens, _, qk = q.shape
    rope = qk - k
    assert tokens == 32 and codec == key_codec == Q.Q8_0 and nq == heads * qk
    assert qr.shape == (tokens, kq) and q.shape == (tokens, heads, qk)
    assert expected.shape == (tokens, heads, n) and qr.dtype == q.dtype == expected.dtype == np.float32
    assert len(positions) == tokens and np.isfinite(q).all() and np.isfinite(expected).all()
    assert max(qr.size, tokens * heads * (n + rope)) <= w._max_output
    assert q.size <= w._max_input
    rt = w.runtime
    options = dict(runtime=rt, library=w._libraries[codec])
    dense = w._dense_launch(codec, tokens, kq, nq)
    host_linear, host_heads = Hy4Weights.linear, Hy4Weights.project_heads
    split = tokens * heads * n

    def host():
        full = host_linear(w, query_name, qr).reshape(q.shape)
        return host_heads(w, key_name, full[..., :k]), full[..., k:]

    def resident():
        x = np.ascontiguousarray(qr)
        packed = np.empty(tokens * heads * (n + rope), dtype=np.float32)
        # The normal output arena can hold both packed planes. Stage qr there
        # first, then reuse it once Q-B has written to the other arena.
        rt.memcpy(w._output, x.ctypes.data, x.nbytes, H2D)
        dense(w._output, query_weight, w._input, tokens, kq, nq, **options)
        rt.check(fn(w._input, key_weight, w._output, tokens, heads, k, n, rope, 0))
        rt.memcpy(packed.ctypes.data, w._output, packed.nbytes, D2H)
        return packed[:split].reshape(expected.shape), packed[split:].reshape(tokens, heads, rope)

    def finish(parts):
        nope, tail = parts
        return np.concatenate((nope, runner.rope(tail, positions[:, None], base)), axis=-1)

    suffix = q[..., k:]
    oracle = finish((expected, suffix))
    paths = dict(host=host, resident=resident)
    plans = {arm: [] for arm in ARMS}
    copy = HipRuntime.memcpy
    for arm, run in paths.items():
        def record(runtime, dst, src, size, kind):
            assert runtime is rt
            plans[arm].append((MemcpyKind(kind).name, size))
            return copy(runtime, dst, src, size, kind)

        with patch.object(HipRuntime, 'memcpy', record):
            nope, tail = run()
        np.testing.assert_array_equal(nope.view('u4'), expected.view('u4'))
        np.testing.assert_array_equal(tail.view('u4'), suffix.view('u4'))
    assert plans['host'] == [(H2D.name, qr.nbytes), (D2H.name, q.nbytes),
                             (H2D.name, q[..., :k].nbytes), (D2H.name, expected.nbytes)]
    assert plans['resident'] == [(H2D.name, qr.nbytes), (D2H.name, oracle.nbytes)]
    samples = {arm: [] for arm in ARMS}
    for rep in range(-2, SAMPLES):
        for arm in ARMS if rep % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            result = finish(paths[arm]())
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(result.view('u4'), oracle.view('u4'))
            if rep >= 0:
                samples[arm].append(elapsed)
    return dict(qr_shape=qr.shape, q_shape=q.shape, projected_shape=expected.shape,
                qr_sha256=digest(qr), projected_sha256=digest(expected), rope_input_sha256=digest(suffix),
                query_sha256=digest(oracle), copies=plans, samples_ns=samples,
                speedup=median(samples['host']) / median(samples['resident']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 545]
    assert len(cases) == 2
    fn, source_sha = build(args.output.parent)
    original = runner.Hy4Session._attention_chunk
    linear, heads = Hy4Weights.linear, Hy4Weights.project_heads
    rows, controls = [], {}
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    try:
        llm.prepare()
        for case in cases:
            seen = set()

            def attend(session, layer, x):
                offset = session.position
                if offset not in OFFSETS or layer not in LAYERS:
                    return original(session, layer, x)
                assert len(x) == 32 and (offset, layer) not in seen
                seen.add((offset, layer))
                query_name, key_name = (f'blk.{layer}.{suffix}.weight' for suffix in ('attn_q_b', 'attn_k_b'))
                cfg = session.cfg
                base = cfg.swa_rope_base if cfg.sliding[layer] else cfg.rope_base
                captured = {}

                def capture_linear(w, name, operand, indices=None):
                    result = linear(w, name, operand, indices)
                    if name == query_name:
                        assert indices is None and 'qr' not in captured
                        captured['qr'] = operand
                        captured['q'] = result.reshape(len(x), cfg.heads[layer], cfg.qk)
                    return result

                def capture_heads(w, name, operand):
                    result = heads(w, name, operand)
                    if name == key_name:
                        assert 'expected' not in captured
                        np.testing.assert_array_equal(operand, captured['q'][..., :-cfg.rope])
                        captured['expected'] = result
                    return result

                with (patch.object(Hy4Weights, 'linear', capture_linear),
                      patch.object(Hy4Weights, 'project_heads', capture_heads)):
                    control = original(session, layer, x)
                row = screen(session.weights, query_name, key_name, positions=np.arange(offset, offset + len(x)),
                             base=base, fn=fn, **captured)
                rows.append(dict(case=case['id'], offset=offset, layer=layer, **row))
                print(case['id'], offset, layer, round(row['speedup'], 4), flush=True)
                return control

            with patch.object(runner.Hy4Session, '_attention_chunk', attend):
                result, = llm.generate_detailed(case['tokens'], SamplingParams(
                    max_tokens=3, temperature=0, seed=12345, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert result.generated_token_ids == expected and result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(offset, layer) for offset in OFFSETS for layer in LAYERS}
            controls[case['id']] = expected
        args.output.write_text(json.dumps(dict(rows=rows, controls=controls, candidate_sha256=source_sha),
                                         indent=2, allow_nan=False) + '\n')
    finally:
        llm.close()


if __name__ == '__main__':
    main()
