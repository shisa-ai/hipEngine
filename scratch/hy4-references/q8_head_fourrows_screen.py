"""Check and time four-token Q8_0 attention-head tiles on Hy4 operands."""
import argparse
import ctypes as ct
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.build import build_hip
from hipengine.core.hip import get_hip_runtime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType as Q, dequantize_gguf_data
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from tests._gguf_synthetic_weights import make_q8_0_weight

ARMS = ('pair', 'four')
LAYERS = (1, 20, 41)
OFFSETS = (0, 96, 480)
ROLES = ('attn_k_b.weight', 'attn_v_b.weight')
SAMPLES = 12
SYMBOL = 'hipengine_gguf_q8_0_head_fourrows_f32'


def build(directory):
    source = q8._SOURCE.read_text()
    parent_symbol = 'hipengine_gguf_q8_0_head_pairrows_f32'
    parent_kernel = 'gguf_q8_0_head_pairrows_f32_kernel'
    kernel = 'gguf_q8_0_head_fourrows_f32_kernel'
    start = source.index(f'__global__ void {parent_kernel}(')
    end = source.index('\ntemplate <typename out_t, int qtype>', start)
    body = f'''__global__ void {kernel}(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ out, int tokens, int heads, int in_features, int out_features) {{
  const int tid = threadIdx.x;
  const int col = blockIdx.x * 8;
  const int head = blockIdx.y;
  const int token = blockIdx.z * 4;
  const int64_t row = static_cast<int64_t>(token) * heads + head;
  const float* first = x + row * in_features;
  const int64_t stride = static_cast<int64_t>(heads) * in_features;
  const int row_bytes = gguf_k_row_bytes(8, in_features);
  const uint8_t* weights = qweight + (static_cast<int64_t>(head) * out_features + col) * row_bytes;
  float acc[4][8] = {{}};
  for (int k = tid; k < in_features; k += blockDim.x) {{
    float input[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) input[r] = first[r * stride + k];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {{
      const float w = q8_0_weight(weights + c * row_bytes, k);
      #pragma unroll
      for (int r = 0; r < 4; ++r) acc[r][c] += input[r] * w;
    }}
  }}
  __shared__ float sums[4][4][8];
  #pragma unroll
  for (int r = 0; r < 4; ++r) {{
    #pragma unroll
    for (int c = 0; c < 8; ++c) {{
      for (int offset = 16; offset > 0; offset >>= 1) acc[r][c] += __shfl_down(acc[r][c], offset);
      if ((tid & 31) == 0) sums[tid >> 5][r][c] = acc[r][c];
    }}
  }}
  __syncthreads();
  if (tid == 0) {{
    #pragma unroll
    for (int r = 0; r < 4; ++r) {{
      #pragma unroll
      for (int c = 0; c < 8; ++c) {{
        float value = 0.0f;
        for (int wave = 0; wave < 4; ++wave) value += sums[wave][r][c];
        out[(row + r * static_cast<int64_t>(heads)) * out_features + col + c] = value;
      }}
    }}
  }}
}}
'''
    source = source[:start] + body + source[end:]
    start = source.index(f'extern "C" int {parent_symbol}(')
    end = source.index('\nextern "C" int ', start + 1)
    wrapper = source[start:end]
    assert 'tokens < 1 || tokens > 131070' in wrapper and '(tokens + 1) / 2' in wrapper
    wrapper = (wrapper.replace(parent_symbol, SYMBOL).replace(parent_kernel, kernel)
               .replace('tokens < 1 || tokens > 131070', 'tokens < 4 || tokens > 131068 || tokens % 4')
               .replace('(tokens + 1) / 2', 'tokens / 4'))
    path = directory / 'q8_head_fourrows.hip'
    generated = source[:start] + wrapper + source[end:]
    if not path.exists():
        path.write_text(generated)
    assert path.read_text() == generated
    lib = build_hip(sources=[path], family='hy4_q8_head_fourrows_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q8_head_fourrows.so')
    fn = getattr(lib, SYMBOL)
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_int64] * 4 + [ct.c_void_p]
    fn.restype = ct.c_int

    def launch(x, weights, out, t, h, k, n, *, runtime):
        runtime.check(fn(x, weights, out, t, h, k, n, 0))

    return launch


def check_fixture(candidate, control_lib):
    rt = get_hip_runtime()
    rng = np.random.default_rng(620)
    results = []
    for t, h, n, k in ((4, 3, 16, 32), (8, 2, 8, 512), (32, 32, 256, 512), (32, 64, 512, 192)):
        raw = make_q8_0_weight(h * n, k).reshape(h, n, -1)
        x = rng.standard_normal((t, h, k), dtype=np.float32)
        out = np.empty((t, h, n), dtype=np.float32)
        with ExitStack() as stack:
            arena = DeviceMemoryArena.create(raw.nbytes + x.nbytes + out.nbytes + 12288, runtime=rt)
            stack.callback(arena.close)
            wp, xp, yp = (arena.allocate(size).ptr for size in (raw.nbytes, x.nbytes, out.nbytes))
            for ptr, a in ((wp, raw), (xp, x)):
                rt.memcpy(ptr, a.ctypes.data, a.nbytes, MemcpyKind.HOST_TO_DEVICE)
            q8.gguf_q8_0_head_pairrows_f32(xp, wp, yp, t, h, k, n, runtime=rt, library=control_lib)
            rt.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            expected = out.copy()
            candidate(xp, wp, yp, t, h, k, n, runtime=rt)
            rt.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            np.testing.assert_array_equal(out.view('u4'), expected.view('u4'))
            dense = dequantize_gguf_data(raw, Q.Q8_0)
            gold = np.einsum('thk,hnk->thn', x, dense, dtype=np.float64)
            np.testing.assert_allclose(out, gold, atol=2e-4, rtol=2e-5)
            results.append(dict(tokens=t, heads=h, n=n, k=k, max_abs=float(np.max(np.abs(out - gold)))))
    return results


def screen(w, name, x, original, candidate):
    ptr, (h, n, k), codec, _ = w._device[name]
    t = len(x)
    assert codec == Q.Q8_0 and t == 32 and x.shape == (t, h, k) and x.dtype == np.float32
    assert x.size <= w._max_input and t * h * n <= w._max_output
    assert w._head_pairs is q8.gguf_q8_0_head_pairrows_f32
    source = np.ascontiguousarray(x)
    control = original(w, name, x)
    assert np.isfinite(control).all()
    outs = {arm: np.empty_like(control) for arm in ARMS}
    calls = dict(pair=lambda: w._head_pairs(w._input, ptr, w._output, t, h, k, n, runtime=w.runtime,
                                           library=w._libraries[codec]),
                 four=lambda: candidate(w._input, ptr, w._output, t, h, k, n, runtime=w.runtime))
    samples = {arm: [] for arm in ARMS}
    for i in range(-2, SAMPLES):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            out = outs[arm]
            start = perf_counter_ns()
            w.runtime.memcpy(w._input, source.ctypes.data, source.nbytes, MemcpyKind.HOST_TO_DEVICE)
            calls[arm]()
            w.runtime.memcpy(out.ctypes.data, w._output, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(out.view('u4'), control.view('u4'))
            if i >= 0:
                samples[arm].append(elapsed)
    return control, dict(shape=source.shape, n=n, operand_sha256=sha256(source.tobytes()).hexdigest(),
                         output_sha256=sha256(control.tobytes()).hexdigest(), samples_ns=samples,
                         speedup=median(samples['pair']) / median(samples['four']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 545]
    assert len(cases) == 2
    candidate = build(args.output.parent)
    original, chunk = Hy4Weights.project_heads, Hy4Session.prefill_chunk
    offset = None
    rows, controls = [], {}
    targets = {f'blk.{layer}.{role}' for layer in LAYERS for role in ROLES}

    def observe_chunk(s, ids, **kw):
        nonlocal offset
        offset = s.position
        try:
            return chunk(s, ids, **kw)
        finally:
            offset = None

    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024)
    try:
        llm.prepare()
        fixture = check_fixture(candidate, llm._get_text_generator().weights._libraries[Q.Q8_0])
        for case in cases:
            seen = set()

            def project(w, name, x):
                if offset not in OFFSETS or name not in targets:
                    return original(w, name, x)
                assert (offset, name) not in seen
                seen.add((offset, name))
                control, row = screen(w, name, x, original, candidate)
                rows.append(dict(case=case['id'], offset=offset, tensor=name, **row))
                print(case['id'], offset, name, round(row['speedup'], 4), flush=True)
                return control

            with (patch.object(Hy4Session, 'prefill_chunk', observe_chunk),
                  patch.object(Hy4Weights, 'project_heads', project)):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(
                    max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(d, name) for d in OFFSETS for name in targets}
            controls[case['id']] = expected
        args.output.write_text(json.dumps(dict(controls=controls, fixtures=fixture, rows=rows), indent=2) + '\n')
    finally:
        llm.close()


if __name__ == '__main__':
    main()
