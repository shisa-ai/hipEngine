"""Replay live Hy4 decode expert operands with aligned Q4_K header loads."""
import argparse
from collections import Counter
from contextlib import closing
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import geometric_mean, median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.build import build_hip
from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from wavecol_header_screen import SOURCE

STEM = 'gguf_q4_k_selected_wavecol'
ENTRY = f'hipengine_{STEM}_gemv_f32_f32_out'
LAYER_IDS = (1, 21, 41)
REPEATS = 12


def aligned_source(parent):
    begin = parent.index(f'__global__ void {STEM}_f32_kernel(')
    end = parent.index('// Each map entry', begin)
    kernel = parent[begin:end]
    helper_start = parent.index('template <int I, bool AlignedHeader>', end)
    helper_end = parent.index('template <bool AlignedHeader, bool ShiftRows', helper_start)
    helper = parent[helper_start:helper_end]
    old = '''    const float d = fp16_bytes_to_float(block);
    const float dm = fp16_bytes_to_float(block + 2);'''
    assert kernel.count(old) == 1
    kernel = kernel.replace(old, '''    uint32_t header[4];
    __builtin_memcpy(header, __builtin_assume_aligned(block, 16), sizeof(header));
    union { uint16_t u16; half_t f16; } d_bits, dm_bits;
    d_bits.u16 = static_cast<uint16_t>(header[0]);
    dm_bits.u16 = static_cast<uint16_t>(header[0] >> 16);
    const float d = static_cast<float>(d_bits.f16);
    const float dm = static_cast<float>(dm_bits.f16);''')
    anchor = '      const int sub = half * 4;'
    loads = [f'      float s{i}, m{i};\n      q4_k_pairrows_scale_min<{i}, true>(scales, header, half, s{i}, m{i});'
             for i in range(4)]
    assert kernel.count(anchor) == 1
    kernel = kernel.replace(anchor, '\n'.join(loads))
    for i in range(4):
        for old, new in (('scale', f's{i}'), ('min', f'm{i}')):
            expr = f'static_cast<float>(gguf_q4_k_{old}(scales, sub + {i}))'
            assert kernel.count(expr) == 1
            kernel = kernel.replace(expr, new)
    source = parent[:begin] + kernel + parent[end:helper_start] + parent[helper_end:]
    # Insert the helper before the declaration's launch bound attribute.
    start = source.rindex('__launch_bounds__(128, 2)', 0, begin)
    source = source[:start] + helper + source[start:]
    begin = source.index(f'extern "C" int {ENTRY}(')
    end = source.index('\nextern "C"', begin + 1)
    launcher = source[begin:end]
    assert launcher.count('!qweight ||') == 1
    launcher = launcher.replace('!qweight ||', '!qweight || reinterpret_cast<uintptr_t>(qweight) % 16 ||')
    source = source[:begin] + launcher + source[end:]
    return source.replace(f'{STEM}_f32_kernel', f'{STEM}_aligned_decode_f32_kernel').replace(ENTRY, ENTRY + '_aligned')


def bind(lib, suffix='', *, aligned=False):
    symbol = f'hipengine_{STEM}_aligned_gemv_f32_f32_out' if aligned else ENTRY
    fn = getattr(lib, symbol + suffix)
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def replay(runtime, kernels, args, n, count):
    control, *candidates = kernels
    assert candidates
    xp, ip, wp, yp, *_ = args
    assert wp % 16 == 0 and xp and ip and yp
    out = np.empty((count, n), np.float32)

    def issue(arm):
        runtime.check(kernels[arm](*args))
        runtime.memcpy(out.ctypes.data, yp, out.nbytes, MemcpyKind.DEVICE_TO_HOST)

    issue(control)
    assert np.isfinite(out).all()
    expected = out.view('u4').copy()
    for candidate in candidates:
        issue(candidate)
        np.testing.assert_array_equal(out.view('u4'), expected)
    samples = {arm: [] for arm in kernels}
    arms = tuple(kernels)
    for i in range(REPEATS):
        for arm in replay_order(arms, i):
            start = perf_counter_ns()
            issue(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(out.view('u4'), expected)
    ratios = {arm: median(samples[control]) / median(samples[arm]) for arm in candidates}
    return dict(samples_ns=samples, output_sha256=sha256(expected.tobytes()).hexdigest(),
                speedup=ratios[candidates[0]] if len(candidates) == 1 else ratios)


def replay_order(arms, repeat):
    shift = (repeat // 2) % len(arms) if len(arms) > 2 else 0
    order = arms[shift:] + arms[:shift]
    return order if repeat % 2 == 0 else order[::-1]


def main(*, build_candidate=None, make_kernels=None):
    assert make_kernels is None or build_candidate is not None
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 129]
    assert len(cases) == 2
    if build_candidate is None:
        generated = args.output.parent / 'q4_k_aligned_decode.hip'
        text = aligned_source(SOURCE.read_text())
        if not generated.exists():
            generated.write_text(text)
        assert generated.read_text() == text
        library = build_hip(sources=[generated], family='hy4_q4_k_aligned_decode_diagnostic',
                            profile='decode', target_arch='gfx1151', output_name='hy4_q4_k_aligned_decode.so')
        candidate = bind(library, '_aligned')
    else:
        candidate = build_candidate(args.output.parent)
    original_step = Hy4Session.step
    original_chain, original_select = Hy4Weights.decode_routed_experts, Hy4Weights._selected_launch
    original_decode_select = getattr(Hy4Weights, '_decode_expert_launch', None)
    rows, controls = [], {}
    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=512, max_active_requests=1)) as llm:
        llm.prepare()
        for case in cases:
            position = None
            seen = Counter()

            def step(s, token, **kw):
                nonlocal position
                position = s.position
                return original_step(s, token, **kw)

            def chain(w, gate, up, down, final, x, ids, weights, limit):
                layer = int(gate.split('.')[1])
                if layer not in LAYER_IDS:
                    return original_chain(w, gate, up, down, final, x, ids, weights, limit)
                assert position in (129, 130) and ids.ndim == 1
                labels = {w._device[name][0]: label for name, label in zip((gate, up, down), ('gate', 'up', 'down'))}
                if make_kernels is not None:
                    kernels = make_kernels(w._libraries[Q.Q4_K], candidate)
                elif build_candidate is None:
                    kernels = {'bytes': bind(w._libraries[Q.Q4_K]), 'aligned': candidate}
                else:
                    kernels = {'vector': bind(w._libraries[Q.Q4_K], aligned=True), 'uniform': candidate}

                def wrap(launch, codec, n):
                    if codec != Q.Q4_K:
                        return launch

                    def issue(xp, ip, wp, yp, xr, count, experts, k, out_cols, *, runtime, library):
                        assert count == ids.size and out_cols == n and wp in labels and k == n == 1536
                        role = labels[wp]
                        assert xr == (count if role == 'down' else 1)
                        seen[position, layer, role] += 1
                        abi = (xp, ip, wp, yp, xr, count, experts, k, n, 128, 0)
                        rows.append(dict(case=case['id'], position=position, layer=layer, role=role,
                                         x_rows=xr, rows=count, n=n, k=k, **replay(runtime, kernels, abi, n, count)))
                        launch(xp, ip, wp, yp, xr, count, experts, k, n, runtime=runtime, library=library)

                    return issue

                if build_candidate is None:
                    def select(owner, codec, n):
                        return wrap(original_select(owner, codec, n), codec, n)

                    hook = patch.object(Hy4Weights, '_selected_launch', select)
                else:
                    def select_decode(owner, codec, n, routes, parent):
                        launch = original_decode_select(owner, codec, n, routes, parent)
                        if codec == Q.Q4_K:
                            assert launch is w._decode_wavecol and launch is not None
                        return wrap(launch, codec, n)

                    hook = patch.object(Hy4Weights, '_decode_expert_launch', select_decode)
                with hook:
                    return original_chain(w, gate, up, down, final, x, ids, weights, limit)

            with patch.object(Hy4Session, 'step', step), patch.object(Hy4Weights, 'decode_routed_experts', chain):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(p, layer, role): 1 for p in (129, 130) for layer in LAYER_IDS for role in ('gate', 'up', 'down')}
            controls[case['id']] = expected
    roles = ('gate', 'up', 'down')
    if isinstance(rows[0]['speedup'], dict):
        summary = {arm: {role: geometric_mean(row['speedup'][arm] for row in rows if row['role'] == role)
                         for role in roles} for arm in rows[0]['speedup']}
    else:
        summary = {role: geometric_mean(row['speedup'] for row in rows if row['role'] == role)
                   for role in roles}
    with args.output.open('x') as f:
        json.dump(dict(rows=rows, controls=controls, summary=summary), f, indent=2, allow_nan=False)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
