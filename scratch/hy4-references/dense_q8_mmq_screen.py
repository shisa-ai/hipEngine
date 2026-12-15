"""Screen existing integer Q8_0 matmuls on actual Hy4 prefill operands."""
import argparse
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_mmq_prefill as mmq
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

LAYERS = (1, 21, 41)
OFFSETS = (0, 96)
ROLES = ('attn_q_b', 'attn_output', 'ffn_routed_down', 'ffn_down_shexp')
ARMS = {
    'd4x1': (mmq.gguf_q8_0_mmq128_quantize_f32_d4x1,
             mmq.gguf_q8_0_mmq128_raw_vec4_q8_1_d4x1_guarded_f32_f32_out),
    'd4x2': (mmq.gguf_q8_0_mmq128_quantize_f32_d4x2,
             mmq.gguf_q8_0_mmq128_raw_vec4_q8_1_d4x2_guarded_f32_f32_out),
    'd4x3_tile64': (mmq.gguf_q8_0_mmq128_quantize_f32_d4x3,
                    partial(mmq.gguf_q8_0_mmq128_tile_raw_vec4_q8_1_d4x3_guarded_f32_f32_out,
                            _tile='64x64')),
}


def screen(w, name, x, original, library):
    ptr, shape, codec, _ = w._device[name]
    n, k = shape
    rows = len(x)
    assert codec == Q.Q8_0 and x.shape == (32, k) and x.dtype == np.float32
    assert k % 256 == n % 16 == 0 and x.size <= w._max_input and rows * n <= w._max_output
    rt = w.runtime
    opts = dict(runtime=rt, library=library)
    d4_bytes = mmq.q8_mmq_d4x3_nbytes(rows, k)
    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(d4_bytes + 4 * rows * n + 12288, runtime=rt)
        stack.callback(arena.close)
        d4, count, indices = (arena.allocate(size).ptr for size in (d4_bytes, 4, 4 * rows * n))

        def baseline():
            return original(w, name, x)

        def candidate(pack, launch):
            source = np.ascontiguousarray(x)
            output = np.empty((rows, n), dtype=np.float32)
            rt.memcpy(w._input, source.ctypes.data, source.nbytes, MemcpyKind.HOST_TO_DEVICE)
            pack(w._input, d4, rows, k, **opts)
            rt.memset_async(count, 0, 4, 0)
            launch(d4, ptr, w._output, count, indices, rows * n, 0.0, rows, k, n, **opts)
            mmq.gguf_q8_0_mmq128_sparse_exact_correct_f32(
                w._input, ptr, w._output, count, indices, rows * n, rows, k, n, **opts)
            rt.memcpy(output.ctypes.data, w._output, output.nbytes, MemcpyKind.DEVICE_TO_HOST)
            return output

        calls = {'fp32': baseline, **{name: partial(candidate, *fns) for name, fns in ARMS.items()}}
        reference = baseline()
        assert np.isfinite(reference).all()
        want = reference.astype(np.float64)
        norm = np.linalg.norm(want.ravel())
        errors = {}
        samples = {arm: [] for arm in calls}
        for arm, fn in calls.items():
            got, repeat = fn(), fn()
            assert np.isfinite(got).all()
            np.testing.assert_array_equal(got.view('u4'), repeat.view('u4'))
            error = got.astype(np.float64) - want
            errors[arm] = dict(relative_l2=float(np.linalg.norm(error.ravel()) / max(norm, 1e-20)),
                               max_abs=float(np.abs(error).max()),
                               top1_matches=int(np.count_nonzero(got.argmax(1) == reference.argmax(1))))
        keys = tuple(calls)
        for rep in range(8):
            shift = rep % len(keys)
            order = keys[shift:] + keys[:shift]
            for arm in order if rep < len(keys) else reversed(order):
                t0 = perf_counter_ns()
                calls[arm]()
                samples[arm].append(perf_counter_ns() - t0)
    return reference, dict(matrix=name, shape=shape, rows=rows, operand_sha256=sha256(x.tobytes()).hexdigest(),
                           errors=errors, samples_ns=samples,
                           speedup={a: median(samples['fp32']) / median(samples[a]) for a in ARMS})


def main(*, screen_projection=screen, build_library=mmq.build_gguf_q8_0_mmq_prefill):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 129]
    assert len(cases) == 2
    with hip_target_arch_environment('gfx1151'):
        library = build_library()

    depth = None
    results = []
    control_ids = {}
    original, original_chunk = Hy4Weights.linear, Hy4Session.prefill_chunk
    targets = {f'blk.{layer}.{role}.weight' for layer in LAYERS for role in ROLES}

    def chunk(owner, tokens, **kw):
        nonlocal depth
        depth = owner.position
        try:
            return original_chunk(owner, tokens, **kw)
        finally:
            depth = None

    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=512)
    try:
        llm.prepare()
        for case in cases:
            seen = set()

            def linear(w, name, x, indices=None):
                if depth not in OFFSETS or name not in targets or indices is not None:
                    return original(w, name, x, indices)
                assert (depth, name) not in seen
                seen.add((depth, name))
                control, row = screen_projection(w, name, x, original, library)
                results.append(dict(case=case['id'], depth=depth, **row))
                print(case['id'], depth, name, row['speedup'], flush=True)
                return control

            with patch.object(Hy4Session, 'prefill_chunk', chunk), patch.object(Hy4Weights, 'linear', linear):
                out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(d, name) for d in OFFSETS for name in targets}
            control_ids[case['id']] = expected
        args.output.write_text(json.dumps(dict(control_ids=control_ids, rows=results), indent=2) + '\n')
    finally:
        llm.close()


if __name__ == '__main__':
    main()
