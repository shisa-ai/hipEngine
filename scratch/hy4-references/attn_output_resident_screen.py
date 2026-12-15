"""Replay the Hy4 value head, attention gate, and output projection on gfx1151."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.hip import HipRuntime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import build_mtp_nextn, mtp_mul_f32
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights

LAYERS = (1, 20, 41)
OFFSETS = (0, 96, 480, 512)
ARMS = ('host', 'resident')
REPEATS = 12


def digest(array):
    return sha256(array.tobytes()).hexdigest()


def screen(w, head_name, output_name, v, gate, expected, library, heads, linear):
    weight, (h, value, rank), codec, _ = w._device[head_name]
    out_weight, (n, k), out_codec, _ = w._device[output_name]
    t = len(v)
    assert codec == out_codec == Q.Q8_0 and k == h * value
    assert t == 32 and v.shape == (t, h, rank) and gate.shape == (t, k)
    assert v.dtype == gate.dtype == expected.dtype == np.float32
    assert expected.shape == (t, n) and np.isfinite(expected).all()
    assert v.size <= w._max_input and t * k <= min(w._max_input, w._max_output)
    assert t * n <= w._max_output and w._head_fourrows is not None
    rt = w.runtime
    opts = dict(runtime=rt, library=w._libraries[codec])
    out_launch = w._dense_launch(out_codec, t, k, n)
    h2d, d2h = MemcpyKind.HOST_TO_DEVICE, MemcpyKind.DEVICE_TO_HOST
    source_hash, gate_hash = digest(v), digest(gate)

    def host():
        values = heads(w, head_name, v).reshape(t, k)
        return linear(w, output_name, values * runner.sigmoid(gate))

    with ExitStack() as stack:
        arena = DeviceMemoryArena.create(gate.nbytes, runtime=rt)
        stack.callback(arena.close)
        factor_ptr = arena.allocate(gate.nbytes).ptr

        def resident():
            x = np.ascontiguousarray(v)
            factor = np.ascontiguousarray(runner.sigmoid(gate))
            y = np.empty((t, n), dtype=np.float32)
            rt.memcpy(w._input, x.ctypes.data, x.nbytes, h2d)
            rt.memcpy(factor_ptr, factor.ctypes.data, factor.nbytes, h2d)
            w._head_fourrows(w._input, weight, w._output, t, h, rank, value, **opts)
            # Multiply into the now-dead input scratch; all three pointers are distinct.
            mtp_mul_f32(w._output, factor_ptr, w._input, t * k, runtime=rt, library=library)
            out_launch(w._input, out_weight, w._output, t, k, n, **opts)
            rt.memcpy(y.ctypes.data, w._output, y.nbytes, d2h)
            return y

        calls = dict(host=host, resident=resident)
        copy_plan = {arm: [] for arm in ARMS}
        memcpy = HipRuntime.memcpy
        for arm, run in calls.items():
            def observe(runtime, dst, src, size, kind):
                assert runtime is rt
                copy_plan[arm].append((MemcpyKind(kind).name, size))
                return memcpy(runtime, dst, src, size, kind)

            with patch.object(HipRuntime, 'memcpy', observe):
                np.testing.assert_array_equal(run().view('u4'), expected.view('u4'))
        assert copy_plan['host'] == [(h2d.name, v.nbytes), (d2h.name, gate.nbytes),
                                     (h2d.name, gate.nbytes), (d2h.name, expected.nbytes)]
        assert copy_plan['resident'] == [(h2d.name, v.nbytes), (h2d.name, gate.nbytes),
                                         (d2h.name, expected.nbytes)]
        samples = {arm: [] for arm in ARMS}
        for rep in range(-2, REPEATS):
            for arm in ARMS if rep % 2 == 0 else ARMS[::-1]:
                start = perf_counter_ns()
                got = calls[arm]()
                elapsed = perf_counter_ns() - start
                np.testing.assert_array_equal(got.view('u4'), expected.view('u4'))
                if rep >= 0:
                    samples[arm].append(elapsed)
    assert (digest(v), digest(gate)) == (source_hash, gate_hash)
    return dict(shape=v.shape, gate_shape=gate.shape, output_shape=expected.shape,
                operand_sha256=source_hash, gate_sha256=gate_hash, output_sha256=digest(expected),
                copies=copy_plan, samples_ns=samples, speedup=median(samples['host']) / median(samples['resident']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'reference', 'output'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    ref = json.loads(args.reference.read_bytes())
    cases = [c for c in ref['cases'] if len(c['tokens']) == 545]
    assert len(cases) == 2
    with hip_target_arch_environment('gfx1151'):
        library = build_mtp_nextn()
    original = runner.Hy4Session._attention_chunk
    heads, linear, group = Hy4Weights.project_heads, Hy4Weights.linear, Hy4Weights.dense_group
    llm = LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)
    rows, controls = [], {}
    try:
        llm.prepare()
        for case in cases:
            seen = set()

            def attend(session, layer, x):
                offset = session.position
                if layer not in LAYERS or offset not in OFFSETS:
                    return original(session, layer, x)
                assert len(x) == 32 and (offset, layer) not in seen
                seen.add((offset, layer))
                prefix = f'blk.{layer}.'
                head_name, output_name = prefix + 'attn_v_b.weight', prefix + 'attn_output.weight'
                captured = {}

                def observe_heads(w, name, v):
                    if name == head_name:
                        assert 'v' not in captured
                        captured['v'] = v
                    return heads(w, name, v)

                def observe_group(w, names, x):
                    result = group(w, names, x)
                    if names[-1] == prefix + 'attn_gate.weight':
                        assert 'gate' not in captured
                        captured['gate'] = result[-1]
                    return result

                def observe_linear(w, name, x, indices=None):
                    result = linear(w, name, x, indices)
                    if name == output_name:
                        assert indices is None and 'expected' not in captured
                        captured['expected'] = result
                    return result

                with (patch.object(Hy4Weights, 'project_heads', observe_heads),
                      patch.object(Hy4Weights, 'dense_group', observe_group),
                      patch.object(Hy4Weights, 'linear', observe_linear)):
                    control = original(session, layer, x)
                row = screen(session.weights, head_name, output_name, library=library, heads=heads, linear=linear,
                             **captured)
                rows.append(dict(case=case['id'], offset=offset, layer=layer, **row))
                print(case['id'], offset, layer, round(row['speedup'], 4), flush=True)
                return control

            with patch.object(runner.Hy4Session, '_attention_chunk', attend):
                result, = llm.generate_detailed(case['tokens'], SamplingParams(
                    max_tokens=3, temperature=0, ignore_eos=True))
            expected, = {tuple(r['output_ids'][:3]) for r in ref['rows'] if r['case'] == case['id']}
            assert result.generated_token_ids == expected and result.finish_details.sampler_mode == 'greedy_fast'
            assert seen == {(offset, layer) for offset in OFFSETS for layer in LAYERS}
            controls[case['id']] = expected
        args.output.write_text(json.dumps(dict(rows=rows, controls=controls), indent=2, allow_nan=False) + '\n')
    finally:
        llm.close()


if __name__ == '__main__':
    main()
