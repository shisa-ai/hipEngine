"""Replay wider Q8_0 column tiles on Hy4 attention gate and output inputs."""
import argparse
from contextlib import closing
import ctypes
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine import LLM, SamplingParams
from hipengine.core.build import build_hip
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights

ARMS = ('cols8', 'cols16')
LAYERS = (1, 2, 20, 41)
OFFSETS = (0, 480)
ROLES = ('attn_gate', 'attn_output')
REPEATS = 12
CONTROL = 'hipengine_gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out'
CANDIDATE = CONTROL.replace('coltile8_', 'coltile16_')
KERNEL = 'gguf_k_prefill_out_coltile_rowbatch_pipelined_kernel'


def source(parent):
    start = parent.index(f'extern "C" int {CONTROL}(')
    end = parent.index('\n}', start) + 2
    old = parent[start:end]
    geometry = 'float, float, 8, 8, 4, true, true, int, true>'
    assert old.count(geometry) == 1 and CANDIDATE not in parent
    return (parent[:start] + old.replace(CONTROL, CANDIDATE).replace(geometry, geometry.replace('8, 8', '8, 16'))
            + parent[end:]).replace(KERNEL, 'hy4_q8_cols16_kernel')


def build(directory):
    path = directory / 'hy4_q8_cols16.hip'
    text = source(q8._SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    library = build_hip(sources=[path], family='hy4_q8_cols16', profile='decode',
                        target_arch='gfx1151', output_name='hy4_q8_cols16.so')
    return bind(library, CANDIDATE)


def bind(library, symbol):
    fn = getattr(library, symbol)
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 4 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def digest(a):
    return sha256(a.tobytes()).hexdigest()


def replay(rt, baseline, candidate, x, weight, scratch, rows, k, n):
    assert q8.q8_0_coltile_checked_int32_admissible(rows, k, n, 16, 4)
    y = np.empty((rows, n), dtype=np.float32)

    def run(arm):
        launch = baseline if arm == 'cols8' else candidate
        rt.check(launch(x, weight, scratch, rows, k, n, 128, 0))
        rt.memcpy(y.ctypes.data, scratch, y.nbytes, MemcpyKind.DEVICE_TO_HOST)

    x_host = np.empty((rows, k), dtype=np.float32)
    rt.memcpy(x_host.ctypes.data, x, x_host.nbytes, MemcpyKind.DEVICE_TO_HOST)
    run('cols8')
    assert np.isfinite(y).all()
    expected = y.copy()
    samples = {arm: [] for arm in ARMS}
    for i in range(REPEATS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            run(arm)
            samples[arm].append(perf_counter_ns() - start)
            np.testing.assert_array_equal(y.view('u4'), expected.view('u4'))
    return dict(input_sha256=digest(x_host), output_sha256=digest(expected), rows=rows, k=k, n=n,
                samples_ns=samples, speedup=median(samples['cols8']) / median(samples['cols16']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_bytes())
    assert args.model.resolve() == Path(reference['model_shards'][0]['path']).resolve()
    cases = [case for case in reference['cases'] if len(case['tokens']) == 545]
    assert len(cases) == 2
    candidate = build(args.output.resolve().parent)
    original_dense, original_attention = Hy4Weights._dense_launch, Hy4Session._attention_chunk
    rows, controls = [], {}
    active = None

    def attention(session, layer, x):
        nonlocal active
        assert active is None
        if layer in LAYERS and session.position in OFFSETS:
            active = (layer, session.position)
        try:
            return original_attention(session, layer, x)
        finally:
            active = None

    def dense(w, codec, batch, k, n):
        baseline = original_dense(w, codec, batch, k, n)
        if active is None or codec != Q.Q8_0 or batch != 32:
            return baseline

        def marked(x, weight, out, *shape, **opts):
            target = targets.get(weight)
            if target is not None:
                layer, role = target
                assert layer == active[0] and shape == (batch, k, n)
                assert baseline is q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out
                assert batch * n * 4 <= scratch.nbytes
                key = (layer, active[1], role)
                assert key not in seen
                seen.add(key)
                assert opts['library'] is w._libraries[codec] and opts.get('stream', 0) == 0
                stats = replay(w.runtime, control, candidate, x, weight, scratch.ptr, batch, k, n)
                rows.append(dict(case=case['id'], layer=layer, offset=active[1], role=role, **stats))
            return baseline(x, weight, out, *shape, **opts)

        return marked

    with closing(LLM(args.model, backend='hip_gfx1151', max_sequence_length=1024, max_active_requests=1)) as llm:
        llm.prepare()
        w = llm._get_text_generator().weights
        control = bind(w._libraries[Q.Q8_0], CONTROL)
        targets = {w._device[f'blk.{layer}.{role}.weight'][0]: (layer, role)
                   for layer in LAYERS for role in ROLES}
        with closing(DeviceMemoryArena.create(32 * 16384 * 4 + 4096, runtime=w.runtime)) as arena:
            scratch = arena.allocate(32 * 16384 * 4)
            for case in cases:
                seen = set()
                with patch.object(Hy4Weights, '_dense_launch', dense), patch.object(Hy4Session, '_attention_chunk', attention):
                    out, = llm.generate_detailed(case['tokens'], SamplingParams(max_tokens=3, temperature=0, ignore_eos=True))
                expected, = {tuple(row['output_ids'][:3]) for row in reference['rows'] if row['case'] == case['id']}
                assert out.generated_token_ids == expected and out.finish_details.sampler_mode == 'greedy_fast'
                assert seen == {(layer, offset, role) for layer in LAYERS for offset in OFFSETS for role in ROLES}
                controls[case['id']] = expected
                print(case['id'], len(seen), 'bit-exact', flush=True)
    args.output.write_text(json.dumps(dict(rows=rows, controls=controls), indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
