"""Compare byte and aligned word Q4_K block headers on captured Hy4 routes."""
import ctypes
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
import wavecol_workgroup_screen as replay

SOURCE = Path(__file__).resolve().parents[2] / 'hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_gemv.hip'
KERNEL = 'gguf_q4_k_selected_wavecol_pairrows_f32'
ARMS = ('bytes', 'words')


def word_source(parent):
    begin = parent.index(f'__global__ void {KERNEL}_kernel(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    kernel = parent[begin:end]
    old = ('    const float d = fp16_bytes_to_float(block), dm = fp16_bytes_to_float(block + 2);\n'
           '    const uint8_t* scales = block + 4;')
    assert kernel.count(old) == 1
    # Raw Q4_K blocks are 144 bytes, and the replay requires a 16-byte-aligned base.
    kernel = kernel.replace(old, '''    uint32_t header[4];
    __builtin_memcpy(header, __builtin_assume_aligned(block, 16), sizeof(header));
    union { uint16_t u16; half_t f16; } d_bits, dm_bits;
    d_bits.u16 = static_cast<uint16_t>(header[0]);
    dm_bits.u16 = static_cast<uint16_t>(header[0] >> 16);
    const float d = static_cast<float>(d_bits.f16), dm = static_cast<float>(dm_bits.f16);''')
    for i in range(4):
        scale, minimum = (f'gguf_q4_k_scale(scales, sub + {i})', f'gguf_q4_k_min(scales, sub + {i})')
        assert kernel.count(scale) == kernel.count(minimum) == 1
        kernel = kernel.replace(scale, f'scale{i}').replace(minimum, f'min{i}')
    half = '      const int sub = half * 4;'
    assert kernel.count(half) == 1
    fields = []
    for i in range(4):
        fields.extend((f'      const uint32_t s{i} = header[1] >> {8*i};',
                       f'      const uint32_t m{i} = header[2] >> {8*i};',
                       f'      const uint32_t sm{i} = header[3] >> {8*i};',
                       f'      const uint32_t scale{i} = half ? (sm{i} & 15u) | ((s{i} >> 2) & 48u) : s{i} & 63u;',
                       f'      const uint32_t min{i} = half ? ((sm{i} >> 4) & 15u) | ((m{i} >> 2) & 48u) : m{i} & 63u;'))
    variant = parent[:begin] + kernel.replace(half, '\n'.join(fields)) + parent[end:]
    assert variant.count(KERNEL) == 3
    return variant.replace(KERNEL, KERNEL + '_words')


def bind(lib, suffix=''):
    fn = getattr(lib, f'hipengine_{KERNEL}{suffix}')
    fn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 6 + [ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def build_words(directory):
    path = directory / 'q4_k_words.hip'
    text = word_source(SOURCE.read_text())
    if path.exists():
        assert path.read_text() == text, path
    else:
        path.write_text(text)
    lib = build_hip(sources=[path], family='hy4_q4_k_words_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_words.so')
    return bind(lib, '_words')


def measure(w, names, x, ids, launch_words):
    mats = [w._device[name] for name in names]
    _, (experts, n, k), codec, _ = mats[0]
    assert codec == Q.Q4_K and all(m[1:3] == mats[0][1:3] and m[0] % 16 == 0 for m in mats)
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, x_rows = w._selected_geometry(names[0], mats[0][1], x, ids)
    assert rows == ids.size and x.size <= w._max_input
    outputs = {arm: np.empty((len(names), rows, n), dtype=np.float32) for arm in ARMS}
    assert outputs['bytes'].size <= w._max_output
    rt = w.runtime
    kernels = {'bytes': bind(w._libraries[codec]), 'words': launch_words}

    def run(arm):
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch, opts = w._stage_expert_routes(codec, n, ids)
        pairs = opts['pair_count']
        assert launch is w._pair_rows and 0 < pairs < rows
        y = outputs[arm]
        for i, (ptr, _, _, _) in enumerate(mats):
            args = (w._input, w._indices, ptr, w._output + i * y[0].nbytes,
                    x_rows, rows, experts, k, n)
            status = kernels[arm](*args, pairs, 0)
            if status:
                rt.check(status)
        rt.memcpy(y.ctypes.data, w._output, y.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return pairs

    pairs = run('bytes')
    assert np.isfinite(outputs['bytes']).all()
    expected = outputs['bytes'].copy().view('u4')
    assert run('words') == pairs
    np.testing.assert_array_equal(outputs['words'].view('u4'), expected)
    samples = {arm: [] for arm in ARMS}
    for i in range(replay.REPEATS):
        for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
            start = perf_counter_ns()
            count = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            assert count == pairs
            np.testing.assert_array_equal(outputs[arm].view('u4'), expected)
    return dict(rows=rows, x_rows=x_rows, pairs=pairs, n=n, k=k, exact=True,
                output_sha256=sha256(expected.tobytes()).hexdigest(), samples_ns=samples,
                speedup={'words': median(samples['bytes']) / median(samples['words'])})


if __name__ == '__main__':
    # Both arms run their own projection in the same process; only stock outputs feed generation.
    from functools import partial

    if len(sys.argv) != 4:
        replay.main()
    else:
        fn = build_words(Path(sys.argv[-1]).resolve().parent)
        with patch.multiple(replay, measure=partial(measure, launch_words=fn), THREADS=ARMS, __doc__=__doc__):
            replay.main()
