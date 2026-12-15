"""Replay real Hy4 paired-expert projections with fixed K and two unroll factors."""
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch
import sys

import numpy as np

from hipengine.core.build import build_hip
from hipengine.core.runtime import MemcpyKind
import wavecol_header_screen as header
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'unroll2', 'unroll6')


def fixed_source(parent, factor):
    assert factor in (2, 6)
    name = header.KERNEL
    begin = parent.index(f'__global__ void {name}_kernel(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    old = '  const int blocks = k / QK_K;'
    loop = '  for (int b = 0; b < blocks; ++b) {'
    kernel = parent[begin:end]
    assert kernel.count(old) == kernel.count(loop) == 1
    # The launch checks k; the loop still visits blocks in the original order.
    kernel = kernel.replace(old, '  constexpr int blocks = 6;')
    kernel = kernel.replace(loop, f'#pragma unroll {factor}\n{loop}')
    source = parent[:begin] + kernel + parent[end:]
    begin = source.index(f'extern "C" int hipengine_{name}(')
    end = source.index('\nextern "C"', begin + 1)
    entry = source[begin:end]
    old = 'k <= 0 || k > INT32_MAX || k % QK_K'
    assert entry.count(old) == 1
    entry = entry.replace(old, 'k != 6 * QK_K')
    return (source[:begin] + entry + source[end:]).replace(name, f'{name}_unroll{factor}')


def build(directory, factor):
    path = directory / f'q4_k_pairrows_unroll{factor}.hip'
    text = fixed_source(header.SOURCE.read_text(), factor)
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family=f'hy4_q4_k_unroll{factor}_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name=f'hy4_q4_k_unroll{factor}.so')
    return header.bind(lib, f'_unroll{factor}')


def measure(w, names, x, ids, candidates, *, bind_control=header.bind):
    mats = [w._device[name] for name in names]
    _, (experts, n, k), codec, _ = mats[0]
    assert k == 1536 and all(m[1:3] == mats[0][1:3] and m[0] % 16 == 0 for m in mats)
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, x_rows = w._selected_geometry(names[0], mats[0][1], x, ids)
    assert rows == ids.size and x.size <= w._max_input
    outputs = {arm: np.empty((len(names), rows, n), dtype=np.float32) for arm in ARMS}
    assert outputs['dynamic'].size <= w._max_output
    rt = w.runtime
    kernels = {'dynamic': bind_control(w._libraries[codec]), **candidates}

    def run(arm):
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch, opts = w._stage_expert_routes(codec, n, ids)
        pairs = opts['pair_count']
        assert launch is w._pair_rows and 0 < pairs < rows
        y = outputs[arm]
        for i, (ptr, _, _, _) in enumerate(mats):
            status = kernels[arm](w._input, w._indices, ptr, w._output + i * y[0].nbytes,
                                  x_rows, rows, experts, k, n, pairs, 0)
            if status:
                rt.check(status)
        rt.memcpy(y.ctypes.data, w._output, y.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return pairs

    pairs = run('dynamic')
    assert np.isfinite(outputs['dynamic']).all()
    expected = outputs['dynamic'].copy().view('u4')
    for arm in ARMS[1:]:
        assert run(arm) == pairs
        np.testing.assert_array_equal(outputs[arm].view('u4'), expected)
    samples = {arm: [] for arm in ARMS}
    for i in range(replay.REPEATS):
        shift = (i // 2) % len(ARMS)
        order = ARMS[shift:] + ARMS[:shift]
        for arm in order if i % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            count = run(arm)
            samples[arm].append(perf_counter_ns() - start)
            assert count == pairs
            np.testing.assert_array_equal(outputs[arm].view('u4'), expected)
    return dict(rows=rows, x_rows=x_rows, pairs=pairs, n=n, k=k, exact=True,
                output_sha256=sha256(expected.tobytes()).hexdigest(), samples_ns=samples,
                speedup={arm: median(samples['dynamic']) / median(samples[arm]) for arm in ARMS[1:]})


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    directory = Path(sys.argv[-1]).resolve().parent
    candidates = {f'unroll{factor}': build(directory, factor) for factor in (2, 6)}
    with patch.multiple(replay, measure=partial(measure, candidates=candidates),
                        THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
