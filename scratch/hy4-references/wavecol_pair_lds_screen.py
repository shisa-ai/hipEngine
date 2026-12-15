"""Compare cooperative activation staging with the registered Hy4 paired projection."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_pair_dpp_screen as dpp
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'lds')
CONTROL = 'hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32'


def lds_source(parent):
    kernel = header.KERNEL + '_kernel'
    begin = parent.index(f'__global__ void {kernel}(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    body = parent[begin:end]
    early = '  if (col >= n) return;'
    stage = '  const int blocks = FixedBlocks ? FixedBlocks : k / QK_K;'
    assert body.count(early) == body.count(stage) == 1
    body = body.replace(early, '''  constexpr bool StageActivations = FixedBlocks == 6 && HoistHeader && Dpp;
  if constexpr (!StageActivations) {
    if (col >= n) return;
  }''')
    # The route validation is uniform across the workgroup. Waves outside
    # the final partial column tile still participate in staging and the barrier.
    body = body.replace(stage, '''  __shared__ float staged[2][StageActivations ? 6 * QK_K : 1];
  if constexpr (StageActivations) {
    for (int i = threadIdx.x; i < 6 * QK_K; i += 128) staged[0][i] = x1[i];
    if (second >= 0) {
      for (int i = threadIdx.x; i < 6 * QK_K; i += 128) staged[1][i] = x2[i];
    }
    __syncthreads();
    if (col >= n) return;
  }
''' + stage)
    for row, acc in enumerate(('a', 'b')):
        for j, index in enumerate(('i', 'i + 32', 'i + 64', 'i + 96')):
            old = f'{acc}{j} += x{row + 1}[{index}] * w{j};'
            new = f'{acc}{j} += (StageActivations ? staged[{row}][{index}] : x{row + 1}[{index}]) * w{j};'
            assert body.count(old) == 1
            body = body.replace(old, new)
    result = parent[:begin] + body + parent[end:]
    assert result.count(CONTROL + '(') == 1
    return result.replace(kernel, header.KERNEL + '_lds_kernel').replace(CONTROL, CONTROL + '_lds')


def build(directory):
    path = directory / 'q4_k_pairrows_lds.hip'
    source = lds_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    lib = build_hip(sources=[path], family='hy4_q4_k_pairrows_lds_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_pairrows_lds.so')
    return dpp.bind(lib, CONTROL + '_lds')


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    bind_control = partial(dpp.bind, symbol=CONTROL)
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
            replay, measure=partial(operators.measure, candidates={'lds': candidate}, bind_control=bind_control),
            THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
