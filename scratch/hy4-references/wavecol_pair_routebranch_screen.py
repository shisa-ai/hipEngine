"""Replay paired Hy4 Q4_K projections with one workgroup-uniform route branch."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
from wavecol_pair_dpp_screen import bind
import wavecol_header_screen as header
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'routebranch')
STEM = header.KERNEL
CONTROL = 'hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32'
SYMBOL = CONTROL + '_routebranch'


def branch_source(parent):
    # Specialize the existing body, not the math inside either reduction.
    # The fallback instantiations keep their original loop and branch.
    begin = parent.index('template <bool AlignedHeader, bool ShiftRows, int FixedBlocks = 0')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    kernel = parent[begin:end]
    cut = kernel.index('  const int row1 = ')
    inner = kernel[cut:kernel.rindex('}')]
    assert inner.count('if (second >= 0)') == 2
    inner = inner.replace('if (second >= 0)', 'if constexpr (HasSecond)')
    inner = inner.replace('const int row2 = second < 0 ? row1 :', 'const int row2 = !HasSecond ? row1 :')
    helper = '''template <bool HasSecond, bool AlignedHeader, bool ShiftRows, int FixedBlocks,
          bool UniformHeader, bool Dpp, bool HoistHeader>
__device__ __forceinline__ void hy4_q4_pairrows_route_body(
    const float* __restrict__ x, const uint8_t* __restrict__ qweight,
    float* __restrict__ out, int row_index_arg, int k, int n,
    int lane, int col, int expert, int first, int second) {
''' + inner + '}\n\n'
    args = 'x, qweight, out, row_index_arg, k, n, lane, col, expert, first, second'
    flags = 'AlignedHeader, ShiftRows, FixedBlocks, UniformHeader, Dpp, HoistHeader'
    branch = f'''  if constexpr (AlignedHeader && ShiftRows && FixedBlocks == 6 && UniformHeader && Dpp && HoistHeader) {{
    if (second >= 0) {{
      hy4_q4_pairrows_route_body<true, {flags}>({args});
    }} else {{
      hy4_q4_pairrows_route_body<false, {flags}>({args});
    }}
    return;
  }}
'''
    result = parent[:begin] + helper + kernel[:cut] + branch + kernel[cut:] + parent[end:]
    assert result.count(CONTROL + '(') == 1
    return result.replace(STEM + '_kernel', STEM + '_routebranch_kernel').replace(CONTROL, SYMBOL)


def build(directory):
    path = directory / 'q4_k_pairrows_routebranch.hip'
    source = branch_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    lib = build_hip(sources=[path], family='hy4_q4_k_pairrows_routebranch_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_pairrows_routebranch.so')
    return bind(lib, SYMBOL)


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    measure = partial(operators.measure, candidates={'routebranch': candidate},
                      bind_control=partial(bind, symbol=CONTROL))
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(replay, measure=measure, THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
