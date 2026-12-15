"""Compare shuffle and DPP reductions in the scalar-header Hy4 paired projection."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'dpp')
CONTROL = 'hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_f32'
CANDIDATE = CONTROL + '_dpp'


def dpp_source(parent):
    # The lane-zero 16/8/4/2/1 tree matches warp_reduce_sum. Use the same
    # half-wave exchange and row shifts as gguf_k_gemv.hip's H7C reduction.
    helper = '''template <int Shift>
__device__ inline float q4_pairrows_dpp_shift(float value) {
  const int bits = __builtin_bit_cast(int, value);
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(bits, 0x100 + Shift, 0xF, 0xF, true));
}

template <bool UniformHeader>
__device__ inline float q4_pairrows_reduce(float value) {
#if defined(__gfx1151__)
  if constexpr (UniformHeader) {
    if (warpSize == 32) {
      const auto bits = __builtin_bit_cast(uint32_t, value);
      value += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
          bits, bits, 0x76543210U, 0xFEDCBA98U, false, false));
      value += q4_pairrows_dpp_shift<8>(value);
      value += q4_pairrows_dpp_shift<4>(value);
      value += q4_pairrows_dpp_shift<2>(value);
      float result;
      asm volatile(
          "v_add_f32_dpp %0, %1, %1 row_shl:1 row_mask:0xf bank_mask:0xf bound_ctrl:1"
          : "=v"(result) : "v"(value));
      return result;
    }
  }
#endif
  return warp_reduce_sum(value);
}

'''
    begin = parent.index('// Each map entry')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    body = parent[begin:end]
    assert body.count('warp_reduce_sum(') == 8 and parent.count(CONTROL + '(') == 1
    result = parent[:begin] + helper + body.replace('warp_reduce_sum(', 'q4_pairrows_reduce<UniformHeader>(') + parent[end:]
    return result.replace(header.KERNEL + '_kernel', header.KERNEL + '_dpp_kernel').replace(CONTROL, CANDIDATE)


def bind(library, symbol=CONTROL):
    # Reuse the paired launch ABI from the earlier replay.
    fn = getattr(library, symbol)
    reference = header.bind(library)
    fn.argtypes, fn.restype = reference.argtypes, reference.restype
    return fn


def build(directory):
    path = directory / 'q4_k_pairrows_dpp.hip'
    source = dpp_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    lib = build_hip(sources=[path], family='hy4_q4_k_pairrows_dpp_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_pairrows_dpp.so')
    return bind(lib, CANDIDATE)


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
            replay, measure=partial(operators.measure, candidates={'dpp': candidate}, bind_control=bind),
            THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
