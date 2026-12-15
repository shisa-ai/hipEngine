"""Replay aligned Q8_0 scale loads on Hy4 attention output projections."""
from unittest.mock import patch

from hipengine.core.build import build_hip
import dense_q8_cols16_screen as harness

KERNEL = 'hy4_q8_aligned_scale_kernel'
SYMBOL = harness.CONTROL + '_aligned_scale'


def source(parent):
    start = parent.index('__device__ inline float q8_0_weight_wave_scale(')
    end = parent.index('\n}\n', start) + 3
    body = parent[start:end]
    anchor = '  const float d = fp16_bytes_to_float(block);'
    assert body.count(anchor) == 1 and SYMBOL not in parent
    body = body.replace(anchor, '''  static_assert(Q8_0_BLOCK_BYTES % 2 == 0, "scale must remain aligned");
  uint16_t bits;
  __builtin_memcpy(&bits, __builtin_assume_aligned(block, 2), sizeof(bits));
  const float d = static_cast<float>(__builtin_bit_cast(half_t, bits));''')
    parent = parent[:start] + body + parent[end:]
    start = parent.index(f'extern "C" int {harness.CONTROL}(')
    end = parent.index('\n}', start) + 2
    entry = parent[start:end].replace(harness.CONTROL, SYMBOL)
    anchor = '  return launch_gguf_k_gemv_coltile_rowbatch_pipelined_out<'
    assert entry.count(anchor) == 1
    entry = entry.replace(anchor, '  if (reinterpret_cast<uintptr_t>(qweight) % 2 != 0)\n'
                          '    return static_cast<int>(hipErrorInvalidValue);\n' + anchor)
    return (parent[:start] + entry + parent[end:]).replace(harness.KERNEL, KERNEL)


def build(directory):
    path = directory / 'hy4_q8_aligned_scale.hip'
    text = source(harness.q8._SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family='hy4_q8_aligned_scale', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q8_aligned_scale.so')
    return harness.bind(lib, SYMBOL)


def main():
    replay = harness.replay

    def measure(*args):
        row = replay(*args)
        samples = row['samples_ns']
        row['samples_ns'] = {'bytes': samples['cols8'], 'aligned': samples['cols16']}
        return row

    with patch.multiple(harness, build=build, replay=measure, ROLES=('attn_output',), __doc__=__doc__):
        harness.main()


if __name__ == '__main__':
    main()
