"""Replay paired Q4_K projections with wave-uniform header addresses."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'uniform')


def uniform_source(parent):
    name = header.KERNEL
    begin = parent.index(f'__global__ void {name}_kernel(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    body = parent[begin:end]
    old = '      __builtin_memcpy(header, __builtin_assume_aligned(block, 16), sizeof(header));'
    new = '''      // Each wave32 computes a single output column, so all active lanes
      // in the wave address the same header. Quant bytes remain lane-local.
      const uintptr_t address = reinterpret_cast<uintptr_t>(block);
      const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address));
      const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32));
      const auto* uniform = reinterpret_cast<const uint8_t*>((static_cast<uintptr_t>(hi) << 32) | lo);
      __builtin_memcpy(header, __builtin_assume_aligned(uniform, 16), sizeof(header));'''
    assert body.count(old) == 1
    source = parent[:begin] + body.replace(old, new) + parent[end:]
    # This diagnostic assumes wave32 and aligned Q4_K blocks.
    return source.replace(name, name + '_uniform')


def build(directory):
    path = directory / 'q4_k_pairrows_uniform.hip'
    text = uniform_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family='hy4_q4_k_pairrows_uniform_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_pairrows_uniform.so')
    return header.bind(lib, '_uniform')


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
            replay, measure=partial(operators.measure, candidates={'uniform': candidate}),
            THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
