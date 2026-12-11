"""Replay paired Hy4 Q4_K projections with checked 32-bit offsets."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'offset32')


def narrow_source(parent):
    name = header.KERNEL
    begin = parent.index(f'__global__ void {name}_kernel(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    body = parent[begin:end]
    offsets = ('row1', 'row2', 'expert', 'b', 'first', 'second')
    for var in offsets:
        expr = f'static_cast<int64_t>({var})'
        assert body.count(expr) == 1, var
        body = body.replace(expr, var)
    source = parent[:begin] + body + parent[end:]
    begin = source.index(f'extern "C" int hipengine_{name}(')
    end = source.index('\nextern "C"', begin + 1)
    launcher = source[begin:end]
    anchor = '  const auto kernel = shift_rows'
    # The original validation already bounds every scalar and the weight
    # product. Check each narrowed range while all operands are still int64.
    guard = '''  if (!shift_rows || k != 6 * QK_K ||
      x_rows * k > INT32_MAX || rows * n > INT32_MAX ||
      experts * n > INT32_MAX / (6 * Q4_K_BLOCK_BYTES)) {
    return static_cast<int>(hipErrorInvalidValue);
  }
'''
    assert launcher.count(anchor) == 1
    source = source[:begin] + launcher.replace(anchor, guard + anchor) + source[end:]
    return source.replace(name, name + '_offset32')


def build(directory):
    path = directory / 'q4_k_pairrows_offset32.hip'
    text = narrow_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family='hy4_q4_k_offset32_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_offset32.so')
    return header.bind(lib, '_offset32')


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    # Reuse the current kernel control, identical staging and bitwise replay.
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
            replay, measure=partial(operators.measure, candidates={'offset32': candidate}),
            THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
