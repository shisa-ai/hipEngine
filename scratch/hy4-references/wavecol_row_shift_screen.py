"""Screen a host-computed activation-row shift for paired Hy4 Q4_K prefill."""
import argparse
from functools import partial
from pathlib import Path
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_workgroup_screen as replay


def shift_source(parent):
    # Preserve all other kernels in the compilation unit and the launch ABI.
    name = header.KERNEL
    begin = parent.index(f'__global__ void {name}_kernel(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    kernel = parent[begin:end]
    old = '''  const int lanes = rows / x_rows;
  const float* x1 = x + static_cast<int64_t>(first / lanes) * k;
  const float* x2 = second < 0 ? x1 : x + static_cast<int64_t>(second / lanes) * k;'''
    new = '''  const float* x1 = x + static_cast<int64_t>(first >> row_shift) * k;
  const float* x2 = second < 0 ? x1 : x + static_cast<int64_t>(second >> row_shift) * k;'''
    assert kernel.count(old) == 1 and kernel.count('int x_rows, int rows') == 1
    kernel = kernel.replace(old, new).replace('int x_rows, int rows', 'int row_shift, int rows')
    source = parent[:begin] + kernel + parent[end:]
    begin = source.index(f'extern "C" int hipengine_{name}(')
    end = source.index('\nextern "C"', begin + 1)
    entry = source[begin:end]
    old = '  const dim3 grid(static_cast<unsigned int>((n + 3) / 4), static_cast<unsigned int>(pairs));'
    new = '''  const auto fanout = static_cast<unsigned int>(rows / x_rows);
  if (fanout & (fanout - 1u)) return static_cast<int>(hipErrorInvalidValue);
  const int row_shift = __builtin_ctz(fanout);
''' + old
    assert entry.count(old) == 1 and entry.count('static_cast<int>(x_rows)') == 1
    entry = entry.replace(old, new).replace('static_cast<int>(x_rows)', 'row_shift')
    result = source[:begin] + entry + source[end:]
    assert result.count(name) == 4
    return result.replace(name, name + '_shift')


def build_shift(directory):
    path = directory / 'q4_k_row_shift.hip'
    source = shift_source(header.SOURCE.read_text())
    if path.exists():
        assert path.read_text() == source
    else:
        with path.open('x') as f:
            f.write(source)
    lib = build_hip(sources=[path], family='hy4_q4_k_row_shift_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_row_shift.so')
    return header.bind(lib, '_shift')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model', 'reference', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    fn = build_shift(args.output.resolve().parent)
    # Reuse identical staging, timing, and parity checks from the header screen.
    # Its sample keys `bytes` and `words` denote divide and shift here; both read aligned words.
    with patch.multiple(replay, measure=partial(header.measure, launch_words=fn),
                        THREADS=header.ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
