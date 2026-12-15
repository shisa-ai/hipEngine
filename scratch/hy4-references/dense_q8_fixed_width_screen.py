"""Replay compile-time Q8_0 input widths on Hy4 attention output projections."""
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import dense_q8_cols16_screen as harness

KERNEL = 'hy4_q8_fixed_width_kernel'
SYMBOL = harness.CONTROL + '_fixed_width'
DECL = 'bool FULL_ROWS = false>'


def source(parent):
    kernel = parent.index('__global__ void ' + harness.KERNEL + '(')
    start = parent.rindex('template <', 0, kernel)
    end = parent.index('\n}\n', kernel) + 3
    device = parent[start:end]
    assert device.count(DECL) == 1
    device = device.replace(DECL, 'bool FULL_ROWS = false, int FixedK = 0>')
    device = device.replace('int in_features,', 'int runtime_k,', 1).replace(
        '  const int tid = threadIdx.x;',
        '  const int tid = threadIdx.x;\n  const int in_features = FixedK ? FixedK : runtime_k;', 1)
    device = device.replace('const int stride = static_cast<int>(blockDim.x);',
                            'const int stride = FixedK ? 128 : static_cast<int>(blockDim.x);', 1)
    parent = parent[:start] + device + parent[end:]

    launch = 'launch_gguf_k_gemv_coltile_rowbatch_pipelined_out'
    start = parent.rindex('template <', 0, parent.index('int ' + launch + '('))
    end = parent.index('\n}\n', start) + 3
    host = parent[start:end]
    assert host.count(DECL) == 1 and host.count('FULL_ROWS><<<') == 1
    host = host.replace(DECL, 'bool FULL_ROWS = false, int FixedK = 0>')
    host = host.replace('FULL_ROWS><<<', 'FULL_ROWS, FixedK><<<')
    parent = parent[:start] + host + parent[end:]

    start = parent.index(f'extern "C" int {harness.CONTROL}(')
    end = parent.index('\n}', start) + 2
    entry = parent[start:end].split('  return ', 1)[0].replace(harness.CONTROL, SYMBOL)
    entry += f'''  if (out_features != 3072) return static_cast<int>(hipErrorInvalidValue);
  if (in_features == 8192) {{
    return {launch}<float, float, 8, 8, 4, true, true, int, true, 8192>(
        x, qweight, out, rows, in_features, out_features, threads, stream);
  }}
  if (in_features == 16384) {{
    return {launch}<float, float, 8, 8, 4, true, true, int, true, 16384>(
        x, qweight, out, rows, in_features, out_features, threads, stream);
  }}
  return static_cast<int>(hipErrorInvalidValue);
}}'''
    return (parent[:start] + entry + parent[end:]).replace(harness.KERNEL, KERNEL)


def build(directory):
    path = directory / 'hy4_q8_fixed_width.hip'
    text = source(harness.q8._SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family='hy4_q8_fixed_width', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q8_fixed_width.so')
    return harness.bind(lib, SYMBOL)


def main():
    # Keep the paired timing and parity checks identical to the tile replay.
    replay = harness.replay

    def measure(*args):
        row = replay(*args)
        samples = row['samples_ns']
        row['samples_ns'] = {'runtime': samples['cols8'], 'fixed': samples['cols16']}
        return row

    with patch.multiple(harness, build=build, replay=measure, ROLES=('attn_output',), __doc__=__doc__):
        harness.main()


if __name__ == '__main__':
    main()
