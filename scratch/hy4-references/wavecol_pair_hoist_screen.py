"""Replay scalar header base hoisting in the paired lane-shift projection."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
import wavecol_pair_dpp_screen as dpp
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'hoist')
CONTROL = 'hipengine_gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32'


def hoist_source(parent):
    kernel = header.KERNEL + '_kernel'
    begin = parent.index(f'__global__ void {kernel}(')
    end = parent.index('\ntemplate <typename scalar_t', begin)
    body = parent[begin:end]
    anchor = '#pragma unroll (FixedBlocks ? 2 : 1)'
    address = 'q4_k_wavecol_header_address<UniformHeader>(block)'
    assert body.count(anchor) == body.count(address) == 1
    # Only headers address the scalar base. Payload offsets stay lane-local.
    body = body.replace(anchor, '  const auto* header_base = q4_k_wavecol_header_address<UniformHeader>(weight);\n' + anchor)
    body = body.replace(address, 'header_base + static_cast<int64_t>(b) * Q4_K_BLOCK_BYTES')
    return (parent[:begin] + body + parent[end:]).replace(kernel, header.KERNEL + '_hoist_kernel').replace(CONTROL, CONTROL + '_hoist')


def build(directory):
    path = directory / 'q4_k_pairrows_hoist.hip'
    source = hoist_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    lib = build_hip(sources=[path], family='hy4_q4_k_pairrows_hoist_diagnostic', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q4_k_pairrows_hoist.so')
    return dpp.bind(lib, CONTROL + '_hoist')


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    bind_control = partial(dpp.bind, symbol=CONTROL)
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
            replay, measure=partial(operators.measure, candidates={'hoist': candidate}, bind_control=bind_control),
            THREADS=ARMS, __doc__=__doc__):
        replay.main()


if __name__ == '__main__':
    main()
