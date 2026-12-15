"""Compare block unroll factors in the route-specialized Hy4 expert kernel."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
from wavecol_pair_dpp_screen import bind
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'unroll1', 'unroll6')
CONTROL = 'hipengine_gguf_q4_k_selected_wavecol_pairrows_routebranch_f32'


def unroll_source(parent, factor):
    assert factor in (1, 6)
    start = parent.index('__device__ __forceinline__ void q4_pairrows_project_column(')
    end = parent.index('// Each map entry', start)
    body = parent[start:end]
    anchor = '#pragma unroll (FixedBlocks ? 2 : 1)'
    assert body.count(anchor) == 1 and parent.count(CONTROL + '(') == 1
    # Keep the original unroll factor on non-specialized paths.
    body = body.replace(anchor, f'#pragma unroll (PartnerMode >= 0 ? {factor} : (FixedBlocks ? 2 : 1))')
    kernel = header.KERNEL + '_kernel'
    return (parent[:start] + body + parent[end:]).replace(
        kernel, f'{header.KERNEL}_unroll{factor}_kernel',
    ).replace(CONTROL, f'{CONTROL}_unroll{factor}')


def build(directory, factor):
    tag = f'hy4_routebranch_unroll{factor}'
    path = directory / f'{tag}.hip'
    source = unroll_source(header.SOURCE.read_text(), factor)
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    library = build_hip(sources=[path], family=tag, profile='decode', target_arch='gfx1151',
                        output_name=f'{tag}.so')
    return bind(library, f'{CONTROL}_unroll{factor}')


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    directory = Path(sys.argv[-1]).resolve().parent
    candidates = {f'unroll{n}': build(directory, n) for n in (1, 6)}
    measure = partial(operators.measure, candidates=candidates, bind_control=partial(bind, symbol=CONTROL))
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
        replay, measure=measure, THREADS=ARMS, __doc__=__doc__,
    ):
        replay.main()


if __name__ == '__main__':
    main()
