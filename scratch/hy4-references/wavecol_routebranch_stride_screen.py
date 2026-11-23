"""Replay Hy4 paired expert projections with a compile-time activation stride."""
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from hipengine.core.build import build_hip
import wavecol_header_screen as header
from wavecol_pair_dpp_screen import bind
from wavecol_routebranch_unroll_screen import CONTROL
import wavecol_unroll_screen as operators
import wavecol_workgroup_screen as replay

ARMS = ('dynamic', 'fixedstride')
CANDIDATE = CONTROL + '_fixedstride'


def stride_source(parent):
    start = parent.index('__device__ __forceinline__ void q4_pairrows_project_column(')
    end = parent.index('// Each map entry', start)
    body = parent[start:end]
    original = ('  const float* x1 = x + static_cast<int64_t>(row1) * k;\n'
                '  const float* x2 = x + static_cast<int64_t>(row2) * k;')
    assert body.count(original) == 1 and parent.count(CONTROL + '(') == 1
    body = body.replace(original, ('  const int stride = PartnerMode >= 0 && FixedBlocks ? FixedBlocks * QK_K : k;\n'
                                   '  const float* x1 = x + static_cast<int64_t>(row1) * stride;\n'
                                   '  const float* x2 = x + static_cast<int64_t>(row2) * stride;'))
    return (parent[:start] + body + parent[end:]).replace(
        header.KERNEL + '_kernel', header.KERNEL + '_fixedstride_kernel',
    ).replace(CONTROL, CANDIDATE)


def build(directory):
    tag = 'hy4_routebranch_fixedstride'
    path = directory / f'{tag}.hip'
    source = stride_source(header.SOURCE.read_text())
    if not path.exists():
        path.write_text(source)
    assert path.read_text() == source
    library = build_hip(sources=[path], family=tag, profile='decode', target_arch='gfx1151',
                        output_name=f'{tag}.so')
    return bind(library, CANDIDATE)


def main():
    if len(sys.argv) != 4:
        replay.main()
        return
    candidate = build(Path(sys.argv[-1]).resolve().parent)
    measure = partial(operators.measure, candidates={'fixedstride': candidate},
                      bind_control=partial(bind, symbol=CONTROL))
    with patch.object(operators, 'ARMS', ARMS), patch.multiple(
        replay, measure=measure, THREADS=ARMS, __doc__=__doc__,
    ):
        replay.main()


if __name__ == '__main__':
    main()
