"""Replay eight-row, eight-column Q8_0 tiles on Hy4 attention output."""
from unittest.mock import patch

from hipengine.core.build import build_hip
import dense_q8_cols16_screen as harness

KERNEL = 'hy4_q8_rows8_kernel'
SYMBOL = harness.CONTROL.replace('rowbatch4_', 'rowbatch8_')
ARMS = ('rows4', 'rows8')


def source(parent):
    start = parent.index(f'extern "C" int {harness.CONTROL}(')
    end = parent.index('\n}', start) + 2
    entry = parent[start:end]
    geometry = 'float, float, 8, 8, 4, true, true, int, true>'
    assert entry.count(geometry) == 1 and SYMBOL not in parent
    entry = entry.replace(harness.CONTROL, SYMBOL).replace(geometry, geometry.replace('8, 8, 4', '8, 8, 8'))
    return (parent[:start] + entry + parent[end:]).replace(harness.KERNEL, KERNEL)


def build(directory):
    path = directory / 'hy4_q8_rows8.hip'
    text = source(harness.q8._SOURCE.read_text())
    if not path.exists():
        path.write_text(text)
    assert path.read_text() == text
    lib = build_hip(sources=[path], family='hy4_q8_rows8', profile='decode',
                    target_arch='gfx1151', output_name='hy4_q8_rows8.so')
    return harness.bind(lib, SYMBOL)


def main():
    replay = harness.replay

    def measure(rt, baseline, candidate, x, weight, scratch, rows, k, n):
        assert harness.q8.q8_0_coltile_checked_int32_admissible(rows, k, n, 8, 8)
        stats = replay(rt, baseline, candidate, x, weight, scratch, rows, k, n)
        stats['samples_ns'] = dict(zip(ARMS, stats['samples_ns'].values(), strict=True))
        return stats

    with patch.multiple(harness, build=build, replay=measure, ROLES=('attn_output',), __doc__=__doc__):
        harness.main()


if __name__ == '__main__':
    main()
