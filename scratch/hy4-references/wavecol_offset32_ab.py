"""Compare checked 32-bit Q4_K offsets only in paired Hy4 down projections."""
import argparse
import json
from pathlib import Path
import sys

from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_offset32_screen import ARMS, build

ENGINE = 'hy4-expert-offset32-down-ab'


def verify_dispatch(rows, depth, outputs):
    chains = 41 * (depth // 32)
    counts = {'gate_up': 2 * chains, 'down': chains}
    for row in rows:
        assert row['paired_kernel'] == row['arm'] and row['paired_launches'] == counts
        expected = {'down': chains} if row['arm'] == ARMS[1] else {}
        assert row['candidate_launches'] == expected
    return {'paired_launches': counts, 'candidate_launches': {'down': chains}}


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-combined-mla-ab',
                  control_arm='serial', arms=ARMS, depths=(321, 577), repeats=2, outputs=9,
                  verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build, candidate_role='down')
