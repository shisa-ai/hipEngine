"""Compare fixed-width two-block unrolling in public Hy4 generation."""
import argparse
from functools import partial
import json
from pathlib import Path

from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_unroll_screen import build

ENGINE = 'hy4-expert-unroll-ab'
ARMS = ('dynamic', 'unroll2')


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-combined-mla-ab',
                  control_arm='serial', arms=ARMS, depths=(321, 577), repeats=4, outputs=9)


def verify_main():
    parser = argparse.ArgumentParser(description='Verify full-logit parity and paired request timings.')
    parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
    run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
    print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))


if __name__ == '__main__':
    import sys

    if '--verify' in sys.argv[1:]:
        verify_main()
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=partial(build, factor=2))
