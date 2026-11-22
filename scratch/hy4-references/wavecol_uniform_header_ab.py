"""Compare wave-uniform and vector header loads in public Hy4 prefill."""
import argparse
import json
from pathlib import Path
import sys

from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_uniform_header_screen import ARMS, build

ENGINE = 'hy4-expert-uniform-header-ab'


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-partial-router-ab',
                  control_arm='partial', arms=ARMS, depths=(321, 577), outputs=9)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build)
