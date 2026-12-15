"""Compare scalar and vector Q4_K header loads in public Hy4 decode."""
import argparse
import json
from pathlib import Path
import sys

from verify_wavecol_header_ab import verify
from wavecol_decode_header_ab import verify_dispatch
from wavecol_decode_header_production_ab import main
from wavecol_decode_uniform_screen import build

ENGINE = 'hy4-decode-uniform-ab'
ARMS = ('vector', 'uniform')


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-decode-header-ab',
                  control_arm='aligned', arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build)
