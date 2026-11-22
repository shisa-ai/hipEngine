"""Verify exact output and paired timings for Hy4 expert row indexing."""
import argparse
import json
from pathlib import Path

from verify_wavecol_header_ab import verify


def verify_shift(run, reference):
    return verify(run, reference, engine='hy4-expert-row-shift-ab',
                  reference_engine='hy4-expert-header-ab', control_arm='words',
                  arms=('divide', 'shift'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    result = verify_shift(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
