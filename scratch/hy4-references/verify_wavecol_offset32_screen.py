"""Verify the Hy4 checked-offset replay and its fixed-width kernel launches."""
import argparse
import csv
import json
from pathlib import Path

from verify_wavecol_unroll_screen import verify
from wavecol_offset32_screen import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f), arms=ARMS, fixed_blocks=6)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
