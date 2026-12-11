"""Check paired activation staging outputs and workgroup shared memory use."""
import argparse
import csv
import json
from pathlib import Path

from verify_wavecol_unroll_screen import KERNEL, verify
from wavecol_pair_lds_screen import ARMS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        events = list(csv.DictReader(f))
    result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                    events, arms=ARMS, fixed_blocks=6, uniform_header=True, dpp=True, hoist=True)
    for arm, suffix, expected in (('dynamic', '', 0), ('lds', '_lds', 2 * 1536 * 4)):
        sizes = {int(event['LDS_Block_Size']) for event in events
                 if f'{KERNEL}{suffix}_kernel<' in event['Kernel_Name']}
        assert sizes == {expected}, (arm, sizes)
        result['trace'][arm]['shared_bytes'] = expected
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
