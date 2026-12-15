"""Check bitwise parity, dispatch and compiled header loads for the paired replay."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from verify_wavecol_unroll_screen import KERNEL, verify
from wavecol_pair_hoist_screen import ARMS


def instructions(path, stem):
    symbol = rf'_ZN[^\s:]+{stem}_kernelILb1ELb1ELi6ELb1ELb1E[^\s:]*'
    (_, body), = re.findall(rf'^({symbol}):[^\n]*\n(.*?)^\s*\.size\s+\1,', path.read_text(), re.M | re.S)
    return dict(Counter(re.findall(r'^\s*(v_readfirstlane_b32|s_load_b128|global_load_u8|v_add_f32_dpp)\s', body, re.M)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace', 'control_isa', 'hoist_isa'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f), arms=ARMS, fixed_blocks=6, uniform_header=True, dpp=True)
    control = instructions(args.control_isa, KERNEL)
    hoist = instructions(args.hoist_isa, KERNEL + '_hoist')
    assert all(counts['s_load_b128'] > 1 and counts['v_add_f32_dpp'] > 0 for counts in (control, hoist))
    assert all(r['scratch_bytes'] == [0] for r in result['trace'].values())
    result['instructions'] = dict(dynamic=control, hoist=hoist)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
