"""Verify wave-uniform paired Q4_K replay output, dispatches and header instructions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from verify_wavecol_unroll_screen import verify

ARMS = ('dynamic', 'uniform')


def instruction_counts(path):
    text = path.read_text()
    symbol = r'_ZN[^\s:]+pairrows_f32(?:_uniform)?_kernelILb1ELb1ELi6E[^\s:]*'
    match, = re.findall(rf'^({symbol}):[^\n]*\n(.*?)^\s*\.size\s+\1,', text, re.M | re.S)
    return dict(Counter(re.findall(r'^\s*((?:s_load|global_load|v_readfirstlane)\w*)\s', match[1], re.M)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace', 'dynamic_isa', 'uniform_isa'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f), arms=ARMS, fixed_blocks=6)
    counts = dict(dynamic=instruction_counts(args.dynamic_isa), uniform=instruction_counts(args.uniform_isa))
    parent, candidate = (counts[a] for a in ARMS)
    assert parent['global_load_b128'] == 2 and 'global_load_b128' not in candidate
    assert candidate['s_load_b128'] == parent['s_load_b128'] + 2
    assert parent['global_load_u8'] == candidate['global_load_u8']
    assert candidate['v_readfirstlane_b32'] == 4
    result['instruction_counts'] = counts
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
