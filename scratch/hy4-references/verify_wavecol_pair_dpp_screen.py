"""Verify paired DPP outputs, fixed-width dispatch, and reduction instructions."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re

from verify_wavecol_unroll_screen import KERNEL, verify
from wavecol_pair_dpp_screen import ARMS


def instructions(path, stem):
    symbol = rf'_ZN[^\s:]+{stem}_kernelILb1ELb1ELi6ELb1E[^\s:]*'
    body, = re.findall(rf'^({symbol}):[^\n]*\n(.*?)^\s*\.size\s+\1,', path.read_text(), re.M | re.S)
    return dict(Counter(re.findall(r'^\s*((?:ds_bpermute|v_permlanex16|v_\w+_dpp|s_load_b128)\w*)\s', body[1], re.M)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('screen', 'traced', 'reference', 'trace', 'control_isa', 'dpp_isa'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    with args.trace.open(newline='') as f:
        result = verify(*(json.loads(p.read_bytes()) for p in (args.screen, args.traced, args.reference)),
                        csv.DictReader(f), arms=ARMS, fixed_blocks=6, uniform_header=True)
    control, dpp = instructions(args.control_isa, KERNEL), instructions(args.dpp_isa, KERNEL + '_dpp')
    assert control['ds_bpermute_b32'] > 0 and not dpp.get('ds_bpermute_b32')
    assert dpp['v_permlanex16_b32'] > 0 and dpp['v_add_f32_dpp'] > 0
    assert control['s_load_b128'] == dpp['s_load_b128']
    assert all(r['scratch_bytes'] == [0] for r in result['trace'].values())
    result['instructions'] = dict(dynamic=control, dpp=dpp)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
