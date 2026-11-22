"""Verify exact output and paired timings for Hy4 expert row indexing."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean

from verify_wavecol_header_ab import verify


def verify_shift(run, reference):
    return verify(run, reference, engine='hy4-expert-row-shift-ab',
                  reference_engine='hy4-expert-header-ab', control_arm='words',
                  arms=('divide', 'shift'))


def verify_heldout(run, reference):
    result = verify(run, reference, engine='hy4-expert-row-shift-ab',
                    reference_engine='hy4-combined-mla-ab', control_arm='serial',
                    arms=('divide', 'shift'), depths=(321, 577), repeats=4, outputs=9)
    for depth, summary in result['by_depth'].items():
        cases = [c for c in result['cases'] if c['depth'] == depth]
        summary['by_order'] = {}
        for start, name in enumerate(('shift_second', 'shift_first')):
            summary['by_order'][name] = {}
            for field in ('prefill_s', 'decode_s', 'wall_s'):
                ratios = [v for c in cases for v in c[field]['paired_speedup'][start::2]]
                assert len(ratios) == 4
                summary['by_order'][name][field] = dict(speedup=geometric_mean(ratios),
                                                        wins=sum(v > 1 for v in ratios))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('--heldout', action='store_true')
    args = parser.parse_args()
    check = verify_heldout if args.heldout else verify_shift
    result = check(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()))
    print(json.dumps(result, indent=2, allow_nan=False))
