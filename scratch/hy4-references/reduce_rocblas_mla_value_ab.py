"""Validate and summarize the public Hy4 value-only rocBLAS comparison."""
import argparse
import json
from pathlib import Path

from reduce_rocblas_mla_ab import summarize
from rocblas_mla_value_ab import ENGINE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    report = summarize(json.loads(args.run.read_bytes()), json.loads(args.reference.read_bytes()),
                       engine=ENGINE, reference_engine='hy4-expert-route-prefill-ab', reference_arm='restage')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
