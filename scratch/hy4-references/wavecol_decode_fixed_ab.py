"""Compare fully unrolled and dynamic scalar-header Hy4 decode projections."""
import argparse
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out,
)
from verify_wavecol_header_ab import verify
from wavecol_decode_fixed_screen import bind, build
from wavecol_decode_header_ab import verify_dispatch
from wavecol_decode_header_production_ab import main

ENGINE = 'hy4-decode-fixed-ab'
ARMS = ('dynamic', 'unroll6')


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-decode-uniform-ab',
                  control_arm='uniform', arms=ARMS, verify_dispatch=verify_dispatch)


def build_candidate(directory):
    return build(directory, factors=(6,))['unroll6']


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build_candidate, bind_control=bind,
             expected_default=gguf_q4_k_selected_wavecol_uniform_gemv_f32_f32_out)
