"""Compare paired shuffle and lane-shift reductions in public Hy4 requests."""
import argparse
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_uniform_f32
from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_pair_dpp_screen import ARMS, bind, build

ENGINE = 'hy4-expert-pair-dpp-ab'


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-uniform-header-ab',
                  control_arm='uniform', arms=ARMS, depths=(321, 577), outputs=9)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build, bind_control=bind,
             registered_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_f32)
