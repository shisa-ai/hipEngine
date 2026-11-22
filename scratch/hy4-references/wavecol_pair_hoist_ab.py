"""Compare a shared scalar header base with the registered Hy4 paired kernel."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32
from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_pair_dpp_screen import bind
from wavecol_pair_hoist_screen import ARMS, CONTROL, build

ENGINE = 'hy4-expert-pair-header-base-ab'


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-pair-dpp-ab',
                  control_arm='dpp', arms=ARMS, depths=(321, 577), outputs=9)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build, bind_control=partial(bind, symbol=CONTROL),
             registered_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_f32)
