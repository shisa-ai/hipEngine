"""Compare the registered Hy4 expert route specialization with the prior loop."""
import argparse
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_pairrows_routebranch_f32,
    gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32,
)
from verify_wavecol_header_ab import verify
from wavecol_header_production_ab import main

ENGINE = 'hy4-expert-pair-routebranch-production-ab'
ARMS = ('dynamic', 'routebranch')
PARENT = '8104cd1a72bb29cbc61ff493e92cc2234dc990d7'


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-pair-routebranch-ab',
                  control_arm='dynamic', arms=ARMS)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, parent_revision=PARENT, build_parent=True,
             registered_pair=gguf_q4_k_selected_wavecol_pairrows_routebranch_f32,
             control_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32)
