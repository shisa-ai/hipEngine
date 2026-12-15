"""Compare Hy4 paired expert route branching through public generation."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32,
)
from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_pair_routebranch_screen import ARMS, CONTROL, bind, branch_source, build, header

ENGINE = 'hy4-expert-pair-routebranch-ab'
SCREEN = Path(__file__).resolve().parents[2] / 'benchmarks/results/2026-11-23-gfx1151-hy4-paired-routebranch-screen.json'


def build_verified(directory):
    expected = json.loads(SCREEN.read_bytes())['candidate_sha256']
    source = branch_source(header.SOURCE.read_text())
    if sha256(source.encode()).hexdigest() != expected:
        raise RuntimeError('Route-branch source differs from the verified operator replay')
    return build(directory)


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-attn-output-resident-production-ab',
                  control_arm='resident', arms=ARMS)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build_verified, bind_control=partial(bind, symbol=CONTROL),
             registered_pair=gguf_q4_k_selected_wavecol_pairrows_uniform_dpp_hoist_f32)
