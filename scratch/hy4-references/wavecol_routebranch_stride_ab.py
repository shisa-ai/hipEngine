"""Compare activation strides only in paired Hy4 expert down projections."""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

from hipengine.kernels.hip_gfx1100.quant.gguf_q4_k_gemv import (
    gguf_q4_k_selected_wavecol_pairrows_routebranch_f32,
)
from verify_wavecol_header_ab import verify
from wavecol_header_ab import main
from wavecol_routebranch_stride_screen import ARMS, CONTROL, bind, build, header, stride_source

ENGINE = 'hy4-expert-fixedstride-down-ab'
SCREEN = (Path(__file__).resolve().parents[2]
          / 'benchmarks/results/2026-11-23-gfx1151-hy4-routebranch-stride-screen.json')


def build_verified(directory):
    expected = json.loads(SCREEN.read_bytes())['candidate_sha256']
    if sha256(stride_source(header.SOURCE.read_text()).encode()).hexdigest() != expected:
        raise RuntimeError('Fixed-stride source differs from the verified operator replay')
    return build(directory)


def verify_dispatch(rows, depth, _outputs):
    chains = 41 * (depth // 32)
    counts = {'gate_up': 2 * chains, 'down': chains}
    for row in rows:
        assert row['paired_kernel'] == row['arm'] and row['paired_launches'] == counts
        assert row['candidate_launches'] == ({'down': chains} if row['arm'] == ARMS[1] else {})
    return {'paired_launches': counts, 'candidate_launches': {'down': chains}}


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-expert-pair-routebranch-production-ab',
                  control_arm='routebranch', arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, reference = (json.loads(path.read_bytes()) for path in parser.parse_args().verify)
        print(json.dumps(verify_run(run, reference), indent=2, allow_nan=False))
    else:
        main(engine=ENGINE, arms=ARMS, build_candidate=build_verified, candidate_role='down',
             bind_control=partial(bind, symbol=CONTROL),
             registered_pair=gguf_q4_k_selected_wavecol_pairrows_routebranch_f32)
