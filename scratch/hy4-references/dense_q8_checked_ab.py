"""Compare checked full-row Q8_0 dispatch in public Hy4 generation."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from hipengine.kernels.hip_gfx1100.quant import gguf_k_gemv as q8
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-dense-q8-checked-ab'
ARMS = ('parent', 'checked')
PARENT = q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out
CHECKED = q8.gguf_q8_0_gemv_coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out
SINGLE = q8.gguf_q8_0_pack8_gemv_f32_f32_out
DENSE_PER_CHUNK = 434  # p512 phase trace: 6,944 dense Q8_0 launches in sixteen chunks.


def counts_for(depth, outputs):
    full, tail = divmod(depth, 32)
    assert tail == 1
    return {'complete_tiles': DENSE_PER_CHUNK * full, 'singleton_tiles': DENSE_PER_CHUNK * outputs}


def main(*, registered=False):
    native, select = bench.native, Hy4Weights._dense_launch

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                counts = Counter()
                digest = sha256()
                logits = Hy4Session._logits
                first = None
                projections = 0

                def choose(w, codec, rows, k, n):
                    launch = select(w, codec, rows, k, n)
                    if launch is (CHECKED if registered else PARENT):
                        assert codec == Q.Q8_0 and rows == 32
                        assert q8.q8_0_coltile_checked_int32_admissible(rows, k, n)
                        counts['complete_tiles'] += 1
                        return CHECKED if arm == 'checked' else PARENT
                    if launch is SINGLE:
                        assert codec == Q.Q8_0 and rows == 1
                        counts['singleton_tiles'] += 1
                    return launch

                def observe(s, x):
                    nonlocal first, projections
                    value = logits(s, x)
                    digest.update(memoryview(value).cast('B'))
                    if projections == 0:
                        first = digest.hexdigest()
                    projections += 1
                    return value

                assert arm in ARMS
                with patch.object(Hy4Weights, '_dense_launch', choose), patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and counts == counts_for(len(tokens), outputs), counts
                return dict(row, dense_dispatch=dict(counts), dense_candidate_calls=counts['complete_tiles']
                            if arm == 'checked' else 0, prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


def verify_dispatch(rows, depth, outputs):
    counts = counts_for(depth, outputs)
    for row in rows:
        assert row['dense_dispatch'] == counts
        assert row['dense_candidate_calls'] == (counts['complete_tiles'] if row['arm'] == 'checked' else 0)
    return dict(dense_dispatch=counts)


def verify_run(run, reference):
    return verify(run, reference, engine=ENGINE, reference_engine='hy4-combined-mla-ab',
                  control_arm='serial', arms=ARMS, depths=(321, 577), repeats=2, outputs=9,
                  verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
