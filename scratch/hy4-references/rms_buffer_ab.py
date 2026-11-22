"""Compare one-buffer and reference RMS normalization in public Hy4 generation."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine.runtime import hy4_runner as runner
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-rms-buffer-ab'
ARMS = ('reference', 'one_buffer')


def one_buffer(x, eps, weight=1.0):
    out = np.multiply(x, x)
    factor = weight / np.sqrt(np.mean(out, axis=-1, keepdims=True) + eps)
    np.multiply(x, factor, out=out)
    return out


def self_check(reference):
    rng = np.random.default_rng(547)
    for shape in ((128,), (32, 512), (32, 12288), (9, 4, 3072)):
        source = rng.normal(size=(*shape[:-1], 2 * shape[-1])).astype(np.float32)
        for x in (source[..., ::2], source[..., 1::2].copy(), np.asfortranarray(source[..., ::2])):
            x.flags.writeable = False
            for w in (1.0, rng.normal(size=shape[-1]).astype(np.float32)):
                result = one_buffer(x, 1e-6, w)
                assert not np.shares_memory(result, x)
                np.testing.assert_array_equal(reference(x, 1e-6, w).view('u4'), result.view('u4'))


def main():
    native, reference = bench.native, runner.rms
    chunk = runner.Hy4Session.prefill_chunk
    self_check(reference)

    @contextmanager
    def variants(args):
        with native(args) as generate:
            logits = runner.Hy4Session._logits

            def call(tokens, outputs, arm):
                impl = dict(zip(ARMS, (reference, one_buffer), strict=True))[arm]
                first = None
                phase = 'decode'
                counts = dict(prefill=0, decode=0)
                timings = dict(prefill=0, decode=0)

                def observe_chunk(s, ids, **kw):
                    nonlocal phase
                    phase = 'prefill'
                    try:
                        return chunk(s, ids, **kw)
                    finally:
                        phase = 'decode'

                def observe_logits(s, x):
                    nonlocal first
                    out = logits(s, x)
                    if first is None:
                        first = sha256(memoryview(out).cast('B')).hexdigest()
                    return out

                def normalize(x, eps, weight=1.0):
                    assert x.dtype == np.float32
                    start = perf_counter_ns()
                    out = impl(x, eps, weight)
                    timings[phase] += perf_counter_ns() - start
                    counts[phase] += 1
                    return out

                with (patch.object(runner, 'rms', normalize),
                      patch.object(runner.Hy4Session, '_logits', observe_logits),
                      patch.object(runner.Hy4Session, 'prefill_chunk', observe_chunk)):
                    row = generate(tokens, outputs, arm)
                assert first and all(counts.values())
                return dict(row, prefill_logits_sha256=first, normalization=arm, rms_ns=timings, rms_calls=counts)

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def verify_dispatch(rows, depth, outputs):
    counts = rows[0]['rms_calls']
    assert set(counts) == {'prefill', 'decode'}
    assert all(isinstance(n, int) and n > 0 for n in counts.values())
    for row in rows:
        assert row['normalization'] == row['arm'] and row['rms_calls'] == counts
        assert set(row['rms_ns']) == set(counts)
        for phase, ns in row['rms_ns'].items():
            assert isinstance(ns, int) and 0 < ns < row[f'{phase}_s'] * 1e9
    return dict(rms_calls=counts)


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-decode-fixed-ab', control_arm='unroll6',
                  arms=ARMS, verify_dispatch=verify_dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(p.read_bytes()) for p in parser.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
