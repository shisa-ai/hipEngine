"""Compare GPU-resident Hy4 query projections through public generation."""
import argparse
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
import sys
from textwrap import dedent
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.core.hip import HipRuntime
from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights
from resident_query_screen import ARMS, H2D, D2H, build, replace_one
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-resident-query-ab'
REFERENCE_ENGINE = 'hy4-attn-output-resident-production-ab'


def query_override(original, query):
    source = dedent(getsource(original))
    anchor = ('    q = w.linear(p + "attn_q_b.weight", qr).reshape(len(x), heads, c.qk)\n'
              '    q_nope = w.project_heads(p + "attn_k_b.weight", q[..., :-c.rope])\n'
              '    query = np.concatenate((q_nope, rope(q[..., -c.rope:], positions[:, None], base)), axis=-1)')
    source = replace_one(source, anchor, '    query = measured_query(w, p, qr, heads, c.qk, c.rope, positions, base)')
    env = dict(vars(runner), measured_query=query)
    exec(compile(source, __file__, 'exec'), env)
    return env[original.__name__]


def resident(w, prefix, qr, heads, width, rope, fn):
    query_weight, (nq, kq), codec, _ = w._device[prefix + 'attn_q_b.weight']
    key_weight, (h, n, k), key_codec, _ = w._device[prefix + 'attn_k_b.weight']
    rows = len(qr)
    assert rows == 32 and codec == key_codec == Q.Q8_0 and h == heads and nq == h * width
    assert width == k + rope and qr.shape == (rows, kq) and qr.dtype == np.float32
    assert rows * nq <= w._max_input and max(qr.size, rows * heads * (n + rope)) <= w._max_output
    x = np.ascontiguousarray(qr)
    split = rows * heads * n
    packed = np.empty(rows * heads * (n + rope), dtype=np.float32)
    rt = w.runtime
    rt.memcpy(w._output, x.ctypes.data, x.nbytes, H2D)
    w._dense_launch(codec, rows, kq, nq)(w._output, query_weight, w._input, rows, kq, nq,
                                        runtime=rt, library=w._libraries[codec])
    rt.check(fn(w._input, key_weight, w._output, rows, heads, k, n, rope, 0))
    rt.memcpy(packed.ctypes.data, w._output, packed.nbytes, D2H)
    return packed[:split].reshape(rows, heads, n), packed[split:].reshape(rows, heads, rope)


def expected_copies(depth, arm):
    chunks, tail = divmod(depth, 32)
    assert tail == 1 and arm in ARMS
    calls = 42 * chunks
    head_bytes = 32 * chunks * (12 * 32 + 30 * 64) * 4
    qr_bytes = calls * 32 * 1024 * 4
    if arm == 'host':
        return {H2D.name: [2 * calls, qr_bytes + head_bytes * 192],
                D2H.name: [2 * calls, head_bytes * (256 + 512)]}
    return {H2D.name: [calls, qr_bytes], D2H.name: [calls, head_bytes * (512 + 64)]}


def main():
    native, init = bench.native, Hy4Weights.__init__
    original = runner.Hy4Session._attention_chunk
    copy = HipRuntime.memcpy

    @contextmanager
    def variants(args):
        fn, candidate_sha = build(args.output.parent)
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            init(self, *a, **kw)
            owner = self

        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert owner is not None and owner.prefill_rows == 32
            assert owner._attn_mul is not None and owner._head_fourrows is not None
            logits = runner.Hy4Session._logits

            def call(tokens, outputs, arm):
                assert arm in ARMS
                counts, sizes, heads = Counter(), Counter(), Counter()
                active, chain_ns = False, 0
                digest, first, projected = sha256(), None, 0

                def observe_copy(rt, dst, src, size, kind):
                    if active:
                        assert rt is owner.runtime and size > 0
                        name = MemcpyKind(kind).name
                        counts[name] += 1
                        sizes[name] += size
                    return copy(rt, dst, src, size, kind)

                def query(w, prefix, qr, h, width, rope, positions, base):
                    nonlocal active, chain_ns
                    assert w is owner and not active and len(qr) == 32
                    before = perf_counter_ns()
                    active = True
                    try:
                        if arm == 'host':
                            q = w.linear(prefix + 'attn_q_b.weight', qr).reshape(len(qr), h, width)
                            nope, suffix = w.project_heads(prefix + 'attn_k_b.weight', q[..., :-rope]), q[..., -rope:]
                        else:
                            nope, suffix = resident(w, prefix, qr, h, width, rope, fn)
                        return np.concatenate((nope, runner.rope(suffix, positions[:, None], base)), axis=-1)
                    finally:
                        active = False
                        chain_ns += perf_counter_ns() - before
                        heads[str(h)] += 1

                def observe_logits(s, x):
                    nonlocal first, projected
                    out = logits(s, x)
                    digest.update(memoryview(out).cast('B'))
                    if not projected:
                        first = digest.hexdigest()
                    projected += 1
                    return out

                with (patch.object(runner.Hy4Session, '_attention_chunk', query_override(original, query)),
                      patch.object(runner.Hy4Session, '_logits', observe_logits),
                      patch.object(HipRuntime, 'memcpy', observe_copy)):
                    row = generate(tokens, outputs, arm)
                copies = {kind: [count, sizes[kind]] for kind, count in counts.items()}
                chunks = len(tokens) // 32
                assert copies == expected_copies(len(tokens), arm)
                assert heads == {'32': 12 * chunks, '64': 30 * chunks} and projected == outputs
                return dict(row, copies=copies, head_chains=dict(heads), chain_ns=chain_ns,
                            candidate_sha256=candidate_sha, logits_sha256=digest.hexdigest(),
                            prefill_logits_sha256=first)

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def verify_run(run, ref, screen):
    def dispatch(rows, depth, _outputs):
        head_chains = {'32': 12 * (depth // 32), '64': 30 * (depth // 32)}
        copies = {arm: expected_copies(depth, arm) for arm in ARMS}
        for row in rows:
            assert row['candidate_sha256'] == screen['candidate_sha256']
            assert row['head_chains'] == head_chains and row['copies'] == copies[row['arm']]
            assert 0 < row['chain_ns'] < row['prefill_s'] * 1e9
        return dict(head_chains=head_chains, copies=copies)

    return verify(run, ref, engine=ENGINE, reference_engine=REFERENCE_ENGINE, control_arm='resident',
                  arms=ARMS, verify_dispatch=dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--verify', nargs=3, type=Path, metavar=('RUN', 'REFERENCE', 'SCREEN'), required=True)
        args = parser.parse_args()
        print(json.dumps(verify_run(*(json.loads(p.read_bytes()) for p in args.verify)), indent=2, allow_nan=False))
    else:
        main()
