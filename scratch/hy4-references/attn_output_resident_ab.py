"""Measure a GPU-resident Hy4 prefill attention output chain in generation."""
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

from attn_output_resident_screen import ARMS
from hipengine.core.hip import HipRuntime
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.hip_gfx1100.speculative.mtp_nextn import build_mtp_nextn, mtp_mul_f32
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime import hy4_runner as runner
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench
from verify_wavecol_header_ab import verify

ENGINE = 'hy4-attn-output-resident-ab'
COPY = HipRuntime.memcpy


def tail_override(original, tail):
    # Replace only the tail of the local checkout's method. Both arms share
    # every other line, including host attention, indexing, and normalization.
    source = dedent(getsource(original))
    anchor = ('    v = w.project_heads(p + "attn_v_b.weight", v).reshape(len(x), -1)\n'
              '    out = w.linear(p + "attn_output.weight", v * sigmoid(gate))')
    assert source.count(anchor) == 1
    env = dict(vars(runner), measured_tail=tail)
    exec(compile(source.replace(anchor, '    out = measured_tail(w, p, v, gate)'), __file__, 'exec'), env)
    return env[original.__name__]


def resident(w, prefix, v, gate, factor_ptr, library):
    head_weight, (heads, value, rank), codec, _ = w._device[prefix + 'attn_v_b.weight']
    out_weight, (n, k), out_codec, _ = w._device[prefix + 'attn_output.weight']
    t = len(v)
    assert codec == out_codec == Q.Q8_0 and k == heads * value
    assert t == 32 and v.shape == (t, heads, rank) and gate.shape == (t, k)
    assert v.dtype == gate.dtype == np.float32
    assert max(v.size, t * k) <= w._max_input and max(t * k, t * n) <= w._max_output
    rt = w.runtime
    opts = dict(runtime=rt, library=w._libraries[codec])
    x = np.ascontiguousarray(v)
    factor = np.ascontiguousarray(runner.sigmoid(gate))
    out = np.empty((t, n), dtype=np.float32)
    rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
    rt.memcpy(factor_ptr, factor.ctypes.data, factor.nbytes, MemcpyKind.HOST_TO_DEVICE)
    w._head_fourrows(w._input, head_weight, w._output, t, heads, rank, value, **opts)
    mtp_mul_f32(w._output, factor_ptr, w._input, t * k, runtime=rt, library=library)
    w._dense_launch(out_codec, t, k, n)(w._input, out_weight, w._output, t, k, n, **opts)
    rt.memcpy(out.ctypes.data, w._output, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
    return out


def host(w, prefix, v, gate):
    return w.linear(prefix + 'attn_output.weight',
                    w.project_heads(prefix + 'attn_v_b.weight', v).reshape(len(v), -1) * runner.sigmoid(gate))


def expected_copies(depth, arm):
    batches, rest = divmod(depth, 32)
    assert rest == 1 and arm in ARMS
    # The pinned model has 12 layers with 32 heads and 30 with 64 heads.
    h2d = batches * (12 * 32 + 30 * 64) * 32 * (512 + 256) * 4
    d2h = batches * 42 * 32 * 3072 * 4
    if arm == 'host':
        d2h += batches * (12 * 32 + 30 * 64) * 32 * 256 * 4
    return {'HOST_TO_DEVICE': [84 * batches, h2d],
            'DEVICE_TO_HOST': [(84 if arm == 'host' else 42) * batches, d2h]}


def main():
    native, init, attention = bench.native, Hy4Weights.__init__, runner.Hy4Session._attention_chunk

    @contextmanager
    def variants(args):
        owner = None

        def capture(self, *a, **kw):
            nonlocal owner
            assert owner is None
            init(self, *a, **kw)
            owner = self

        with hip_target_arch_environment('gfx1151'):
            library = build_mtp_nextn()
        with (patch.object(Hy4Weights, '__init__', capture),
              native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate):
            assert owner and owner.prefill_rows == 32 and owner._head_fourrows is not None
            arena = DeviceMemoryArena.create(32 * 64 * 256 * 4, runtime=owner.runtime)
            try:
                factor = arena.allocate(arena.capacity_bytes)
                logits = runner.Hy4Session._logits

                def call(tokens, outputs, arm):
                    counts, sizes, heads = Counter(), Counter(), Counter()
                    active = False
                    tail_ns = 0
                    digest = sha256()
                    first = None
                    projected = 0

                    def observe_copy(rt, dst, src, size, kind):
                        if active:
                            assert rt is owner.runtime and size > 0
                            name = MemcpyKind(kind).name
                            counts[name] += 1
                            sizes[name] += size
                        return COPY(rt, dst, src, size, kind)

                    def tail(w, prefix, v, gate):
                        nonlocal active, tail_ns
                        assert not active and w is owner and len(v) == 32 and gate.nbytes <= factor.nbytes
                        start = perf_counter_ns()
                        active = True
                        try:
                            return (host(w, prefix, v, gate) if arm == 'host' else
                                    resident(w, prefix, v, gate, factor.ptr, library))
                        finally:
                            active = False
                            tail_ns += perf_counter_ns() - start
                            heads[str(v.shape[1])] += 1

                    def observe_logits(s, x):
                        nonlocal first, projected
                        out = logits(s, x)
                        digest.update(memoryview(out).cast('B'))
                        if not projected:
                            first = digest.hexdigest()
                        projected += 1
                        return out

                    with (patch.object(runner.Hy4Session, '_attention_chunk', tail_override(attention, tail)),
                          patch.object(runner.Hy4Session, '_logits', observe_logits),
                          patch.object(HipRuntime, 'memcpy', observe_copy)):
                        row = generate(tokens, outputs, arm)
                    copies = {kind: [cnt, sizes[kind]] for kind, cnt in counts.items()}
                    chunks = len(tokens) // 32
                    assert copies == expected_copies(len(tokens), arm)
                    assert heads == {'32': 12 * chunks, '64': 30 * chunks} and projected == outputs
                    return dict(row, copies=copies, head_chains=dict(heads), chain_ns=tail_ns,
                                logits_sha256=digest.hexdigest(), prefill_logits_sha256=first)

                yield call
            finally:
                arena.close()

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', variants):
        bench.main()


def dispatch(rows, depth, outputs):
    head_chains = {'32': 12 * (depth // 32), '64': 30 * (depth // 32)}
    copies = {a: expected_copies(depth, a) for a in ARMS}
    for row in rows:
        assert row['head_chains'] == head_chains and row['copies'] == copies[row['arm']]
        assert 0 < row['chain_ns'] < row['prefill_s'] * 1e9
    return dict(head_chains=head_chains, copies=copies)


def verify_run(run, ref):
    return verify(run, ref, engine=ENGINE, reference_engine='hy4-head-fourrows-production-ab',
                  control_arm='four', arms=ARMS, verify_dispatch=dispatch)


if __name__ == '__main__':
    if '--verify' in sys.argv[1:]:
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('--verify', nargs=2, type=Path, metavar=('RUN', 'REFERENCE'), required=True)
        run, ref = (json.loads(path.read_bytes()) for path in p.parse_args().verify)
        print(json.dumps(verify_run(run, ref), indent=2, allow_nan=False))
    else:
        main()
