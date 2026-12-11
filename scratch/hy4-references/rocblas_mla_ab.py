"""Compare contiguous-prefix rocBLAS attention with the shipped Hy4 path."""
from collections import Counter
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.rocblas import Rocblas
from hipengine.runtime.hy4_runner import Hy4Session
from rocblas_mla_screen import candidate
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-rocblas-mla-ab'
ARMS = ('host', 'rocblas')
MIN_PREFIX = 128


def route(session, layer, start, rows):
    end = start + rows
    if rows != session.weights.prefill_rows:
        return 'partial'
    if end > len(session.keys[layer]):
        return 'wrap'
    if layer in session.pools and end > session.cfg.index_top_k:
        return 'sparse'
    return 'short' if start < MIN_PREFIX else 'eligible'


def contiguous_prefix(session, layer, positions, latent, kr, index, base):
    start = int(positions[0])
    end = start + len(positions)
    rank = session.cfg.kv_rank
    keys = session.keys[layer]
    keys[start:end, :rank] = latent
    keys[start:end, rank:] = kr
    if index is not None:
        values, gates, first, _, _ = index
        assert first >= len(positions)
        for j, pos in enumerate(positions):
            selected = session._indexer_select(layer, int(pos), base, values[j], gates[j], None, None)
            assert selected == slice(0, int(pos) + 1)
    return keys[:end], range(start + 1, end + 1)


def main():
    native, check_rows = bench.native, bench.checked_output
    serial = Hy4Session._attend_chunk

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate, ExitStack() as stack:
            blas = stack.enter_context(closing(Rocblas.load()))
            version = blas.version_string()
            scratch = None

            def call(tokens, outputs, arm):
                nonlocal scratch
                assert arm in ARMS
                paths = Counter()
                projections, first_digest = 0, None
                digest = sha256()
                logits = Hy4Session._logits

                def observe(session, x):
                    nonlocal projections, first_digest
                    out = logits(session, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    projections += 1
                    if projections == 1:
                        first_digest = digest.hexdigest()
                    return out

                def attend(s, layer, positions, query, latent, kr, index, sinks, scale, base):
                    nonlocal scratch
                    start = int(positions[0])
                    assert start + len(query) <= s._prompt_length == len(tokens)
                    reason = route(s, layer, start, len(query))
                    if reason != 'eligible' or arm == 'host':
                        paths[reason] += 1
                        return serial(s, layer, positions, query, latent, kr, index, sinks, scale, base)
                    rt, c = s.weights.runtime, s.cfg
                    if scratch is None:
                        rows, heads = s.weights.prefill_rows, max(c.heads)
                        hidden = c.kv_rank + c.rope
                        sizes = tuple(4 * n for n in (rows * heads * hidden, args.context * hidden,
                                                       rows * heads * args.context, rows * heads * c.kv_rank))
                        arena = DeviceMemoryArena.create(sum(sizes) + 4 * 4096, runtime=rt)
                        stack.callback(arena.close)
                        scratch = tuple(arena.allocate(n).ptr for n in sizes)
                    keys, lengths = contiguous_prefix(s, layer, positions, latent, kr, index, base)
                    assert keys.flags.c_contiguous and query.flags.c_contiguous
                    assert keys.dtype == query.dtype == np.float32 and len(keys) <= args.context
                    paths['rocblas'] += 1
                    return candidate(blas, rt, scratch, query, keys, lengths, c.kv_rank, sinks, scale)

                with patch.object(Hy4Session, '_attend_chunk', attend), patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32
                assert sum(paths.values()) == 42 * (len(tokens) // 32 + int(len(tokens) % 32 > 1))
                return dict(row, paths=dict(paths), rocblas_version=version,
                            prefill_logits_sha256=first_digest, logits_sha256=digest.hexdigest())

            yield call

    def check(rows, compare_arms):
        assert compare_arms and all(row['logits_sha256'] for row in rows)
        check_rows(rows, False)

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab), \
         patch.object(bench, 'checked_output', check):
        bench.main()


if __name__ == '__main__':
    main()
