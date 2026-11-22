"""Compare request-local rotary coefficient reuse through public Hy4 generation."""
from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime import hy4_runner as runner
from scripts import hy4_ar_bench as bench

ENGINE = 'hy4-rope-ab'
ARMS = ('current', 'cached')


def coefficients(capacity, width, base):
    freqs = np.power(base, -np.arange(0, width, 2, dtype=np.float64) / width)
    angle = np.arange(capacity, dtype=np.int64)[:, None] * freqs
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def rotate(x, position, table):
    c, s = table[0][position], table[1][position]
    a, b = x[..., ::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., ::2] = a * c - b * s
    out[..., 1::2] = b * c + a * s
    return out


def main():
    session = runner.Hy4Session
    native, init, original = bench.native, session.__init__, runner.rope

    @contextmanager
    def native_ab(args):
        with native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
            def call(tokens, outputs, arm):
                assert arm in ARMS
                tables = {}
                capacity = width = None
                calls = projections = 0
                digest = sha256()
                first_digest = None
                logits = session._logits

                def begin(s, cfg, weights, engram, slots, **kwargs):
                    nonlocal capacity, width
                    assert capacity is None and slots == len(tokens) + outputs - 1
                    init(s, cfg, weights, engram, slots, **kwargs)
                    capacity, width = slots, cfg.rope

                def measure_rope(x, position, base):
                    nonlocal calls
                    assert x.shape[-1] == width
                    calls += 1
                    if arm == 'current':
                        return original(x, position, base)
                    table = tables.get(base)
                    if table is None:
                        table = tables[base] = coefficients(capacity, width, base)
                    return rotate(x, position, table)

                def observe(s, x):
                    nonlocal projections, first_digest
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    digest.update(memoryview(out).cast('B'))
                    if projections == 0:
                        first_digest = digest.hexdigest()
                    projections += 1
                    return out

                with patch.object(session, '__init__', begin), patch.object(session, '_logits', observe), \
                     patch.object(runner, 'rope', measure_rope):
                    row = generate(tokens, outputs, arm)
                assert projections == outputs and row['prefill_rows'] == 32 and calls > 0
                assert len(tables) == (2 if arm == 'cached' else 0)
                return dict(row, rotation_calls=calls, tables_built=len(tables),
                            table_bytes=sum(a.nbytes for t in tables.values() for a in t),
                            prefill_logits_sha256=first_digest, logits_sha256=digest.hexdigest())

            yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
