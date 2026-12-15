"""Compare screened native Hy4 expert activation with production NumPy in public requests."""
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.runtime.hy4_runner import Hy4Session
from scripts import hy4_ar_bench as bench
from native_activation_screen import ARMS, COMPILE_FLAGS, edge_check, load

ENGINE = 'hy4-native-activation-ab'


def main():
    generate_native = bench.native
    original = Hy4Session._prefill_expert_activation
    src = Path(__file__).with_name('native_activation.c')

    @contextmanager
    def native_ab(args):
        with TemporaryDirectory(prefix='hy4-native-activation-ab-') as tmp:
            library = str(Path(tmp) / 'activation.so')
            subprocess.run(['cc', *COMPILE_FLAGS, str(src), '-o', library], check=True)
            activate = load(library)
            edge_check(activate)
            with generate_native(SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})) as generate:
                def call(tokens, outputs, arm):
                    assert arm in ARMS
                    widths = Counter()
                    digest = sha256()
                    first = session = None
                    activation_ns = native_calls = allocations = projections = 0
                    logits = Hy4Session._logits

                    def observe(s, hidden):
                        nonlocal first, projections
                        out = logits(s, hidden)
                        assert np.isfinite(out).all()
                        digest.update(memoryview(out).cast('B'))
                        if projections == 0:
                            first = digest.hexdigest()
                        projections += 1
                        return out

                    def activation(s, gate, up, limit):
                        nonlocal activation_ns, native_calls, session, allocations
                        if session is None:
                            session = s
                        assert s is session and s.position + len(gate) <= s._prompt_length == len(tokens)
                        assert gate.ndim == 3 and gate.shape == up.shape and len(gate) > 1
                        assert gate.dtype == up.dtype == np.float32
                        assert gate.flags.c_contiguous and up.flags.c_contiguous and np.isfinite(limit) and limit > 0
                        widths[len(gate)] += 1
                        before = s._activation_scratch
                        start = perf_counter_ns()
                        if arm == 'native':
                            scratch = before
                            size = gate.size
                            if scratch is None or scratch[0].size < size:
                                scratch = tuple(np.empty(size, dtype=np.float32) for _ in range(2))
                                s._activation_scratch = scratch
                            out, exponent = (buf[:size].reshape(gate.shape) for buf in scratch)
                            result = activate(gate, up, limit, out, exponent)
                            native_calls += 1
                        else:
                            result = original(s, gate, up, limit)
                        activation_ns += perf_counter_ns() - start
                        allocations += s._activation_scratch is not before
                        return result

                    with patch.object(Hy4Session, '_prefill_expert_activation', activation), \
                         patch.object(Hy4Session, '_logits', observe):
                        row = generate(tokens, outputs, arm)
                    assert projections == outputs and row['prefill_rows'] == 32 and session is not None
                    chunks, tail = divmod(len(tokens), 32)
                    layers = session.cfg.layers - session.cfg.dense_layers
                    expected = {32: layers * chunks} if chunks else {}
                    if tail > 1:
                        expected[tail] = layers
                    assert widths == expected
                    assert native_calls == (sum(expected.values()) if arm == 'native' else 0)
                    assert allocations == len(expected) - int(bool(chunks) and tail > 1)
                    scratch_bytes = sum(buf.nbytes for buf in session._activation_scratch)
                    assert scratch_bytes == (8 if arm == 'native' else 13) * max(expected) * 16 * 1536
                    return dict(row, activation_ns=activation_ns, chunk_widths=dict(widths), native_calls=native_calls,
                                scratch_allocations=allocations, scratch_bytes=scratch_bytes,
                                prefill_logits_sha256=first, logits_sha256=digest.hexdigest())

                yield call

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab):
        bench.main()


if __name__ == '__main__':
    main()
