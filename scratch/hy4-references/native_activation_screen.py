"""Compare two fused CPU pointwise passes plus NumPy exp with Hy4 activation."""
import ctypes as ct
from pathlib import Path
from statistics import geometric_mean, median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

import tiled_activation_screen as replay
from expert_activation_screen import reuse
from threaded_activation_screen import digest

ARMS = ('numpy', 'native')
REPEATS = 16
COMPILE_FLAGS = ('-O3', '-march=znver5', '-fno-fast-math', '-ffp-contract=off', '-shared', '-fPIC')


def load(path):
    lib = ct.CDLL(path)
    for fn in (lib.hy4_activation_prepare, lib.hy4_activation_finish):
        fn.argtypes = [ct.c_size_t, ct.c_float, ct.c_void_p, ct.c_void_p, ct.c_void_p]
        fn.restype = None

    def run(gate, up, limit, out, exponent):
        n = gate.size
        lib.hy4_activation_prepare(n, limit, gate.ctypes.data, out.ctypes.data, exponent.ctypes.data)
        np.exp(exponent, out=exponent)
        lib.hy4_activation_finish(n, limit, up.ctypes.data, exponent.ctypes.data, out.ctypes.data)
        return out

    return run


def make_measure(native):
    def measure(gate, up, limit, expected):
        assert gate.shape == up.shape == expected.shape == (32, 16, 1536)
        assert all(a.dtype == np.float32 and a.flags.c_contiguous for a in (gate, up, expected))
        assert np.isfinite(gate).all() and np.isfinite(up).all() and np.isfinite(expected).all()
        assert np.isfinite(limit) and limit > 0
        original = digest(gate, up)
        scratch = [np.empty(gate.shape, dtype=d) for d in (np.float32,) * 3 + (np.bool_,)]
        out, exponent = np.empty_like(gate), np.empty_like(gate)
        calls = dict(numpy=lambda: reuse(gate, up, limit, *scratch, use_where=True),
                     native=lambda: native(gate, up, limit, out, exponent))
        for call in calls.values():
            np.testing.assert_array_equal(call().view('u4'), expected.view('u4'))
        samples = {arm: [] for arm in ARMS}
        for i in range(REPEATS):
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                start = perf_counter_ns()
                result = calls[arm]()
                samples[arm].append(perf_counter_ns() - start)
                np.testing.assert_array_equal(result.view('u4'), expected.view('u4'))
        assert digest(gate, up) == original
        return dict(shape=gate.shape, limit=limit, samples_ns=samples, operands_sha256=original,
                    output_sha256=digest(expected))
    return measure


def summarize(rows, controls):
    assert len(controls) == 2
    cases = {(name, pos, layer) for name in controls for pos in replay.POSITIONS for layer in replay.LAYERS}
    assert len(rows) == len(cases) == 18
    assert {(r['case'], r['position'], r['layer']) for r in rows} == cases
    ratios = []
    for row in rows:
        assert tuple(row['shape']) == (32, 16, 1536)
        for field in ('operands_sha256', 'output_sha256'):
            assert len(bytes.fromhex(row[field])) == 32
        samples = row['samples_ns']
        assert set(samples) == set(ARMS)
        assert all(len(v) == REPEATS and all(isinstance(t, int) and t > 0 for t in v) for v in samples.values())
        ratios.append(median(samples['numpy']) / median(samples['native']))
    return dict(exact_rows=len(rows), speedup=geometric_mean(ratios), wins=sum(r > 1 for r in ratios),
                min_speedup=min(ratios), max_speedup=max(ratios))


def edge_check(native):
    # Odd length exercises a native vector loop's scalar remainder as well.
    rng = np.random.default_rng(22)
    gate, up = rng.standard_normal((2, 65539), dtype=np.float32)
    edge = [-np.finfo(np.float32).max, -120, -103, -7, -0., 0., 7, 120, np.finfo(np.float32).max]
    gate[:len(edge) ** 2] = np.repeat(edge, len(edge))
    up[:len(edge) ** 2] = np.tile(edge, len(edge))
    want = reuse(gate, up, 7., *[np.empty_like(gate) for _ in range(3)],
                 np.empty_like(gate, dtype=np.bool_), use_where=True)
    got = native(gate, up, 7., np.empty_like(gate), np.empty_like(gate))
    np.testing.assert_array_equal(got.view('u4'), want.view('u4'))


def main():
    src = Path(__file__).with_name('native_activation.c')
    with TemporaryDirectory(prefix='hy4-native-activation-') as tmp:
        lib = str(Path(tmp) / 'activation.so')
        subprocess.run(['cc', *COMPILE_FLAGS, str(src), '-o', lib], check=True)
        native = load(lib)
        edge_check(native)
        with patch.multiple(replay, measure=make_measure(native), summarize=summarize, __doc__=__doc__):
            replay.main()


if __name__ == '__main__':
    main()
