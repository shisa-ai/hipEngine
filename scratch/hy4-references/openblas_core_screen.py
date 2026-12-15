"""Capture Hy4 attention operands and replay them under separate OpenBLAS kernels."""
import argparse
import ctypes
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine.kernels.cpu_reference.hy4 import mla_attend
import threaded_mla_screen as capture

CORES = ('SkylakeX', 'Haswell')
REPEATS = 12


def collect(calls, attend, _pool2, _pool4, *, directory):
    q = np.stack([args[0] for args in calls])
    _, keys, latent, sinks, scale = calls[-1]
    lengths = np.array([len(args[1]) for args in calls])
    assert np.array_equal(lengths, np.arange(len(keys) - len(q) + 1, len(keys) + 1))
    assert all(k.ctypes.data == keys.ctypes.data and v.ctypes.data == latent.ctypes.data
               and b is sinks and s == scale for _, k, v, b, s in calls)
    assert latent.strides == keys.strides and latent.ctypes.data == keys.ctypes.data
    out = np.stack([attend(*args) for args in calls])
    assert np.isfinite(out).all()
    name = f'operands-{len(list(directory.glob("operands-*.npz"))):02d}.npz'
    np.savez(directory / name, q=q, keys=keys, lengths=lengths, sinks=sinks, scale=scale,
             rank=latent.shape[1], expected=out)
    return dict(file=name, heads=q.shape[1], lengths=lengths.tolist(),
                input_sha256=sha256(q.tobytes() + keys.tobytes()).hexdigest(),
                output_sha256=sha256(out.tobytes()).hexdigest(), speedup={})


def selected_core():
    path, = Path(np.__file__).resolve().parent.parent.glob('numpy.libs/libscipy_openblas64*.so')
    lib = ctypes.CDLL(str(path))
    fn = lib.scipy_openblas_get_corename64_
    fn.restype = ctypes.c_char_p
    return fn().decode()


def replay(directory, core, output):
    assert selected_core() == core
    data = json.loads((directory / 'capture.json').read_bytes())
    results = []
    for row in data['rows']:
        with np.load(directory / row['file'], allow_pickle=False) as archive:
            q, keys, lengths, sinks, scale, rank, expected = (archive[k] for k in (
                'q', 'keys', 'lengths', 'sinks', 'scale', 'rank', 'expected'))
        assert sha256(q.tobytes() + keys.tobytes()).hexdigest() == row['input_sha256']
        assert sha256(expected.tobytes()).hexdigest() == row['output_sha256']
        operands = [(x, keys[:n], keys[:n, :int(rank)], sinks, scale[()]) for x, n in zip(q, lengths, strict=True)]
        out = np.empty_like(expected)

        def run():
            for j, args in enumerate(operands):
                out[j] = mla_attend(*args)

        run()
        assert np.isfinite(out).all()
        correct = out.copy()
        samples = []
        for _ in range(REPEATS):
            start = perf_counter_ns()
            run()
            samples.append(perf_counter_ns() - start)
            np.testing.assert_array_equal(out.view('u4'), correct.view('u4'))
        delta = correct.astype(np.float64) - expected
        results.append(dict(case=row['case'], depth=row['depth'], layer=row['layer'],
                            output_sha256=sha256(correct.tobytes()).hexdigest(), samples_ns=samples,
                            max_abs=float(np.max(np.abs(delta)))))
    output.write_text(json.dumps(dict(core=core, rows=results), allow_nan=False) + '\n')


def sweep(directory, output):
    runs = []
    for i, core in enumerate((*CORES, *CORES[::-1])):
        path = directory / f'replay-{i}.json'
        subprocess.run([sys.executable, __file__, 'replay', str(directory), core, str(path)],
                       env={**os.environ, 'OPENBLAS_CORETYPE': core,
                            'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}, check=True)
        runs.append(json.loads(path.read_bytes()))
    output.write_text(json.dumps(runs, allow_nan=False) + '\n')


if __name__ == '__main__':
    if sys.argv[1:2] == ['capture']:
        sys.argv.pop(1)
        directory = Path(sys.argv[-1]).resolve().parent
        assert selected_core() == CORES[0]
        with patch.multiple(capture, measure=partial(collect, directory=directory), __doc__=__doc__):
            capture.main()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        commands = parser.add_subparsers(dest='mode', required=True)
        for mode in ('sweep', 'replay'):
            command = commands.add_parser(mode)
            command.add_argument('directory', type=Path)
            if mode == 'replay':
                command.add_argument('core', choices=CORES)
            command.add_argument('output', type=Path)
        args = parser.parse_args()
        if args.mode == 'sweep':
            sweep(args.directory, args.output)
        else:
            replay(args.directory, args.core, args.output)
