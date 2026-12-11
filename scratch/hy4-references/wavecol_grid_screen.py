"""Compare paired expert grid ordering on real Hy4 gate/up and down operands."""
from hashlib import sha256
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np

from hipengine.core.runtime import MemcpyKind
from hipengine.quant.gguf import GGMLQuantizationType as Q
import wavecol_workgroup_screen as replay

TILES = (0, 8, 32)


def measure(w, names, x, ids):
    mats = [w._device[name] for name in names]
    _, (experts, n, k), codec, _ = mats[0]
    assert codec == Q.Q4_K and all(m[1:3] == mats[0][1:3] for m in mats)
    x = np.ascontiguousarray(x, dtype=np.float32)
    rows, x_rows = w._selected_geometry(names[0], mats[0][1], x, ids)
    outputs = {tile: np.empty((len(names), rows, n), dtype=np.float32) for tile in TILES}
    assert x.size <= w._max_input and outputs[0].size <= w._max_output
    rt = w.runtime

    def run(tile):
        rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
        launch, opts = w._stage_expert_routes(codec, n, ids)
        assert launch is w._pair_rows and 0 < opts['pair_count'] < rows
        dest = outputs[tile]
        for i, (ptr, _, _, _) in enumerate(mats):
            launch(w._input, w._indices, ptr, w._output + i * dest[0].nbytes,
                   x_rows, rows, experts, k, n, column_tile=tile, runtime=rt,
                   library=w._libraries[codec], **opts)
        rt.memcpy(dest.ctypes.data, w._output, dest.nbytes, MemcpyKind.DEVICE_TO_HOST)
        return opts['pair_count']

    pairs = run(0)
    assert np.isfinite(outputs[0]).all()
    expected = outputs[0].copy().view('u4')
    for tile in TILES[1:]:
        assert run(tile) == pairs
        np.testing.assert_array_equal(outputs[tile].view('u4'), expected)
    samples = {tile: [] for tile in TILES}
    for i in range(replay.REPEATS):
        shift = (i // 2) % len(TILES)
        order = TILES[shift:] + TILES[:shift]
        for tile in order if i % 2 == 0 else order[::-1]:
            start = perf_counter_ns()
            count = run(tile)
            samples[tile].append(perf_counter_ns() - start)
            assert count == pairs
            np.testing.assert_array_equal(outputs[tile].view('u4'), expected)
    return dict(rows=rows, x_rows=x_rows, pairs=pairs, n=n, k=k, exact=True,
                output_sha256=sha256(expected.tobytes()).hexdigest(), samples_ns=samples,
                speedup={tile: median(samples[0]) / median(samples[tile]) for tile in TILES[1:]})


if __name__ == '__main__':
    with patch.multiple(replay, measure=measure, THREADS=TILES, __doc__=__doc__):
        replay.main()
