"""Public Hy4 A/B for the three-plane tiled attention Q-B candidate."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_mmq_prefill as mmq
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'q8-qb-mmq-ab'
ARMS = ('fp32', 'd4x3_tile64')


def main():
    native, original, check_rows = bench.native, Hy4Weights.linear, bench.checked_output

    @contextmanager
    def native_ab(args):
        # Both arms use the shipping schedule except for the projection below.
        with hip_target_arch_environment('gfx1151'):
            library = mmq.build_gguf_q8_0_mmq_prefill()
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        with native(native_args) as generate, ExitStack() as stack:
            workspace = None

            def call(tokens, outputs, mode):
                nonlocal workspace
                assert mode in ARMS
                eligible, candidate = Counter(), Counter()

                def project(w, name, x, indices=None):
                    nonlocal workspace
                    if (indices is not None or x.ndim != 2 or len(x) != w.prefill_rows
                            or not name.endswith('.attn_q_b.weight')):
                        return original(w, name, x, indices)
                    dev = w._device.get(name)
                    if dev is None or dev[2] != Q.Q8_0 or len(dev[1]) != 2:
                        return original(w, name, x, indices)
                    ptr, (n, k), _, _ = dev
                    rows = len(x)
                    assert (not w._closed and rows == 32 and x.shape == (rows, k)
                            and k % 256 == n % 16 == 0
                            and x.size <= w._max_input and rows * n <= w._max_output)
                    geometry = f'{k}x{n}'
                    eligible[geometry] += 1
                    if mode == 'fp32':
                        return original(w, name, x, indices)
                    candidate[geometry] += 1
                    rt = w.runtime
                    if workspace is None:
                        pack_bytes = mmq.q8_mmq_d4x3_nbytes(rows, k)
                        arena = DeviceMemoryArena.create(pack_bytes + 4 * w._max_output + 12288, runtime=rt)
                        stack.callback(arena.close)
                        workspace = (k, *(arena.allocate(size).ptr
                                          for size in (pack_bytes, 4, 4 * w._max_output)))
                    packed_k, d4, count, risk_indices = workspace
                    assert packed_k == k
                    x = np.ascontiguousarray(x, dtype=np.float32)
                    out = np.empty((rows, n), dtype=np.float32)
                    opts = dict(runtime=rt, library=library)
                    rt.memcpy(w._input, x.ctypes.data, x.nbytes, MemcpyKind.HOST_TO_DEVICE)
                    mmq.gguf_q8_0_mmq128_quantize_f32_d4x3(w._input, d4, rows, k, **opts)
                    rt.memset_async(count, 0, 4, 0)
                    mmq.gguf_q8_0_mmq128_tile_raw_vec4_q8_1_d4x3_guarded_f32_f32_out(
                        d4, ptr, w._output, count, risk_indices, rows * n, 0.0, rows, k, n,
                        _tile='64x64', **opts)
                    mmq.gguf_q8_0_mmq128_sparse_exact_correct_f32(
                        w._input, ptr, w._output, count, risk_indices, rows * n, rows, k, n, **opts)
                    rt.memcpy(out.ctypes.data, w._output, out.nbytes, MemcpyKind.DEVICE_TO_HOST)
                    return out

                digest = sha256()
                logits = Hy4Session._logits
                projections = 0

                def observe(session, x):
                    nonlocal projections
                    result = logits(session, x)
                    assert np.isfinite(result).all()
                    digest.update(memoryview(result).cast('B'))
                    projections += 1
                    return result

                with patch.object(Hy4Weights, 'linear', project), patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, mode)
                assert projections == outputs
                chunks = len(tokens) // row['prefill_rows']
                assert chunks and eligible == {'1024x8192': 12 * chunks, '1024x16384': 30 * chunks}
                assert candidate == (eligible if mode == ARMS[1] else {})
                return dict(row, eligible=dict(eligible), candidate=dict(candidate),
                            logits_sha256=digest.hexdigest())

            yield call

    def check(rows, compare_arms):
        assert compare_arms and all(row['logits_sha256'] for row in rows)
        # Expect per-arm replay, not cross-arm logit identity.
        check_rows(rows, False)

    # Let the outer harness balance and label arms, while the inner native
    # helper keeps all shipping dispatch settings and bypasses legacy switches.
    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab), \
         patch.object(bench, 'checked_output', check):
        bench.main()


if __name__ == '__main__':
    main()
