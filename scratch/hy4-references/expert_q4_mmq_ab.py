"""Public Hy4 prefill A/B for the compact integer Q4_K gate/up candidate."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from expert_q4_mmq_screen import KERNELS, mmq, route_metadata
from hipengine.core.memory import DeviceMemoryArena
from hipengine.core.runtime import MemcpyKind
from hipengine.kernels.backends import hip_target_arch_environment
from hipengine.quant.gguf import GGMLQuantizationType as Q
from hipengine.runtime.hy4_runner import Hy4Session
from hipengine.runtime.hy4_weights import Hy4Weights
from scripts import hy4_ar_bench as bench

ENGINE = 'expert-q4-mmq-ab'
ARMS = ('fp32', 'mmq_k32')


class CompactGateUp:
    def __init__(self, library, stack):
        self.library, self.stack = library, stack
        self.scratch = {}

    def __call__(self, w, first, second, x, ids):
        a, (experts, n, k), codec, _ = w._device[first]
        b, shape, other_codec, _ = w._device[second]
        rows, lanes = ids.shape
        assert not w._closed and shape == (experts, n, k) and codec == other_codec == Q.Q4_K
        assert rows == 32 and x.shape == (rows, k) and x.dtype == np.float32 and k % 256 == n % 32 == 0
        rt = w.runtime
        key = (rows, lanes, experts, n, k)
        if key not in self.scratch:
            words = np.empty((ids.size, 2, n), dtype=np.uint16)
            sizes = (2 * rows * k, rows * (k // 128) * 144, 8 * ids.size,
                     8 * (experts + 1), 8 * (experts + 1), 8 * ids.size, words.nbytes)
            arena = DeviceMemoryArena.create(sum(sizes) + len(sizes) * 4096, runtime=rt)
            self.stack.callback(arena.close)
            self.scratch[key] = words, tuple(arena.allocate(size).ptr for size in sizes)
        words, (xp, d4, srcp, starts_p, padded_p, tile_p, yp) = self.scratch[key]
        order, source, starts, padded, tile_ids = route_metadata(ids, experts)
        bits = np.ascontiguousarray(x).view(np.uint32)
        bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
        for ptr, arr in ((xp, bf16), (srcp, source), (starts_p, starts),
                         (padded_p, padded), (tile_p, tile_ids)):
            rt.memcpy(ptr, arr.ctypes.data, arr.nbytes, MemcpyKind.HOST_TO_DEVICE)
        opts = dict(runtime=rt, library=self.library)
        mmq.gguf_q8_1_mmq_ds4_pack_bf16(xp, d4, rows, k, **opts)
        KERNELS[ARMS[1]](d4, srcp, starts_p, padded_p, tile_p, a, b, yp,
                         ids.size, k, n, n, experts, int(padded[-1]), **opts)
        rt.memcpy(words.ctypes.data, yp, words.nbytes, MemcpyKind.DEVICE_TO_HOST)
        compact = (words.astype(np.uint32) << 16).view(np.float32).transpose(1, 0, 2)
        restored = np.empty_like(compact, order='C')
        restored[:, order] = compact
        gate, up = restored.reshape(2, rows, lanes, n)
        return gate, up


def main():
    native, original, check_rows = bench.native, Hy4Weights.selected_pair, bench.checked_output

    @contextmanager
    def native_ab(args):
        native_args = SimpleNamespace(**{**vars(args), 'engine': 'hipengine'})
        with hip_target_arch_environment('gfx1151'):
            library = mmq.build_gguf_q4_k_q8_1_selected_prefill()
        with native(native_args) as generate, ExitStack() as stack:
            compact = CompactGateUp(library, stack)

            def call(tokens, outputs, mode):
                assert mode in ARMS
                counts = Counter()
                logit_count = 0
                digest = sha256()
                logits = Hy4Session._logits

                def pair(w, first, second, x, ids):
                    assert first.endswith('.ffn_gate_exps.weight') and second.endswith('.ffn_up_exps.weight')
                    full = ids.ndim == 2 and len(ids) == w.prefill_rows
                    counts['full' if full else 'other'] += 1
                    if full and mode == ARMS[1]:
                        counts['compact'] += 1
                        return compact(w, first, second, x, ids)
                    return original(w, first, second, x, ids)

                def observe(s, x):
                    nonlocal logit_count
                    out = logits(s, x)
                    assert np.isfinite(out).all()
                    logit_count += 1
                    digest.update(memoryview(out).cast('B'))
                    return out

                with patch.object(Hy4Weights, 'selected_pair', pair), patch.object(Hy4Session, '_logits', observe):
                    row = generate(tokens, outputs, mode)
                chunks, tail = divmod(len(tokens), row['prefill_rows'])
                assert row['prefill_rows'] == 32 and logit_count == outputs
                assert counts['full'] == chunks * 41 and counts['other'] == (outputs - 1 + bool(tail)) * 41
                assert counts['compact'] == (counts['full'] if mode == ARMS[1] else 0)
                return dict(row, full_gate_up_calls=counts['full'], other_gate_up_calls=counts['other'],
                            compact_gate_up_calls=counts['compact'], logits_sha256=digest.hexdigest())

            yield call

    def check(rows, compare_arms):
        assert compare_arms and all(row['logits_sha256'] for row in rows)
        check_rows(rows, False)

    with patch.dict(bench.AB_ARMS, {ENGINE: ARMS}), patch.object(bench, 'native', native_ab), \
         patch.object(bench, 'checked_output', check):
        bench.main()


if __name__ == '__main__':
    main()
