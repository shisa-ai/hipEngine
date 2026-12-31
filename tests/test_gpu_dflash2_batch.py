"""Blocks of several requests drafted together, against each request alone."""

from dataclasses import replace

import numpy as np
import pytest

from hipengine.core.memory import free, host_array_ptr, malloc
from hipengine.generation.qwen4_dflash2 import narrow_products
from hipengine.kernels.hip_gfx1100.speculative.dflash2 import dflash2_top16_rows
from hipengine.kernels.hip_gfx1100.speculative.dflash_drafter import dflash_dense_bf16_to_f32
from hipengine.speculative.dflash2_batch import DFlash2BlockBatch
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter
from tests import test_gpu_dflash2_native_forward as native

pytestmark = native.pytestmark


@pytest.fixture(scope="module", params=("quantized", "narrow", "bf16"))
def drafters(request):
    """Five requests with contexts of different lengths, one longer than the window."""

    from hipengine.core.hip import get_hip_runtime

    rng, runtime, quantized = np.random.default_rng(5), get_hip_runtime(), request.param != "bf16"
    narrow = narrow_products("hip_gfx1151") if request.param == "narrow" else None
    config = replace(native._make_small_config(), block_size=8, selector_top_k=16, sliding_windows=(32, 32))
    first = DFlash2NativeDrafter(config, native._make_small_weights(rng), runtime=runtime, max_context_len=256,
                                 quantize_weights=quantized, several_blocks=True, narrow=narrow)
    assert DFlash2BlockBatch.supports(first) and bool(first._q4_mlp) is quantized
    assert bool(first._narrow) is (narrow is not None)
    several = [first, *(first.for_another_request() for _ in range(4))]
    try:
        for drafter, rows in zip(several, (0, 3, 40, 90, 17)):
            for at in range(0, rows, 8):
                count = min(8, rows - at)
                context = rng.standard_normal((count, config.hidden_size), dtype=np.float32) * 0.5
                drafter.append_projected_rows(native._to_bf16_bits(context), np.arange(at, at + count, dtype=np.int32))
        yield several, native._to_bf16_bits(rng.standard_normal((5, 8, config.hidden_size), dtype=np.float32)), rng
    finally:
        for drafter in reversed(several):
            drafter.close()


class _Head:
    """The embeddings are the test's rows, and the head is a random matrix."""

    def __init__(self, drafter, rng, rows):
        self.drafter, self.runtime, self.rows = drafter, drafter.runtime, rows
        weight = rng.standard_normal((drafter.vocab_size, drafter.hidden_size), dtype=np.float32) * 0.1
        self.buffers = [malloc(size, runtime=self.runtime) for size in (
            weight.nbytes // 2, 64 * drafter.vocab_size * 4)]
        self.put(self.buffers[0].ptr, native._to_bf16_bits(weight))

    def put(self, ptr, array):
        array = np.ascontiguousarray(array)
        self.runtime.device_synchronize()
        self.runtime.memcpy(ptr, host_array_ptr(array), array.nbytes, 1)

    def shortlist(self, hidden, rows, ids, values):
        d, (head, logits) = self.drafter, self.buffers
        dflash_dense_bf16_to_f32(hidden, head.ptr, logits.ptr, rows, d.hidden_size, d.vocab_size, library=d._lib1,
                                 runtime=self.runtime)
        dflash2_top16_rows(logits.ptr, ids, values, rows, d.vocab_size, 16, library=d._lib2, runtime=self.runtime)

    def close(self):
        for buffer in self.buffers:
            free(buffer, runtime=self.runtime)


def test_a_request_gets_the_same_drafts_alone_and_beside_others(drafters):
    several, rows, rng = drafters
    batch = DFlash2BlockBatch(several[2], 5, backend="hip_gfx1100")
    head = _Head(several[0], rng, rows)
    try:
        anchors = [3, 9, 100, 7, 55]
        alone = []
        for index, (drafter, anchor) in enumerate(zip(several, anchors)):
            hidden = drafter.forward(rows[index], np.arange(300, dtype=np.int32))
            logits = head.buffers[1].ptr
            dflash_dense_bf16_to_f32(hidden, head.buffers[0].ptr, logits, 7, drafter.hidden_size, drafter.vocab_size,
                                     library=drafter._lib1, runtime=drafter.runtime)
            alone.append(drafter.select(hidden, None, logits, np.array([anchor])))
        same = total = 0
        for order in ([0], [3, 1], [4, 2, 0], [1, 0, 3, 2, 4], [2]):
            before = [several[i].ctx_len for i in order]
            answers = batch.propose(
                [several[i] for i in order], [anchors[i] for i in order],
                embed=lambda out, blocks: head.put(out, rows[order]), shortlist=head.shortlist)
            assert [several[i].ctx_len for i in order] == before
            for i, (path, scores) in zip(order, answers, strict=True):
                assert np.abs(scores - alone[i][1]).max() < 0.05 * np.abs(alone[i][1]).max()
                same, total = same + int((path == alone[i][0]).sum()), total + 7
        assert same > 0.9 * total  # Wider kernels round differently, which decides close calls.
    finally:
        head.close()
        batch.close()
    assert not batch._buffers


def test_a_batch_refuses_what_it_cannot_draft_together(drafters):
    several, *_ = drafters
    batch = DFlash2BlockBatch(several[0], 2, backend="hip_gfx1100")
    call = dict(embed=lambda *_: None, shortlist=lambda *_: None)
    try:
        with pytest.raises(ValueError, match="room for 2"):
            batch.propose(several[:3], [1, 2, 3], **call)
        with pytest.raises(ValueError, match="twice"):
            batch.propose([several[1], several[1]], [1, 2], **call)
        with pytest.raises(ValueError, match="room for 2"):
            batch.propose(several[:2], [1], **call)
    finally:
        batch.close()
