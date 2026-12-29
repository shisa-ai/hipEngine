"""Bounded sliding-window draft KV for the native DFlash2 drafter."""
from types import SimpleNamespace

import ctypes

import numpy as np
import pytest

from hipengine.core.memory import DeviceBuffer
from hipengine.speculative import dflash2_native as native_module
from hipengine.speculative.dflash2_native import DFlash2NativeDrafter


def _draft(window=4, context=200, chunk=3, block=3, layers=2, kv_features=1):
    d = object.__new__(DFlash2NativeDrafter)
    d.sliding_window = window
    d.max_context_len = context
    d._context_chunk = chunk
    d.block_size = block
    d.hidden_size = 1
    d.kv_features = kv_features
    d.num_layers = layers
    d._kv_capacity = DFlash2NativeDrafter.kv_capacity(context, window, chunk, block)
    d._kv_start = 0
    d.ctx_len = 0
    k_arrays = [np.zeros(d._kv_capacity * kv_features * 4, dtype=np.uint8) for _ in range(layers)]
    v_arrays = [np.zeros(d._kv_capacity * kv_features * 2, dtype=np.uint8) for _ in range(layers)]
    d.ctx_k = [DeviceBuffer(a.ctypes.data, a.nbytes) for a in k_arrays]
    d.ctx_v = [DeviceBuffer(a.ctypes.data, a.nbytes) for a in v_arrays]

    def copy(dst, src, count, kind):
        assert dst + count <= src or src + count <= dst
        ctypes.memmove(dst, src, count)

    d.runtime = SimpleNamespace(memcpy=copy)
    return d, k_arrays, v_arrays


class _Weights:
    """Counts what is allocated, by address."""

    def __init__(self, monkeypatch, room=10**9):
        self.live, self.next, self.room = {}, 1000, room
        self.fail_in = 0  # The how manieth allocation from now on fails.
        monkeypatch.setattr(native_module, "malloc", self.malloc)
        monkeypatch.setattr(native_module, "free", lambda buffer, *, runtime: self.live.pop(buffer.ptr))

    def malloc(self, nbytes, *, runtime):
        self.fail_in -= 1
        if nbytes + sum(self.live.values()) > self.room or self.fail_in == 0:
            raise MemoryError("no room")
        self.next += 1
        self.live[self.next] = nbytes
        return DeviceBuffer(self.next, nbytes)

    def lender(self):
        d, _k, _v = _draft(chunk=DFlash2NativeDrafter._context_chunk_size(8000, 3), context=8000)
        d._rope_max = 10
        d.config = SimpleNamespace(target_hidden_concat_size=2)
        d.head_dim, d.rope_theta = 2, 1e4
        d._staged_h2d = lambda ptr, table: None
        d._bufs = [self.malloc(5000, runtime=None)]
        d.wdev = {"fc.weight": d._bufs[0].ptr}
        d.cos_table, d.sin_table = d._upload_rope(10)
        return d


def test_requests_share_weights_and_scratch_but_not_their_context(monkeypatch):
    memory = _Weights(monkeypatch)
    lender = memory.lender()
    one, two = lender.for_another_request(), lender.for_another_request()
    context = (lender._kv_capacity + lender.block_size) * 6 * lender.num_layers
    assert sum(b.nbytes for b in one._bufs) == sum(b.nbytes for b in two._bufs) == context
    assert one.wdev is two.wdev and one._tap_concat is two._tap_concat is not None
    assert one._ctx_k_proj is two._ctx_k_proj is not None
    assert not {b.ptr for b in (*one.ctx_k, *one.ctx_v)} & {b.ptr for b in (*two.ctx_k, *two.ctx_v)}
    one.skip_to(30)
    assert (one.ctx_len, two.ctx_len, lender.ctx_len) == (30, 0, 0)

    # A longer context for one leaves the tables that another one reads.
    before = two.cos_table
    assert one.grow_context(9000) and one.max_context_len == 9000 and one.cos_table != before
    assert two.cos_table == before and before in memory.live
    assert lender.for_another_request().cos_table == one.cos_table
    # It then has room for the next ones: a table per request would add up.
    assert one.grow_context(9001) and one.grow_context(12000)
    held = len(memory.live)
    assert two.grow_context(12000) and two.cos_table == one.cos_table
    assert len(memory.live) == held


def test_the_weights_go_with_the_last_drafter_that_uses_them(monkeypatch):
    memory = _Weights(monkeypatch)
    lender = memory.lender()
    one, two = lender.for_another_request(), lender.for_another_request()
    one.close()
    one.close()  # Closing twice counts once.
    assert lender.wdev["fc.weight"] in memory.live
    lender.close()
    with pytest.raises(RuntimeError, match="closed"):
        two.for_another_request()
    assert lender.wdev["fc.weight"] in memory.live  # ``two`` still drafts with them.
    two.close()
    assert not memory.live


def test_a_context_that_does_not_fit_leaves_nothing_behind(monkeypatch):
    memory = _Weights(monkeypatch)
    lender = memory.lender()
    lender.for_another_request().close()
    held = dict(memory.live)
    memory.room = sum(held.values()) + 100
    with pytest.raises(MemoryError):
        lender.for_another_request()
    assert memory.live == held and lender._lent == 0


def test_whichever_allocation_for_a_request_fails_the_next_try_is_complete(monkeypatch):
    memory = _Weights(monkeypatch)
    wanted = ("_ctx_k_proj", "_tap_concat", "_tap_fc")
    for failing in range(1, 100):
        lender = memory.lender()
        memory.fail_in = failing
        try:
            lender.for_another_request()
        except MemoryError:
            memory.fail_in = 0
            assert lender._lent == 0
            other = lender.for_another_request()
            assert all(getattr(other, name).ptr in memory.live for name in wanted)
            other.close(), lender.close()
            assert not memory.live
        else:
            break
    assert failing == len(wanted) + 2 * lender.num_layers + 1


def test_longer_tables_that_do_not_fit_leave_the_old_ones(monkeypatch):
    memory = _Weights(monkeypatch)
    lender = memory.lender()
    for failing in (1, 2):
        held, tables = dict(memory.live), (lender.cos_table, lender.sin_table)
        memory.fail_in = failing
        with pytest.raises(MemoryError):
            lender.grow_context(9000)
        assert memory.live == held and (lender.cos_table, lender.sin_table) == tables
    assert lender.grow_context(9000) and lender.cos_table != tables[0]


def test_a_drafter_that_cannot_be_loaded_gives_everything_back(monkeypatch):
    memory = _Weights(monkeypatch)
    monkeypatch.setattr(native_module, "build_dflash2", lambda **kwargs: None)
    monkeypatch.setattr(native_module, "build_dflash_drafter", lambda **kwargs: None)
    monkeypatch.setattr(DFlash2NativeDrafter, "_staged_h2d", lambda self, ptr, array: None)
    config = SimpleNamespace(
        is_dflash2=True, hidden_size=8, num_hidden_layers=2, intermediate_size=16, head_dim=4,
        num_attention_heads=2, num_key_value_heads=1, conv_group_size=2, block_size=8, selector_rank=2,
        selector_top_k=2, sliding_windows=(16,), rope_theta=1e4, rms_norm_eps=1e-6, vocab_size=32)
    weights = {f"layers.{layer}.self_attn.k_proj.weight": np.zeros((4, 8), np.float32) for layer in range(2)}

    def load():
        return DFlash2NativeDrafter(
            config, weights, runtime=SimpleNamespace(), max_context_len=64, quantize_weights=False)

    load().close()
    needed = memory.next - 1000
    assert not memory.live and needed > 20
    for failing in range(1, needed + 1):
        memory.fail_in = failing
        with pytest.raises(MemoryError):
            load()
        assert not memory.live


def test_kv_capacity_is_window_bounded():
    assert DFlash2NativeDrafter.kv_capacity(131072, 2048, 1024, 8) == 7168
    assert DFlash2NativeDrafter.kv_capacity(7169, 2048, 1024, 8) == 7168
    assert DFlash2NativeDrafter.kv_capacity(7168, 2048, 1024, 8) == 7168
    assert DFlash2NativeDrafter.kv_capacity(4096, 2048, 1024, 8) == 4096
    assert DFlash2NativeDrafter.kv_capacity(12345, 0, 1024, 16) == 12345


def test_compact_on_append_and_reject_tail():
    d, k_arrays, v_arrays = _draft()
    assert d._kv_capacity < d.max_context_len
    k_row = d.kv_features * 4
    v_row = d.kv_features * 2
    for pos in range(0, 150, 3):
        base = d._reserve(3)
        assert base == d.ctx_len - d._kv_start
        for i, (ka, va) in enumerate(zip(k_arrays, v_arrays, strict=True)):
            for absolute in range(max(d._kv_start, pos - d.sliding_window), pos):
                row = absolute - d._kv_start
                np.testing.assert_array_equal(
                    ka[row * k_row:(row + 1) * k_row],
                    np.full(k_row, (absolute + i) & 0xFF, dtype=np.uint8),
                )
                np.testing.assert_array_equal(
                    va[row * v_row:(row + 1) * v_row],
                    np.full(v_row, (absolute + i) & 0xFF, dtype=np.uint8),
                )
            for row, absolute in enumerate(range(pos, pos + 3)):
                ka[(base + row) * k_row:(base + row + 1) * k_row] = (absolute + i) & 0xFF
                va[(base + row) * v_row:(base + row + 1) * v_row] = (absolute + i) & 0xFF
        d.ctx_len += 3
    assert d._kv_start > 0
    assert d.can_resume(d.ctx_len - 3)
    assert not d.can_resume(d._kv_start + 1)
    with pytest.raises(ValueError, match='evicted'):
        d.truncate(d._kv_start + 1)
    d.truncate(0)
    assert d._reserve(1) == 0


def test_append_chunks_and_compacts():
    d, _k, _v = _draft(chunk=3, block=3, context=60)
    calls = []

    def write(proj_src_ptr, positions_i32, rows, physical_base):
        calls.append((proj_src_ptr, positions_i32.copy(), rows, physical_base))

    d._write_ctx_kv = write
    positions = np.arange(20, dtype=np.int32)
    d._append_ctx_kv(1000, positions, 20)
    assert d.ctx_len == 20
    assert [c[2] for c in calls] == [3, 3, 3, 3, 3, 3, 2]
    offset = 0
    for c in calls:
        assert np.array_equal(c[1], positions[offset:offset + c[2]])
        offset += c[2]
    assert offset == 20
    assert [c[0] for c in calls] == [1000 + i * 3 * 2 for i in range(6)] + [1000 + 18 * 2]
    assert calls[-1][3] + calls[-1][2] <= d._kv_capacity
    # The last chunk starts after compaction and still has the live window.
    assert d._kv_start > 0
    assert d.ctx_len - d._kv_start >= d.sliding_window


def test_append_rejects_overflow_and_short_positions():
    d, _k, _v = _draft(context=5, chunk=2)
    with pytest.raises(ValueError, match='capacity'):
        d._append_ctx_kv(0, np.arange(6, dtype=np.int32), 6)
    with pytest.raises(ValueError, match='positions'):
        d._append_ctx_kv(0, np.arange(2, dtype=np.int32), 3)
