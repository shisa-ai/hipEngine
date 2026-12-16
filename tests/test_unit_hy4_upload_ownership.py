"""An asynchronous Hy4 upload must retain its bytes until the stream consumes it."""
import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.runtime import hy4_attention, hy4_device


class DelayedCopies:
    """An idle stream: async copies don't read their sources until a fence."""

    def __init__(self):
        self.next_device = 1 << 34
        self.owners = {}
        self.pending = []
        self.received = {}
        self.fences = 0

    def malloc(self, nbytes):
        ptr = self.next_device
        self.next_device += nbytes + 256
        return ptr

    def free(self, ptr):
        self.stream_synchronize(0)

    def host_register(self, ptr, nbytes):
        pass  # Also exercise the original registered-NumPy ring in the RED run.

    def host_malloc(self, nbytes):
        owner = ctypes.create_string_buffer(nbytes)
        ptr = ctypes.addressof(owner)
        self.owners[ptr] = owner
        return ptr

    def host_free(self, ptr):
        size = ctypes.sizeof(self.owners[ptr])
        assert not any(ptr <= src < ptr + size for _, src, _ in self.pending)
        del self.owners[ptr]

    def memcpy_async(self, dst, src, nbytes, kind, stream):
        assert stream == 0
        self.pending.append((dst, src, nbytes))

    def memcpy(self, dst, src, nbytes, kind):
        self.stream_synchronize(0)
        self.received[dst] = ctypes.string_at(src, nbytes)

    def stream_synchronize(self, stream):
        assert stream == 0
        self.fences += 1
        for dst, src, size in self.pending:
            self.received[dst] = ctypes.string_at(src, size)
        self.pending.clear()


@pytest.fixture
def make_session(monkeypatch):
    rt = DelayedCopies()
    monkeypatch.setattr(hy4_device, 'get_rocblas', lambda: None)
    monkeypatch.setattr(hy4_device, 'device_constants', lambda *args: None)
    monkeypatch.setattr(hy4_attention, '_PINNED', {})
    monkeypatch.setattr(hy4_attention, '_PINNED_GRAVEYARD', [])
    cfg = SimpleNamespace(context=8, indexed=(False,), sliding=(False,), heads=(1,), hidden=16, hc=2,
                          kv_rank=16, rope=2, qk=16, q_rank=8, value=16, window=8, pool=2, experts=4,
                          latent=16, expert_ff=16, shared=1, dense_ff=16, index_key=16, top_k=2, vocab=32,
                          rope_base=1000., swa_rope_base=1000., engram=SimpleNamespace(width=16, columns=2))
    weights = SimpleNamespace(runtime=rt, _expert_grouped_i8=None, _head_grouped_i8=None)
    sessions = []

    def make():
        s = hy4_device.Hy4DeviceSession(cfg, weights, None, 8, rows=8)
        sessions.append(s)
        return s

    yield rt, make
    for s in sessions:
        s.close()
    assert not rt.owners


def test_pending_uploads_survive_chunk_handoff_and_ring_wrap(make_session):
    rt, make = make_session
    s = make()
    # Six expert-plan uploads followed by eight new head-plan uploads, then
    # Engram rows. The caller can enqueue the next chunk without requesting logits.
    sizes = [2944] * 3 + [47104] * 3 + [256] * 3 + [4096] * 5 + [196608] + [262144] * 18
    expected = {}
    for i, size in enumerate(sizes, 1):
        data = np.full(size * 2, i, dtype=np.uint8)[::2]
        dst = i << 24
        expected[dst] = data.tobytes()
        s._stage(data, dst)
        data.fill(0)  # The caller no longer owns an in-flight transfer.
    s.close()  # Closing after a partial forward must drain pending uploads.
    assert {d: rt.received[d] for d in expected} == expected


def test_interleaved_device_sessions_do_not_share_live_host_bytes(make_session):
    rt, make = make_session
    a, b = make(), make()
    d1, d2 = 1 << 29, 2 << 29
    a._stage(np.array([17], dtype=np.int32), d1)
    b._stage(np.array([93], dtype=np.int32), d2)
    rt.stream_synchronize(0)
    assert rt.received[d1] == np.int32(17).tobytes()
    assert rt.received[d2] == np.int32(93).tobytes()
