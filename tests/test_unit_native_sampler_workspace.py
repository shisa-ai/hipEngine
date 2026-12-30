"""Native sampler workspace reuses buffers and bounds request uploads."""

from __future__ import annotations

import ctypes

import numpy as np

from hipengine.core.memory import DeviceBuffer, host_array_ptr
from hipengine.generation.sampling import RowSamplingState
from hipengine.llm import SamplingParams
from hipengine.runtime import native_sampler as native_sampler_module
from hipengine.runtime.native_sampler import NativeSamplerWorkspace


class _FakeRuntime:
    def __init__(self) -> None:
        self.memory: dict[int, bytearray] = {}
        self.next_ptr = 0x100000
        self.live: dict[int, int] = {}
        self.allocated = 0
        self.freed = 0

    def malloc(self, nbytes: int) -> DeviceBuffer:
        ptr = self.next_ptr
        self.next_ptr += max(int(nbytes), 1) + 0x100
        self.live[ptr] = int(nbytes)
        self.allocated += 1
        return DeviceBuffer(ptr, int(nbytes))

    def free(self, buffer: DeviceBuffer) -> None:
        self.live.pop(buffer.ptr, None)
        self.freed += 1

    def write(self, ptr: int, data: bytes) -> None:
        self.memory[int(ptr)] = bytearray(data)

    def read(self, ptr: int, nbytes: int) -> bytes:
        stored = self.memory.get(int(ptr), bytearray())
        return bytes(stored[: int(nbytes)]).ljust(int(nbytes), b"\0")

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: object, stream: int = 0) -> None:
        self.write(dst, self.read(src, nbytes))

    def device_synchronize(self) -> None:
        pass

    def stream_synchronize(self, stream: int) -> None:
        pass


def _install_fake_sampler(monkeypatch) -> _FakeRuntime:
    runtime = _FakeRuntime()
    monkeypatch.setattr(
        native_sampler_module, "malloc",
        lambda nbytes, runtime=None: runtime.malloc(nbytes),
    )
    monkeypatch.setattr(
        native_sampler_module, "free",
        lambda buffer, runtime=None: runtime.free(buffer),
    )

    def copy_host_array(buffer, array, nbytes=None, *, runtime=None, **kwargs):
        count = int(nbytes) if nbytes is not None else int(np.asarray(array).nbytes)
        runtime.write(buffer.ptr, ctypes.string_at(int(host_array_ptr(array)), count))

    def copy_device_to_host(host_ptr, buffer, nbytes, *, runtime=None, **kwargs):
        ctypes.memmove(int(host_ptr), runtime.read(buffer.ptr, int(nbytes)), int(nbytes))

    monkeypatch.setattr(native_sampler_module, "copy_host_array_to_device", copy_host_array)
    monkeypatch.setattr(native_sampler_module, "copy_device_to_host", copy_device_to_host)
    monkeypatch.setattr(native_sampler_module, "apply_processors_inplace_f32_rows", lambda *a, **k: None)
    monkeypatch.setattr(native_sampler_module, "restore_processors_inplace_f32_rows", lambda *a, **k: None)
    monkeypatch.setattr(native_sampler_module, "fast_sampler_scratch_bytes", lambda rows, vocab: 64 * rows)

    def sample_sorted(logits_ptr, temperatures, top_p, min_p, seeds, out_indices, out_logprobs,
                      retained, rows, vocab, *, out_indices_i64_ptr=None,
                      out_values_f32_ptr=None, **kwargs):
        ids = np.arange(rows, dtype=np.int32)
        runtime.write(out_indices, ids.tobytes())
        runtime.write(out_logprobs, np.full(rows, -0.5, dtype=np.float32).tobytes())
        runtime.write(retained, np.full(rows, 1, dtype=np.int32).tobytes())
        if out_indices_i64_ptr is not None:
            runtime.write(out_indices_i64_ptr, ids.astype(np.int64).tobytes())
        if out_values_f32_ptr is not None:
            runtime.write(out_values_f32_ptr, np.zeros(rows, dtype=np.float32).tobytes())

    monkeypatch.setattr(native_sampler_module, "sample_sorted_f32_rows_i32", sample_sorted)
    return runtime


def test_distinct_history_and_seeds_do_not_retain_obsolete_allocations(monkeypatch) -> None:
    runtime = _install_fake_sampler(monkeypatch)
    workspace = NativeSamplerWorkspace(
        runtime=runtime, vocab_size=1024, sampler_library=object(),
    )
    for count in range(1, 257):
        state = RowSamplingState(seed=count, prompt_tokens=tuple(range(count)))
        params = SamplingParams(
            temperature=0.7, top_p=0.95, frequency_penalty=0.1, seed=count,
        )
        workspace.sample(0x200000, params, state)
    # Geometric growth plus cache pruning keeps the live footprint small
    # instead of retaining one superseded buffer per history growth step.
    assert len(runtime.live) < 100
    assert sum(runtime.live.values()) < 64 * 1024
    assert len(workspace._cached_uploads) <= 64
    assert workspace._cached_upload_bytes <= 1 << 20
    assert runtime.allocated < 400
    assert runtime.freed > 200
    workspace.close()
    assert not runtime.live


def test_named_buffer_growth_is_geometric_and_releases_old_buffers(monkeypatch) -> None:
    runtime = _install_fake_sampler(monkeypatch)
    workspace = NativeSamplerWorkspace(
        runtime=runtime, vocab_size=64, sampler_library=object(),
    )
    previous = None
    for count in range(1, 2049):
        buffer = workspace._buffer("history_ids_i32", count * 4)
        if previous is not None and buffer is not previous:
            assert buffer.nbytes >= previous.nbytes * 2
        previous = buffer
    workspace._release_retired()
    assert len(runtime.live) == 1
    assert runtime.allocated < 20
    workspace.close()
    assert not runtime.live
