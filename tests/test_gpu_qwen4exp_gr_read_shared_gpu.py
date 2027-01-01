"""Qwen 4's decode read finishes while other work holds a part of the GPU.

A kernel may not wait for workgroups of its own launch that have not started. They start when there is room, and another
queue or another process can hold that room for any time. One wave is enough to stop a launch that needs the whole GPU.
The launch may need less: the kernel this was written for took all of gfx1151 but half of a W7900, where it stopped beside
more than 1536 waves. So the other work here holds three quarters of the GPU.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes
import time
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_gpu_gguf_k_gemv import make_q8_0_weight

OCCUPANT = """
#include <hip/hip_runtime.h>
// Holds its waves until the host says otherwise, or for some seconds if it never does.
__global__ void occupy(const unsigned int* release, unsigned int* started) {
  if (threadIdx.x == 0) __hip_atomic_store(started, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  for (int i = 0; i < 6000000; ++i) {
    if (__hip_atomic_load(release, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM)) break;
    __builtin_amdgcn_s_sleep(127);
  }
}
extern "C" int launch_occupant(const unsigned int* release, unsigned int* started, hipStream_t stream) {
  int pairs = 0;  // Of compute units, with 4 SIMDs of 16 waves.
  const hipError_t status = hipDeviceGetAttribute(&pairs, hipDeviceAttributeMultiprocessorCount, 0);
  if (status != hipSuccess) return static_cast<int>(status);
  occupy<<<pairs * 48, 32, 0, stream>>>(release, started);
  return static_cast<int>(hipGetLastError());
}
"""
HIDDEN, RANK, BRANCHES = 2048, 256, 4


def _hip_available() -> bool:
    try:
        ctypes.CDLL("libamdhip64.so")
    except OSError:
        return False
    return True


pytestmark = pytest.mark.skipif(not _hip_available(), reason="requires ROCm")


def done(what, seconds=5.0) -> bool:
    end = time.monotonic() + seconds
    while not what() and time.monotonic() < end:
        time.sleep(0.001)
    return bool(what())


@contextmanager
def occupied(runtime, folder, ordinary):
    """Waves stay on three quarters of the GPU. Gives a stream where ``ordinary`` work runs beside it, and two questions about both."""
    from hipengine.core.build import build_hip

    source = folder / "occupant.hip"
    source.write_text(OCCUPANT)
    library = build_hip(sources=[source], family="test_occupant", cache_root=folder)
    library.launch_occupant.argtypes = [ctypes.c_void_p] * 3
    host = runtime.host_malloc(128)
    words = (ctypes.c_uint32 * 32).from_address(host)
    words[0] = words[16] = 0
    device = runtime.host_get_device_pointer(host)
    first, *others = streams = [runtime.stream_create(nonblocking=True) for _ in range(5)]

    def finished(stream):
        return runtime.library.hipStreamQuery(ctypes.c_void_p(stream)) == 0

    try:
        runtime.check(library.launch_occupant(device, device + 64, first))
        assert done(lambda: words[16]), "the waves did not start"
        time.sleep(0.05)  # The first has. The others follow within microseconds.
        for stream in others:  # Some share a hardware queue with the waves, and wait for it whatever they run.
            ordinary(stream)
            if done(lambda: finished(stream), 0.5):
                break
        else:
            pytest.fail("no stream runs beside the waves")
        yield stream, lambda: finished(stream), lambda: not finished(first)
    finally:
        words[0] = 1
        for stream in streams:
            runtime.stream_synchronize(stream)
            runtime.stream_destroy(stream)
        runtime.host_free(host)


@pytest.mark.parametrize("one_launch,rows", [(False, 1), (False, 2), (False, 4), (True, 1), (True, 4), (True, 8)])
def test_the_read_finishes_beside_other_work(one_launch, rows, tmp_path, monkeypatch):
    from contextvars import ContextVar

    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels
    from hipengine.kernels.registry import resolve
    from hipengine.runtime import qwen4_exp_runner as runner
    from hipengine.runtime.gguf_few_rows import few_rows

    register_qwen4_exp_kernels()
    backend, launches = "hip_gfx1151" if one_launch else "hip_gfx1100", []
    mixer = runner.resolve(backend="hip_gfx1151", layer="gr_mixer", quant="gguf_q8_0",
                           variant=runner.qwen4_exp_mixer.MIXER_VARIANT)
    monkeypatch.setattr(runner, "resolve", lambda **key: (
        (lambda *a, **k: (launches.append(key), mixer(*a, **k))) if key["layer"] == "gr_mixer" else resolve(**key)))
    monkeypatch.setattr(runner, "_VERIFY_GR_DECODE_ROWS", ContextVar("verify", default=rows > 1))  # As when drafts are checked.
    runtime, rng, width = get_hip_runtime(), np.random.default_rng(rows), BRANCHES * HIDDEN
    buffers, scratch = [], None

    def put(array):
        array = np.ascontiguousarray(array)
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_to_device(buffers[-1], host_array_ptr(array), runtime=runtime)
        return buffers[-1]

    def weight(kind, array):
        raw = SimpleNamespace(tensor=put(array))
        return SimpleNamespace(backend=backend, spec=SimpleNamespace(quant_key=kind), allocations={"raw": raw},
                               allocation=lambda name=None: raw)

    try:
        source, following = put(np.zeros((rows, width), np.uint16)), put(np.zeros((rows, width), np.uint16))
        block, logits = put(rng.normal(size=(rows, HIDDEN)).astype(np.float32)), put(np.zeros((rows, BRANCHES), np.float32))
        down, up = weight("gguf_q8_0", make_q8_0_weight(RANK, width)), weight("gguf_q8_0", make_q8_0_weight(width, RANK))
        inject = weight("f32", rng.normal(0, 0.02, (BRANCHES, width)).astype(np.float32))
        norm = put(np.ones(width, np.float32))
        scratch = runner.Qwen4ExpGRScratch.allocate(rows=rows, branches=BRANCHES, hidden=HIDDEN, low_rank=RANK, runtime=runtime)

        def read(stream):
            runner.run_qwen4_exp_gr_read(
                following.ptr, norm.ptr, down, up, inject, scratch, rows=rows, branches=BRANCHES, hidden=HIDDEN, low_rank=RANK,
                pending_write=runner.ResidualWrite(source.ptr, block.ptr, logits.ptr), stream=stream, runtime=runtime)

        def everything(stream):
            with few_rows(one_launch):
                read(stream)

        everything(0)  # Builds the kernels.
        assert bool(launches) is one_launch
        runtime.device_synchronize()
        with occupied(runtime, tmp_path, lambda to: runtime.memset_async(logits.ptr, 0, logits.nbytes, to)) as (stream, finished, holds):
            everything(stream)
            finishes = done(finished)  # It takes less than a millisecond.
            assert holds(), "the other work ended, so this shows nothing"
        assert finishes, "the read waits for work that has nothing to do with it"
    finally:
        if scratch is not None:
            scratch.close()
        for buffer in buffers:
            free(buffer, runtime=runtime)


@pytest.mark.parametrize("hidden,experts,rows", [(2048, 256, 1), (2048, 256, 8), (2560, 512, 3)])
def test_the_router_finishes_beside_other_work(hidden, experts, rows, tmp_path):
    from hipengine.core.hip import get_hip_runtime
    from hipengine.core.memory import copy_host_to_device, free, host_array_ptr, malloc
    from hipengine.kernels.hip_gfx1100.moe.qwen4_exp_router import COUNTER_BYTES, qwen4_exp_router

    runtime, rng, buffers = get_hip_runtime(), np.random.default_rng(rows), []

    def put(array):
        buffers.append(malloc(array.nbytes, runtime=runtime))
        copy_host_to_device(buffers[-1], host_array_ptr(array), runtime=runtime)
        return buffers[-1].ptr

    try:
        x, weight = (put(rng.normal(size=shape).astype(np.float32)) for shape in ((rows, hidden), (experts, hidden)))
        outs = [put(np.zeros(n, np.uint8)) for n in (rows * experts * 4, rows * 64, rows * 32, rows * hidden * 2, COUNTER_BYTES)]

        def route(stream):
            for _ in range(20):
                qwen4_exp_router(x, 0, weight, *outs, rows=rows, hidden=hidden, experts=experts, top_k=8,
                                 weight_bf16=False, stream=stream, runtime=runtime)

        route(0)
        runtime.device_synchronize()
        with occupied(runtime, tmp_path, lambda to: runtime.memset_async(outs[0], 0, 64, to)) as (stream, finished, holds):
            route(stream)
            finishes = done(finished)
            assert holds(), "the other work ended, so this shows nothing"
        assert finishes, "the router waits for work that has nothing to do with it"
    finally:
        for buffer in buffers:
            free(buffer, runtime=runtime)
