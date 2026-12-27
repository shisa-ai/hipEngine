"""gfx1151 stall recovery: which queues are remapped, and when. No GPU needed."""

from __future__ import annotations

import ast
import ctypes
import inspect
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from types import SimpleNamespace

import pytest

from hipengine.core import gpu_stall
from hipengine.core.gpu_stall import StallGuard, gfx1151_gpu_ids, remap_compute_queues
from hipengine.core.hip import HipMemcpyKind, HipRuntime
from hipengine.speculative.native_cycle_graph import NativeSpecTargetGraphLauncher

# HIP calls that wait for the GPU, with a runtime call that reaches each. Measured on gfx1151 with
# HIP 7.17.26434 by timing each call behind a 0.5 s kernel.
BLOCKS = {
    "hipDeviceSynchronize": lambda rt: rt.device_synchronize(),
    "hipEventSynchronize": lambda rt: rt.event_synchronize(1),
    "hipFree": lambda rt: rt.free(1),
    "hipGraphLaunch": lambda rt: rt.graph_launch(1, 2),
    "hipMemsetAsync": lambda rt: rt.memset_async(1, 0, 4, 2),
    "hipHostFree": lambda rt: rt.host_free(1),
    "hipHostUnregister": lambda rt: rt.host_unregister(1),
    "hipMemcpy": lambda rt: rt.memcpy(1, 2, 4, HipMemcpyKind.HOST_TO_DEVICE),
    "hipMemcpyAsync": lambda rt: rt.memcpy_async(1, 2, 4, HipMemcpyKind.DEVICE_TO_HOST, 3),
    "hipMemset": lambda rt: rt.memset(1, 0, 4),
    "hipStreamDestroy": lambda rt: rt.stream_destroy(1),
    "hipStreamSynchronize": lambda rt: rt.stream_synchronize(1),
}
# Graph launches and async fills can block on submission, not just on execution.
RETURNS = {
    "hipDeviceGetStreamPriorityRange", "hipEventDestroy", "hipEventQuery", "hipEventRecord",
    "hipGraphDestroy", "hipGraphExecDestroy", "hipGraphInstantiate",
    "hipHostGetDevicePointer", "hipHostMalloc", "hipHostRegister", "hipMalloc", "hipMemGetInfo",
    "hipStreamBeginCapture", "hipStreamCreateWithFlags",
    "hipStreamCreateWithPriority", "hipStreamEndCapture", "hipStreamIsCapturing",
    "hipStreamWaitEvent",
}
# Not timed: these only read or create host-side state.
HOST_ONLY = {"hipEventCreateWithFlags", "hipEventElapsedTime", "hipGetErrorString"}


def _until(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.005)


def _node(root, name, version, gpu_id):
    node = root / "topology/nodes" / name
    node.mkdir(parents=True)
    (node / "properties").write_text(f"simd_count 80\ngfx_target_version {version}\ndomain 0\n")
    (node / "gpu_id").write_text(f"{gpu_id}\n")


def _queue(root, name, kind, gpu_id):
    queue = root / f"proc/{os.getpid()}/queues/{name}"
    queue.mkdir(parents=True)
    (queue / "type").write_text(f"{kind}\n")
    (queue / "gpuid").write_text(f"{gpu_id}\n")


def test_only_gfx1151_nodes_are_selected(tmp_path):
    _node(tmp_path, "0", 0, 0)
    _node(tmp_path, "1", 110501, 54037)
    _node(tmp_path, "2", 110000, 7)
    assert gfx1151_gpu_ids(tmp_path) == {54037}
    assert gfx1151_gpu_ids(tmp_path / "absent") == frozenset()


def test_remap_touches_only_compute_queues_on_the_gpu(tmp_path, monkeypatch):
    _queue(tmp_path, "0", 0, 54037)
    _queue(tmp_path, "1", 1, 54037)  # SDMA
    _queue(tmp_path, "2", 0, 7)  # another GPU
    _queue(tmp_path, "3", 0, 54037)
    opened = os.open(os.devnull, os.O_RDWR)
    monkeypatch.setattr(gpu_stall.os, "open", lambda *_: opened)
    calls = []

    def ioctl(_, request, args):
        mask = (ctypes.c_uint32 * (args.num_cu_mask // 32)).from_address(args.cu_mask_ptr)
        calls.append((request, args.queue_id, list(mask)))
        return 0

    assert remap_compute_queues(frozenset({54037}), kfd=tmp_path, ioctl=ioctl) == 2
    assert calls == [(0x40104B1A, 0, [0xFFFFFFFF] * 2), (0x40104B1A, 3, [0xFFFFFFFF] * 2)]


def test_a_refused_queue_does_not_stop_the_others(tmp_path, monkeypatch, caplog):
    _queue(tmp_path, "0", 0, 1)
    _queue(tmp_path, "1", 0, 1)
    opened = os.open(os.devnull, os.O_RDWR)
    monkeypatch.setattr(gpu_stall.os, "open", lambda *_: opened)

    def ioctl(_, __, args):
        if args.queue_id == 0:
            raise OSError(22, "Invalid argument")
        return 0

    assert remap_compute_queues(frozenset({1}), kfd=tmp_path, ioctl=ioctl) == 1
    assert "could not remap compute queue 0" in caplog.text


def test_long_wait_is_remapped_until_it_ends(caplog):
    caplog.set_level(logging.WARNING)
    released = threading.Event()
    remaps = []

    def remap():
        remaps.append(time.monotonic())
        if len(remaps) == 2:  # the first attempt does not free it
            released.set()
        return 1

    guard = StallGuard(limit_s=0.08, remap=remap)
    with guard:
        assert released.wait(5)
    assert len(remaps) == 2
    assert remaps[1] - remaps[0] >= 0.08
    assert "GPU wait finished" in caplog.text


def test_short_waits_are_never_remapped():
    remaps = []
    guard = StallGuard(limit_s=0.2, remap=lambda: remaps.append(1) or 1)
    end = time.monotonic() + 0.6
    while time.monotonic() < end:
        with guard:
            time.sleep(0.01)
    assert remaps == []


def test_failed_remap_keeps_the_guard_running(caplog):
    released = threading.Event()
    attempts = []

    def remap():
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError(13, "Permission denied")
        released.set()
        return 1

    with StallGuard(limit_s=0.05, remap=remap):
        assert released.wait(5)
    assert "queue remap failed" in caplog.text


@pytest.mark.parametrize("failure", [OSError(13, "Permission denied"), 0])
def test_a_failed_remap_is_never_reported_as_a_remap(caplog, failure):
    caplog.set_level(logging.WARNING)
    attempted = threading.Event()

    def remap():
        attempted.set()
        if isinstance(failure, OSError):
            raise failure
        return failure  # every queue was refused, or there was none

    guard = StallGuard(limit_s=0.05, remap=remap)
    with guard:
        assert attempted.wait(5)
        _until(lambda: "queue remap failed" in caplog.text)
    assert guard.remaps == 0
    assert "after the queue remap" not in caplog.text
    assert "without a successful queue remap" in caplog.text


def test_a_failed_retry_keeps_the_earlier_remap(caplog):
    caplog.set_level(logging.WARNING)
    results = [1, 0]

    with StallGuard(limit_s=0.05, remap=lambda: results.pop(0) if results else 0):
        _until(lambda: "queue remap failed" in caplog.text)
    assert "after the queue remap" in caplog.text


def test_a_nested_call_keeps_the_outer_wait_guarded():
    remapped = threading.Event()
    guard = StallGuard(limit_s=0.05, remap=lambda: remapped.set() or 1)
    with guard:
        with guard:  # what a finalizer does when it frees a buffer
            pass
        assert remapped.wait(5)
    assert not guard._waits


@pytest.mark.parametrize("name", ["HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"])
def test_user_cu_mask_is_left_alone(monkeypatch, caplog, name):
    monkeypatch.setattr(gpu_stall, "gfx1151_gpu_ids", lambda: frozenset({1}))
    monkeypatch.setenv(name, "0:0-3")
    assert not StallGuard().active
    assert name in caplog.text


def test_inactive_without_gfx1151(monkeypatch):
    monkeypatch.setattr(gpu_stall, "gfx1151_gpu_ids", frozenset)
    guard = StallGuard()
    with guard:
        pass
    assert not guard.active and guard._thread is None


def _guarded_runtime(during):
    """A runtime whose HIP calls run ``during(guard)`` instead of reaching a GPU."""

    guard = StallGuard(limit_s=60, remap=lambda: 1)
    called = []

    class Library:
        def __getattr__(self, name):
            return lambda *_: called.append((name, during(guard))) or 0

    return HipRuntime(Library(), stall_guard=guard), called


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_every_blocking_call_runs_inside_the_guard(name):
    runtime, called = _guarded_runtime(lambda guard: threading.get_ident() in guard._waits)
    BLOCKS[name](runtime)
    assert called == [(name, True)]
    assert not runtime.stall_guard._waits


def test_a_blocking_call_that_fails_leaves_the_guard():
    guard = StallGuard(limit_s=60, remap=lambda: 1)
    library = SimpleNamespace(hipHostFree=lambda _: 1, hipGetErrorString=lambda _: b"invalid")
    with pytest.raises(RuntimeError):
        HipRuntime(library, stall_guard=guard).host_free(1)
    assert not guard._waits


def test_every_hip_call_in_the_runtime_is_classified():
    tree = ast.parse(inspect.getsource(HipRuntime))
    called = {node.func.attr for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr.startswith("hip")}
    known = set(BLOCKS) | RETURNS | HOST_ONLY
    assert called - known == set(), "time these behind a long kernel, then guard or list them"
    assert known - called == set(), "no longer called"


def test_cached_hip_launch_can_be_freed_by_the_guard(tmp_path, monkeypatch):
    from hipengine.core import build, hip

    freed = threading.Event()
    guard = StallGuard(limit_s=0.05, remap=lambda: freed.set() or 1)
    monkeypatch.setattr(hip, "_DEFAULT_RUNTIME", HipRuntime(ctypes.CDLL(None), stall_guard=guard))
    monkeypatch.setattr(gpu_stall, "gfx1151_gpu_ids", lambda: frozenset({1}))
    source = tmp_path / "stub.hip"
    source.touch()
    options = dict(sources=[source], family="stub", compiler_version="test", cache_root=tmp_path,
                   target_arch="gfx1151")
    artifact = build.plan_hip_build(**options)
    artifact.cache_dir.mkdir(parents=True)
    artifact.output_path.touch()
    library = ctypes.CDLL(None)
    monkeypatch.setattr(build.ctypes, "CDLL", lambda path: library)
    # Use the library's actual function type: native dispatch also needs its address.
    callback = ctypes.CFUNCTYPE(ctypes.c_int)(lambda: int(freed.wait(1)))
    address = ctypes.cast(callback, ctypes.c_void_p).value
    fn = build.build_hip(**options)._FuncPtr(address)
    assert ctypes.cast(fn, ctypes.c_void_p).value == address
    assert fn() == 1
    assert not guard.waiting()


def test_the_native_graph_launcher_runs_inside_the_guard():
    guard = StallGuard(limit_s=60, remap=lambda: 1)
    launcher = object.__new__(NativeSpecTargetGraphLauncher)
    launcher._runtime = SimpleNamespace(stall_guard=guard)
    launcher._graph_exec = launcher._graph_launch_fn = launcher._stream_synchronize_fn = 1
    launcher._kind = "test"
    held = []
    launcher._fn = lambda *_: held.append(threading.get_ident() in guard._waits) or 1
    with pytest.raises(RuntimeError, match="rejected"):
        launcher._invoke(ctypes.c_int())
    assert held == [True] and not guard._waits


@pytest.mark.parametrize("ending", ["", "; raise SystemExit(3)", "; raise ValueError"])
@pytest.mark.parametrize("fault", [False, True])
def test_a_process_waits_for_the_gpu_before_the_guard_stops(ending, fault):
    """HIP waits again after Python has stopped, and nothing can free a stalled queue then."""

    program = textwrap.dedent("""
        import threading
        from hipengine.core import hip
        ask, answer = threading.Event(), threading.Event()
        threading.Thread(target=lambda: ask.wait() and answer.set(), daemon=True).start()
        class Runtime:
            def device_synchronize(self):
                ask.set()
                print("waits, threads run:", answer.wait(5), flush=True)
                if FAULT:
                    raise hip.HipError(719, "launch failure")
        hip.HipRuntime.load = lambda path: Runtime()
        hip.get_hip_runtime(), hip.get_hip_runtime()
    """).replace("FAULT", str(fault))
    done = subprocess.run([sys.executable, "-c", program + "0" + ending], capture_output=True, text=True, timeout=60)
    assert done.stdout.splitlines() == ["waits, threads run: True"]
    assert done.returncode == {"": 0, "; raise SystemExit(3)": 3}.get(ending, 1)
    assert ("before exit: HIP error 719" in done.stderr) == fault
