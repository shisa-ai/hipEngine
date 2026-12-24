"""gfx1151 stall recovery: which queues are remapped, and when. No GPU needed."""

from __future__ import annotations

import ctypes
import logging
import os
import threading
import time

import pytest

from hipengine.core import gpu_stall
from hipengine.core.gpu_stall import StallGuard, gfx1151_gpu_ids, remap_compute_queues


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
