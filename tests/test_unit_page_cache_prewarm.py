"""Bounded background page-cache pre-warm contracts."""

import mmap
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.loading.page_cache_prewarm import (
    BackgroundPageCacheWarmer,
    available_memory_bytes,
)
from hipengine.loading.qwen4_exp_materialize import Qwen4ExpPLEMMapTable
from hipengine.runtime.qwen4_exp_runner import qwen4_exp_ple_warm_mode
from tests._qwen4_exp_ple_fixtures import _iq4_nl_rows, _ple_tensor


def test_available_memory_bytes_reads_memavailable(tmp_path):
    path = tmp_path / "meminfo"
    path.write_text("MemTotal: 1000 kB\nMemAvailable: 12345 kB\n")
    assert available_memory_bytes(str(path)) == 12345 * 1024
    path.write_text("MemTotal: 1000 kB\n")
    assert available_memory_bytes(str(path)) is None
    assert available_memory_bytes(str(tmp_path / "missing")) is None


def test_background_warmer_completes_in_bounded_chunks():
    touched = []
    warmer = BackgroundPageCacheWarmer(
        lambda offset, count: touched.append((offset, count)),
        10,
        chunk_rows=3,
        min_available_bytes=100,
        available_memory=lambda: 1024,
    )
    warmer.start()
    assert warmer.wait(timeout=2.0)
    snapshot = warmer.telemetry()
    assert touched == [(0, 3), (3, 3), (6, 3), (9, 1)]
    assert snapshot["complete"] is True
    assert snapshot["rows_done"] == 10
    assert snapshot["chunks"] == 4
    assert snapshot["stopped_reason"] == "complete"
    assert snapshot["error"] is None
    warmer.close()


def test_background_warmer_memory_gate_skips_before_first_chunk():
    touched = []
    warmer = BackgroundPageCacheWarmer(
        lambda offset, count: touched.append((offset, count)),
        8,
        chunk_rows=2,
        min_available_bytes=1024,
        available_memory=lambda: 512,
    )
    warmer.start()
    assert warmer.wait(timeout=2.0)
    snapshot = warmer.telemetry()
    assert touched == []
    assert snapshot["rows_done"] == 0
    assert snapshot["stopped_reason"] == "memory_gate"
    assert snapshot["complete"] is False
    warmer.close()


def test_background_warmer_memory_gate_stops_between_chunks():
    touched = []
    values = iter((4096, 4096, 16))
    warmer = BackgroundPageCacheWarmer(
        lambda offset, count: touched.append((offset, count)),
        12,
        chunk_rows=4,
        min_available_bytes=1024,
        available_memory=lambda: next(values),
    )
    warmer.start()
    assert warmer.wait(timeout=2.0)
    snapshot = warmer.telemetry()
    assert touched == [(0, 4)]
    assert snapshot["rows_done"] == 4
    assert snapshot["stopped_reason"] == "memory_gate"
    warmer.close()


def test_background_warmer_cancels_and_joins_between_chunks():
    started = Event()
    release = Event()
    touched = []

    def touch(offset, count):
        touched.append((offset, count))
        started.set()
        assert release.wait(timeout=2.0)

    warmer = BackgroundPageCacheWarmer(touch, 8, chunk_rows=2)
    warmer.start()
    assert started.wait(timeout=2.0)
    warmer.cancel()
    release.set()
    warmer.close()
    snapshot = warmer.telemetry()
    assert touched == [(0, 2)]
    assert snapshot["rows_done"] == 2
    assert snapshot["stopped_reason"] == "cancelled"
    assert snapshot["cancelled"] is True
    assert snapshot["running"] is False


def test_background_warmer_publishes_worker_errors():
    def touch(_offset, _count):
        raise RuntimeError("read failed")

    warmer = BackgroundPageCacheWarmer(touch, 4, chunk_rows=2)
    warmer.start()
    assert warmer.wait(timeout=2.0)
    snapshot = warmer.telemetry()
    assert snapshot["stopped_reason"] == "error"
    assert snapshot["complete"] is False
    assert "read failed" in snapshot["error"]
    warmer.close()


def test_ple_table_background_warm_preserves_gathers_and_telemetry():
    raw = _iq4_nl_rows(tuple(float(i + 1) for i in range(8)))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: raw),
        _ple_tensor(8),
        semantic_rows=8,
    )
    expected = table.gather_rows([7, 0, 7])
    status = table.start_background_warm_page_cache(
        chunk_rows=3,
        min_available_bytes=0,
        available_memory=lambda: 1 << 40,
    )
    assert status["total_rows"] == 8
    assert table.wait_for_background_warm_page_cache(timeout=2.0)
    snapshot = table.page_cache_warm_status()
    assert snapshot["complete"] is True
    assert snapshot["rows_done"] == 8
    assert snapshot["chunks"] == 3
    assert snapshot["table_nbytes"] == 8 * 90
    assert table.gather_rows([7, 0, 7]).tobytes() == expected.tobytes()
    table.enable_telemetry()
    assert table.telemetry()["page_cache_warm"]["complete"] is True
    table.close()


def test_ple_table_background_warm_memory_gate_and_idempotence():
    raw = _iq4_nl_rows((1.0, 2.0, 3.0, 4.0))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: raw),
        _ple_tensor(4),
        semantic_rows=4,
    )
    first = table.start_background_warm_page_cache(
        chunk_rows=2,
        min_available_bytes=1024,
        available_memory=lambda: 256,
    )
    assert first["running"] or first["stopped_reason"] == "memory_gate"
    assert table.wait_for_background_warm_page_cache(timeout=2.0)
    second = table.start_background_warm_page_cache(
        chunk_rows=2,
        min_available_bytes=1024,
        available_memory=lambda: 256,
    )
    assert second["stopped_reason"] == "memory_gate"
    assert second["rows_done"] == 0
    table.close()


def test_ple_table_background_warm_default_headroom():
    raw = _iq4_nl_rows((1.0, 2.0, 3.0, 4.0))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: raw),
        _ple_tensor(4),
        semantic_rows=4,
    )
    status = table.start_background_warm_page_cache(
        chunk_rows=2, available_memory=lambda: 1 << 40
    )
    assert status["min_available_bytes"] == table.tensor.nbytes + 4 * 1024**3
    assert table.wait_for_background_warm_page_cache(timeout=2.0)
    assert table.page_cache_warm_status()["complete"] is True
    table.close()


def test_binder_rebind_during_background_warm_keeps_sequential():
    values = _iq4_nl_rows(tuple(float(i + 1) for i in range(8)))
    started = Event()
    release = Event()

    class SlowRaw:
        shape = values.shape

        def __init__(self):
            advice = []
            self._mmap = SimpleNamespace(
                advice=advice,
                madvise=advice.append,
                close=lambda: None,
            )

        def __getitem__(self, item):
            started.set()
            assert release.wait(timeout=2.0)
            return values[item]

    raw = SlowRaw()
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: raw),
        _ple_tensor(8),
        semantic_rows=8,
    )
    table.start_background_warm_page_cache(
        chunk_rows=2,
        min_available_bytes=0,
        available_memory=lambda: 1 << 40,
    )
    assert started.wait(timeout=2.0)
    assert raw._mmap.advice[-1] == mmap.MADV_SEQUENTIAL
    assert table.configure_mapping_access("random") is True
    assert raw._mmap.advice[-1] == mmap.MADV_SEQUENTIAL
    assert table._mapping_access_mode == "random"
    release.set()
    assert table.wait_for_background_warm_page_cache(timeout=2.0)
    assert raw._mmap.advice[-1] == mmap.MADV_RANDOM
    table.close()


def test_ple_table_close_cancels_active_background_warm():
    started = Event()
    release = Event()
    raw = _iq4_nl_rows(tuple(float(i + 1) for i in range(8)))

    class SlowRaw:
        shape = raw.shape

        def __getitem__(self, item):
            started.set()
            assert release.wait(timeout=2.0)
            return raw[item]

    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: SlowRaw()),
        _ple_tensor(8),
        semantic_rows=8,
    )
    table.start_background_warm_page_cache(
        chunk_rows=2,
        min_available_bytes=0,
        available_memory=lambda: 1 << 40,
    )
    assert started.wait(timeout=2.0)
    table.cancel_background_warm_page_cache()
    release.set()
    table.close()
    assert table.page_cache_warm_status()["stopped_reason"] == "cancelled"


def test_ple_warm_mode_parsing(monkeypatch):
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_PLE_WARM", raising=False)
    assert qwen4_exp_ple_warm_mode() == "bg"
    for raw, expected in (
        ("0", "off"),
        ("off", "off"),
        ("1", "sync"),
        ("sync", "sync"),
        ("bg", "bg"),
        ("background", "bg"),
    ):
        monkeypatch.setenv("HIPENGINE_QWEN4_EXP_PLE_WARM", raw)
        assert qwen4_exp_ple_warm_mode() == expected
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_PLE_WARM", "invalid")
    with pytest.raises(ValueError, match="must be"):
        qwen4_exp_ple_warm_mode()
