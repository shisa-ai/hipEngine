from __future__ import annotations

import threading
import time

import pytest

from hipengine.loading.row_prefetch import ChunkRowPrefetcher


def test_prefetch_runs_tasks_in_order_and_take_returns_each_once():
    seen = []
    tasks = [
        (1, lambda: seen.append(1) or "one"),
        (2, lambda: seen.append(2) or "two"),
        (3, lambda: seen.append(3) or "three"),
    ]
    with ChunkRowPrefetcher(tasks) as prefetcher:
        assert prefetcher.take(1) == "one"
        assert prefetcher.take(2) == "two"
        assert prefetcher.take(3) == "three"
        with pytest.raises(RuntimeError, match="already taken"):
            prefetcher.take(1)
    assert prefetcher.thread is None
    assert seen == [1, 2, 3]


def test_prefetch_rejects_unknown_or_duplicate_keys_and_empty_tasks():
    with pytest.raises(ValueError, match="at least one"):
        ChunkRowPrefetcher([])
    with pytest.raises(ValueError, match="duplicate"):
        ChunkRowPrefetcher([(1, lambda: None), (1, lambda: None)])
    prefetcher = ChunkRowPrefetcher([("a", lambda: 1)])
    with pytest.raises(RuntimeError, match="not been started"):
        prefetcher.take("a")
    with prefetcher:
        with pytest.raises(KeyError, match="unknown"):
            prefetcher.take("b")


def test_prefetch_worker_error_reaches_consumer_and_thread_exits():
    def fail():
        raise ValueError("table read failed")

    prefetcher = ChunkRowPrefetcher([("a", fail), ("b", lambda: "never")])
    prefetcher.start()
    with pytest.raises(ValueError, match="table read failed"):
        prefetcher.take("a")
    with pytest.raises(ValueError, match="table read failed"):
        prefetcher.take("b")
    prefetcher.close()
    assert prefetcher.thread is None


def test_prefetch_close_joins_worker_and_cancels_pending_tasks():
    started = threading.Event()
    release = threading.Event()
    calls = []

    def first():
        calls.append("first")
        started.set()
        assert release.wait(timeout=5)
        return "first"

    def second():
        calls.append("second")
        return "second"

    prefetcher = ChunkRowPrefetcher([("first", first), ("second", second)])
    prefetcher.start()
    assert started.wait(timeout=5)
    prefetcher.cancel()
    release.set()
    prefetcher.close()
    assert prefetcher.thread is None
    assert calls == ["first"]
    with pytest.raises(RuntimeError, match="cancelled"):
        prefetcher.take("first")


def test_prefetch_start_after_close_and_close_idempotent():
    prefetcher = ChunkRowPrefetcher([("a", lambda: 1)])
    prefetcher.close()
    prefetcher.close()
    with pytest.raises(RuntimeError, match="closed"):
        prefetcher.start()
