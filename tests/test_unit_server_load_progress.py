"""The load progress line measures the weight files and says how long is left."""

from __future__ import annotations

import asyncio
import io
import logging
import os
import time
from types import SimpleNamespace

import pytest

from hipengine import SamplingParams
from hipengine.server import load_progress as module
from hipengine.server import resident_context
from hipengine.server.config import ServerConfig

GIB = 1 << 30


def _memory(used_gib: float) -> dict[str, int]:
    return {"used_bytes": int(used_gib * GIB), "total_bytes": 128 * GIB}


@pytest.fixture
def progress(monkeypatch):
    monkeypatch.setattr(module, "model_weight_bytes", lambda model: 100 * GIB)
    return module.ModelLoadProgress("m", start_memory=_memory(2))


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return 2


def _on_terminal(monkeypatch, columns: int) -> tuple[module.ModelLoadProgress, _Terminal]:
    terminal = _Terminal()
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(module.sys, "stderr", terminal)
    monkeypatch.setattr(module.os, "get_terminal_size", lambda fd: os.terminal_size((columns, 24)))
    monkeypatch.setattr(module, "model_weight_bytes", lambda model: 100 * GIB)
    return module.ModelLoadProgress("m", start_memory=_memory(2)), terminal


def test_a_sharded_directory_counts_its_files_not_its_own_entry(tmp_path):
    for index, size in ((1, 5000), (2, 6000)):
        (tmp_path / f"m-{index:05d}-of-00002.gguf").write_bytes(bytes(size))
    assert module.model_weight_bytes(str(tmp_path)) == 11000
    assert module.model_weight_bytes(str(tmp_path / "m-00001-of-00002.gguf")) == 11000


def test_a_missing_or_empty_model_has_no_size(tmp_path):
    assert module.model_weight_bytes(str(tmp_path)) is None
    assert module.model_weight_bytes(str(tmp_path / "absent.gguf")) is None


def test_share_speed_and_time_left(progress):
    progress.fields(_memory(12), 5.0)
    bar, left, speed, size, vram = progress.fields(_memory(22), 10.0)
    assert bar == "MODEL_LOAD: [#####-----------------------]  20.0%"
    assert (left, speed) == ("ETA 40s", "2.00 GiB/s")
    assert size == "approx 20.00 GiB/100.00 GiB"
    assert vram == "VRAM 22.00 GiB/128.00 GiB"


def test_time_left_follows_the_recent_speed(progress):
    """Cached shards first, then disk: the average since the start would promise too much."""

    for second in range(1, 11):
        progress.fields(_memory(2 + 5 * second), float(second))
    for second in range(11, 41):
        fields = progress.fields(_memory(52 + 0.5 * (second - 10)), float(second))
    assert fields[1:3] == ["ETA 1m10s", "0.50 GiB/s"]


def test_no_time_left_before_a_speed_is_known_or_while_nothing_moves(progress):
    early = progress.fields(_memory(3), 0.5)
    assert early[1] == "elapsed 0s" and not any(field.endswith("/s") for field in early)
    for second in range(1, 40):
        fields = progress.fields(_memory(3), float(second))
    assert fields[1:3] == ["elapsed 39s", "0.00 GiB/s"]


def test_memory_beyond_the_weights_stays_at_full(progress):
    fields = progress.fields(_memory(120), 60.0)
    assert fields[0].endswith("[############################] 100.0%")
    assert fields[1] == "elapsed 1m00s"


def test_an_unknown_size_draws_no_bar(monkeypatch):
    monkeypatch.setattr(module, "model_weight_bytes", lambda model: None)
    progress = module.ModelLoadProgress("org/m", start_memory=_memory(2))
    assert progress.fields(_memory(4), 65.0) == [
        "MODEL_LOAD: preparing model=org/m", "elapsed 1m05s", "VRAM 4.00 GiB/128.00 GiB",
    ]


@pytest.mark.parametrize("columns", [60, 80, 100, 200])
def test_a_terminal_line_is_redrawn_in_place_and_never_wraps(monkeypatch, columns):
    progress, terminal = _on_terminal(monkeypatch, columns)
    assert progress.interval < 1.0
    progress.update(_memory(12))
    progress.update(_memory(22))
    progress.finish()
    progress.finish()
    drawn = terminal.getvalue()
    assert drawn.count("\n") == 1 and drawn.endswith("\x1b[K\n")
    lines = drawn.replace("\x1b[K", "").strip().split("\r")
    assert len(lines) == 2
    assert all("%" in line and len(line) < columns for line in lines)


def test_nothing_drawn_leaves_no_blank_line(monkeypatch):
    progress, terminal = _on_terminal(monkeypatch, 80)
    progress.finish()
    assert terminal.getvalue() == ""


def test_a_log_file_gets_whole_lines_at_a_slow_pace(progress, caplog):
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    assert progress.interval == 10.0
    progress.update(_memory(12))
    progress.update(None)
    first, second = (record.getMessage() for record in caplog.records)
    assert first.startswith("MODEL_LOAD: [##") and first.endswith("VRAM 12.00 GiB/128.00 GiB")
    assert second == "MODEL_LOAD: preparing model=m (GPU usage unavailable)"


def test_preparing_a_model_reports_its_growing_memory(monkeypatch, caplog):
    """The server's own preparation loop, with a load that takes a few updates."""

    caplog.set_level(logging.INFO, logger="uvicorn.error")
    monkeypatch.setattr(module, "_LOG_SECONDS", 0.01)
    monkeypatch.setattr(module, "model_weight_bytes", lambda model: 100 * GIB)
    used = iter(range(2, 10_000))
    monkeypatch.setattr(resident_context, "_device_memory_snapshot", lambda: _memory(next(used)))
    engine = SimpleNamespace(prepare=lambda **kwargs: time.sleep(0.2) or 4096)
    context = resident_context.ResidentContext(ServerConfig(model="m"), SimpleNamespace())

    assert asyncio.run(context.ensure(engine, SamplingParams(max_tokens=1), phase="startup")) == 4096
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("MODEL_LOAD: [")]
    assert len(lines) >= 2
    assert "approx 1.00 GiB/100.00 GiB" in lines[0] and "approx 2.00 GiB/100.00 GiB" in lines[1]
