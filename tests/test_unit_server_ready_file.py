"""Atomic ready-file signaling helper contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from hipengine.server.ready_file import clear_ready_file, publish_ready_file


def test_publish_ready_file_replaces_stale_target_atomically(tmp_path: Path) -> None:
    target = tmp_path / "server.ready"
    target.write_text("stale\n", encoding="utf-8")

    publish_ready_file(target)

    assert target.read_text(encoding="utf-8") == "ready\n"
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]


def test_clear_ready_file_ignores_absent_target(tmp_path: Path) -> None:
    target = tmp_path / "missing.ready"
    clear_ready_file(target)
    assert not target.exists()

    target.write_text("ready\n", encoding="utf-8")
    clear_ready_file(target)
    assert not target.exists()


def test_publish_ready_file_creates_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "state" / "server.ready"
    publish_ready_file(target)
    assert target.read_text(encoding="utf-8") == "ready\n"


def test_publish_ready_file_failure_removes_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "occupied"
    target.mkdir()

    with pytest.raises(OSError):
        publish_ready_file(target)

    assert target.is_dir()
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".tmp")]
