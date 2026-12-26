"""A prefix snapshot is only promised where the recurrence that runs can write it."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import hipengine.runtime.qwen35_gguf_runner as runner_module
from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession


def _session(mode: str = "chain_rowsplit") -> SimpleNamespace:
    plan = SimpleNamespace(has_chain_rowsplit=True, has_chain_peer_cluster8=True)
    return SimpleNamespace(
        scratch=object(),
        runner=SimpleNamespace(backend="hip_gfx1151", _gdn_prefill_plan=lambda: plan),
        _ensure_bulk_prefill_workspace=lambda: None,
        _bulk_prefill_scratch=SimpleNamespace(gdn_effective_mode=mode),
    )


def _promised(session, start: int, rows: int) -> bool:
    return Qwen35GGUFResidentSession._prefix_snapshot_in_kernel_route_supported(
        session, chunk_start=start, chunk_rows=rows
    )


@pytest.mark.parametrize(
    ("start", "rows", "promised"),
    [
        (0, 2048, True),
        (0, 8192, True),
        (7680, 512, True),
        # The slab is short; the conversation it ends is past the cap.
        (7680, 513, False),
        (7936, 2137, False),
        (12288, 512, False),
        (0, 8193, False),
    ],
)
def test_row_split_promises_a_snapshot_up_to_its_cap_in_context(start, rows, promised) -> None:
    assert runner_module._gguf_gdn_prefill_backend_rowsplit_max_rows("hip_gfx1151") == 8192
    assert _promised(_session(), start, rows) is promised
    # The recurrence that runs asks the same question.
    assert promised is runner_module._gguf_gdn_rowsplit_fits(
        "hip_gfx1151", rows=rows, live_count=start + rows
    )


def test_a_recurrence_without_a_cap_promises_it_at_any_length() -> None:
    assert _promised(_session("chain_peer_cluster8"), 60000, 2048)


def test_a_backend_without_a_cap_always_runs_row_split(monkeypatch) -> None:
    monkeypatch.setattr(
        runner_module, "_gguf_gdn_prefill_backend_rowsplit_max_rows", lambda backend: 0
    )
    assert _promised(_session(), 60000, 2048)
