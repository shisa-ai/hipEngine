"""The resident session tracks whether its published row is output-normalized."""

from __future__ import annotations

from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession


def test_publishing_a_row_resets_the_normalized_flag() -> None:
    session = object.__new__(Qwen35GGUFResidentSession)
    assert session._last_target_hidden_ptr == 0

    session._last_target_hidden_ptr = 0x1000
    session._last_target_hidden_normalized = True
    assert session._last_target_hidden_ptr == 0x1000

    # A verifier commit may reuse the same buffer for a trunk row.
    session._last_target_hidden_ptr = 0x1000
    assert session._last_target_hidden_normalized is False
