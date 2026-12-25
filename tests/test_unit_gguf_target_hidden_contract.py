"""A session's published row says whether it is output-normalized."""

from __future__ import annotations

import pytest

from hipengine.runtime.qwen35_gguf_runner import Qwen35GGUFResidentSession
from hipengine.runtime.qwen35_gguf_state import TargetHiddenRow


def test_a_row_and_its_normalized_flag_are_published_together() -> None:
    session = object.__new__(Qwen35GGUFResidentSession)
    assert session._last_target_hidden_ptr == 0

    session._target_hidden_row = TargetHiddenRow(0x1000, normalized=True)
    assert session._last_target_hidden_ptr == 0x1000
    assert session._last_target_hidden_normalized is True

    # A verifier commit may reuse the same buffer for a trunk row.
    session._target_hidden_row = TargetHiddenRow(0x1000)
    assert session._last_target_hidden_normalized is False
    for name in ("_last_target_hidden_ptr", "_last_target_hidden_normalized"):
        with pytest.raises(AttributeError):
            setattr(session, name, 1)
