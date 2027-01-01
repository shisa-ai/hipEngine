"""Host oracle used by both actual-weight WMMA layout checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from scripts import qwen38_q5_t16_actual_operation_gate as q5
from scripts import qwen38_q6_planar_actual_operation_gate as q6


@pytest.mark.parametrize("gate", [q5, q6])
def test_operation_oracle_checks_relative_error_not_softmax(gate, monkeypatch):
    from scripts import qwen38_wmma_reference as oracle

    # Two near-tied output channels: the argmax can change inside the class bound.
    weight = SimpleNamespace(raw=b"sample", raw_for_quality=b"sample")
    monkeypatch.setattr(oracle, "dequantize_gguf_data", lambda data, kind: np.array([[1.], [1.001]]))
    x = gate._bf16_bits(np.ones((1, 1)))
    good = gate._quality_gate(weight, x, gate._bf16_bits(np.ones((1, 2))))
    assert good["top1_matches"] == 0 and good["operator_passed"]
    assert good["relative_l2"] <= good["bound"] == 2e-3
    # A common shift hardly changes softmax but is a large arithmetic error.
    bad = gate._quality_gate(weight, x, gate._bf16_bits(np.full((1, 2), 2.)))
    assert not bad["operator_passed"] and bad["max_kl"] < 1e-5
    with pytest.raises(ValueError, match="finite"):
        gate._quality_gate(weight, x, gate._bf16_bits(np.full((1, 2), np.nan)))
    with pytest.raises(ValueError, match="shape"):
        gate._quality_gate(weight, x, gate._bf16_bits(np.ones((1, 1))))
