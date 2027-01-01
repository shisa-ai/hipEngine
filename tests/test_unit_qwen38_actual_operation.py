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
    assert good['relative_l2'] == 0.0 < good['unrounded_relative_l2']
    assert good['bound'] == 2e-3 and good['max_abs'] == 0.0 < good['unrounded_max_abs']
    # A common shift hardly changes softmax but is a large arithmetic error.
    bad = gate._quality_gate(weight, x, gate._bf16_bits(np.full((1, 2), 2.)))
    assert not bad["operator_passed"] and bad["max_kl"] < 1e-5
    with pytest.raises(ValueError, match="finite"):
        gate._quality_gate(weight, x, gate._bf16_bits(np.full((1, 2), np.nan)))
    with pytest.raises(ValueError, match="shape"):
        gate._quality_gate(weight, x, gate._bf16_bits(np.ones((1, 1))))


@pytest.mark.parametrize('gate', [q5, q6])
def test_bf16_ties_round_to_even_and_never_round_candidate(gate, monkeypatch):
    from scripts import qwen38_wmma_reference as oracle

    weights = np.array([[1 + 1/256], [1 + 3/256], [-1 - 1/256]])
    monkeypatch.setattr(oracle, 'dequantize_gguf_data', lambda data, kind: weights)
    weight = SimpleNamespace(raw=b'sample', raw_for_quality=b'sample')
    x = gate._bf16_bits(np.ones((1, 1)))
    actual = gate._bf16_bits(np.array([[1., 1 + 2/128, -1.]]))
    result = gate._quality_gate(weight, x, actual)
    assert result['operator_passed'] and result['relative_l2'] == 0
    assert result['unrounded_relative_l2'] > result['bound']
    actual[0, 0] += 1
    assert not gate._quality_gate(weight, x, actual)['operator_passed']


def test_soak_uses_same_bf16_oracle_and_reports_both_errors(monkeypatch):
    from scripts import operator_gate_soak as soak

    monkeypatch.setattr(soak, 'FIXED_GATE_CASE', (1, 1, 1))
    monkeypatch.setattr(soak, '_fixed_gate_activation', lambda *args: np.ones((1, 1)))
    monkeypatch.setattr(soak, 'gguf_quant_gemv', lambda *args: np.ones((1, 1)))
    runner = SimpleNamespace(weights=lambda *args: None, weight64=lambda *args: np.array([[1 + 1/256]]),
                             run=lambda *args: np.ones((1, 1)))
    report = soak._fixed_gate(runner)
    assert report['class_bound_relative_l2'] == 0
    assert report['unrounded_relative_l2'] > soak.CLASS_BOUND
