"""Profiles publish exact-Q4 enablement without process writes."""
import os
from types import SimpleNamespace
import pytest
from hipengine.execution_profiles import ExecutionProfile
from hipengine.generation.qwen4_exp_gguf import _inherit_lane_decisions
from hipengine.generation import qwen4_exp_profiles as profiles
from tests.test_unit_qwen4exp_q4_dp4a_owner_transport import _resolve, _bind

ENV = 'HIPENGINE_QWEN4_EXP_Q4_IU8_EXACT'


def test_qwen4_selects_three_plane_repair_on_each_owner(monkeypatch):
    monkeypatch.setenv(ENV, '0')
    monkeypatch.setenv('HIPENGINE_QWEN4_EXP_Q4_IU8_PLANES', '2')
    monkeypatch.setenv('HIPENGINE_QWEN4_EXP_Q4_IU8_RISK_MULT', '1.0')
    resolved = _resolve(ExecutionProfile.STRICT, quant=profiles.QWEN4_35B_A3B_QUANT)
    owner, runner = _bind(resolved)
    clone = _inherit_lane_decisions(owner, SimpleNamespace())
    for target in (owner, runner, clone):
        assert target.q4_iu8_exact_enabled is True
        assert target.q4_iu8_planes == 3
        assert target.q4_iu8_risk_mult == 4.0
        assert target.q4_iu8_prefill_enabled is False
    assert os.environ[ENV] == '0'
    assert os.environ['HIPENGINE_QWEN4_EXP_Q4_IU8_PLANES'] == '2'
    assert os.environ['HIPENGINE_QWEN4_EXP_Q4_IU8_RISK_MULT'] == '1.0'
    rows = {row['scope']: row for row in resolved.manifest['selections']}
    assert rows['prefill_qwen4_q4k_gate_up_exact_repair']['selected_variant'] == (
        'selected_dual_wmma_iu8_risk_prefill_bf16_bf16_out'
    )
    assert rows['prefill_qwen4_q4k_gate_up_exact_repair_epilogue']['selected_variant'] == (
        'selected_dual_sparse_exact_repair_bf16'
    )


@pytest.mark.parametrize('quant', profiles.QWEN4_EXP_QUANTS)
@pytest.mark.parametrize('ambient', ['0', '1'])
@pytest.mark.parametrize('order', [(False, True), (True, False)])
def test_q4_profile_isolation(monkeypatch, quant, ambient, order):
    monkeypatch.setenv(ENV, ambient)
    peers = []
    for production in order:
        resolved = _resolve(ExecutionProfile.PRODUCTION if production else ExecutionProfile.STRICT, quant=quant)
        owner, runner = _bind(resolved)
        expected = resolved.binder.__name__ == '_production_binder'
        peers.append((owner, runner, expected))
        assert os.environ[ENV] == ambient
        for peer, current, value in peers:
            assert peer.q4_iu8_exact_enabled is current.q4_iu8_exact_enabled is value
        assert _inherit_lane_decisions(owner, SimpleNamespace()).q4_iu8_exact_enabled is expected
