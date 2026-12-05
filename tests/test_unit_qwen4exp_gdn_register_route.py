import pytest

from hipengine.runtime import qwen4_exp_runner as runner
from scripts.qwen4exp_halo_box_campaign_ab import _apply_mode


def test_register_prefill_route_requires_flag_shape_and_registration(monkeypatch):
    select = runner.qwen4_exp_gdn_register_prefill_selected
    shape = {
        "backend": "hip_gfx1151",
        "rows": 512,
        "num_k_heads": 16,
        "num_v_heads": 48,
        "head_dim": 128,
        "published": False,
    }
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_GDN_REGISTER_PREFILL", raising=False)
    assert not select(**shape)
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GDN_REGISTER_PREFILL", "1")
    assert not select(**shape)
    shape["published"] = True
    assert select(**shape)
    for override in ({"rows": 1}, {"num_k_heads": 8}, {"num_v_heads": 32}, {"head_dim": 64}):
        assert not select(**(shape | override))
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert not select(**shape)


@pytest.mark.parametrize("rows,expected", [(1, False), (2, True), (773, True), (4096, True), (4097, False)])
def test_qwen4_hv32_admits_only_the_bound_narrow_variant(monkeypatch, rows, expected):
    shape = dict(backend="hip_gfx1151", rows=rows, num_k_heads=16,
                 num_v_heads=32, head_dim=128, published=True)
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant == runner.GDN_PREFILL_NARROW_VARIANT)
    assert not runner.qwen4_exp_gdn_register_prefill_selected(**shape)
    assert runner.qwen4_exp_gdn_register_prefill_selected(
        **shape, variant=runner.GDN_PREFILL_NARROW_VARIANT
    ) is expected
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant != runner.GDN_PREFILL_NARROW_VARIANT)
    assert not runner.qwen4_exp_gdn_register_prefill_selected(
        **shape, variant=runner.GDN_PREFILL_NARROW_VARIANT
    )


def test_prescale_prefill_dispatch_and_fallback(monkeypatch):
    parent = runner.KernelKey("hip_gfx1151", "gdn_recurrence_norm_gate", "f32_state",
                              runner.GDN_PREFILL_PARENT_VARIANT)
    prescale = "qwen4exp_sigmoid_prescale_prefill"
    shape = dict(rows=777, num_k_heads=16, num_v_heads=32, head_dim=128, variant=prescale)
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    assert runner._qwen4_exp_gdn_prefill_key(parent, **shape).variant == prescale
    for override in ({"rows": 1}, {"rows": 4097}, {"num_v_heads": 48}):
        assert runner._qwen4_exp_gdn_prefill_key(parent, **(shape | override)).variant != prescale
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant != prescale)
    assert runner._qwen4_exp_gdn_prefill_key(parent, **shape).variant == runner.GDN_PREFILL_NARROW_VARIANT
    assert runner.qwen4_exp_gdn_register_prefill_selected(backend=parent.backend, published=True, **shape)


@pytest.mark.parametrize("mode,value", [("before", "0"), ("after", "1")])
def test_register_ab_changes_only_its_flag(mode, value):
    environment = {"other": "unchanged"}
    _apply_mode(mode, environment=environment, route_package="gdn-register")
    assert environment == {"other": "unchanged"}
