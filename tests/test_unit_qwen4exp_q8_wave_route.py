import pytest

from hipengine.kernels.registry import KernelKey
from hipengine.runtime import gguf_linear as linear
from scripts.qwen4exp_halo_box_campaign_ab import _apply_mode


@pytest.mark.parametrize(('rows', 'k', 'n', 'expected'), [
    (512, 2048, 8192, 8),
    (772, 4096, 2048, 4),
    (773, 4096, 2048, 0),
    (504, 2048, 512, 0),
    (4096, 8192, 256, 8),
    (4096, 2048, 10240, 0),
    (4104, 2048, 8192, 0),
])
def test_owned_qwen4_checked_dense_q8_schedule(monkeypatch, rows, k, n, expected):
    wave = linear.GGUFLinearDispatch(KernelKey(
        'hip_gfx1151', 'linear', 'gguf_q8_0',
        'coltile8_rowbatch4_wave_scale_f32_f32_out',
    ), 'raw')
    parent = 'coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out'
    checked = f'coltile8_rowbatch{expected}_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out'
    shape = dict(rows=rows, in_features=k, out_features=n)
    monkeypatch.setattr(linear, 'is_registered', lambda key: True)
    dispatch = linear._raw_k_coltile_pipelined_dispatch
    assert dispatch(wave, **shape).key.variant == parent
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_checked'):
        assert dispatch(wave, **shape).key.variant == (checked if expected else parent)
        with linear.q8_dpp_reduction_session(False):
            assert dispatch(wave, **shape).key.variant == parent.replace('_dpp', '')
        monkeypatch.setattr(linear, 'is_registered', lambda key: 'checked_full_rows' not in key.variant)
        assert dispatch(wave, **shape).key.variant == parent
    assert dispatch(wave, **shape).key.variant == parent


@pytest.mark.parametrize(('rows', 'k', 'n', 'fixed'), [
    (512, 512, 2048, True),
    (1032, 4096, 2048, True),
    (4096, 4096, 2048, True),
    (504, 512, 2048, False),
    (1036, 4096, 2048, False),
    (4096, 2048, 8192, False),
    (4104, 4096, 2048, False),
    (1, 4096, 2048, False),
])
def test_owned_qwen4_fixed_dense_q8_schedule(monkeypatch, rows, k, n, fixed):
    wave = linear.GGUFLinearDispatch(KernelKey(
        'hip_gfx1151', 'linear', 'gguf_q8_0',
        'coltile8_rowbatch4_wave_scale_f32_f32_out',
    ), 'raw')
    shape = dict(rows=rows, in_features=k, out_features=n)
    dispatch = linear._raw_k_coltile_pipelined_dispatch
    variant = 'coltile8_rowbatch8_wave_scale_pipelined_dpp_fixed_f32_f32_out'
    monkeypatch.setattr(linear, 'is_registered', lambda key: True)
    assert dispatch(wave, **shape).key.variant != variant
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_checked'):
        assert dispatch(wave, **shape).key.variant != variant
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_fixed'):
        chosen = dispatch(wave, **shape).key.variant
        assert (chosen == variant) == fixed
        if fixed:
            monkeypatch.setattr(linear, 'is_registered', lambda key: key.variant != variant)
            assert dispatch(wave, **shape).key.variant == (
                'coltile8_rowbatch8_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out'
            )
        with linear.q8_dpp_reduction_session(False):
            assert dispatch(wave, **shape).key.variant == (
                'coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out'
            )


@pytest.mark.parametrize(('rows', 'k', 'n', 'eligible'), [
    (512, 2048, 8192, False), (1032, 2048, 8192, False),
    (2048, 2048, 8192, True), (3072, 2048, 8192, True),
    (3096, 2048, 8192, True), (4096, 2048, 8192, True),
    (3100, 2048, 8192, False), (4104, 2048, 8192, False),
    (4096, 2048, 4096, False),
])
def test_owned_qwen4_grouped_q8_workgroup_order(monkeypatch, rows, k, n, eligible):
    wave = linear.GGUFLinearDispatch(KernelKey(
        'hip_gfx1151', 'linear', 'gguf_q8_0',
        'coltile8_rowbatch4_wave_scale_f32_f32_out',
    ), 'raw')
    shape = dict(rows=rows, in_features=k, out_features=n)
    dispatch = linear._raw_k_coltile_pipelined_dispatch
    grouped = 'coltile8_rowbatch8_wave_scale_pipelined_dpp_group4_f32_f32_out'
    monkeypatch.setattr(linear, 'is_registered', lambda key: True)
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_fixed'):
        parent = dispatch(wave, **shape)
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_fixed_group4'):
        chosen = dispatch(wave, **shape)
        assert (chosen.key.variant == grouped) == eligible
        monkeypatch.setattr(linear, 'is_registered', lambda key: key.variant != grouped)
        assert dispatch(wave, **shape) == parent
        with linear.q8_dpp_reduction_session(False):
            assert dispatch(wave, **shape).key.variant == (
                'coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out'
            )


@pytest.mark.parametrize(('rows', 'k', 'n', 'eligible'), [
    (512, 2048, 4096, False), (992, 2048, 8192, False),
    (1024, 2048, 4096, True), (1032, 2048, 8192, False),
    (1056, 2048, 8192, True), (4096, 2048, 4096, True),
    (4128, 2048, 8192, False), (4096, 4096, 2048, False),
])
def test_owned_qwen4_q8_block_stage(monkeypatch, rows, k, n, eligible):
    wave = linear.GGUFLinearDispatch(KernelKey(
        'hip_gfx1151', 'linear', 'gguf_q8_0', 'coltile8_rowbatch4_wave_scale_f32_f32_out',
    ), 'raw')
    shape = dict(rows=rows, in_features=k, out_features=n)
    dispatch = linear._raw_k_coltile_pipelined_dispatch
    stage = 'coltile8_rowbatch8_dpp_block_stage4_f32_f32_out'
    monkeypatch.setattr(linear, 'is_registered', lambda key: True)
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_fixed_group4'):
        parent = dispatch(wave, **shape)
        assert parent.key.variant != stage
    with linear.raw_k_prefill_variant_session('coltile8_wave_scale_fixed_group4_stage'):
        assert (dispatch(wave, **shape).key.variant == stage) == eligible
        monkeypatch.setattr(linear, 'is_registered', lambda key: key.variant != stage)
        assert dispatch(wave, **shape) == parent
        with linear.q8_dpp_reduction_session(False):
            assert dispatch(wave, **shape).key.variant == 'coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out'


def test_wave_route_is_registry_checked_and_preserves_other_variants(monkeypatch):
    base = linear.GGUFLinearDispatch(
        KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "coltile8_rowbatch4_f32_f32_out"), "raw"
    )
    select = linear._raw_k_wave_scale_dispatch
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    assert select(base, enabled=False) is base
    assert select(base, enabled=True).key.variant == "coltile8_rowbatch4_wave_scale_f32_f32_out"
    other = linear.GGUFLinearDispatch(KernelKey("hip_gfx1151", "linear", "gguf_q8_0", "mmq"), "raw")
    assert select(other, enabled=True) is other
    monkeypatch.setattr(linear, "is_registered", lambda key: False)
    assert select(base, enabled=True) is base


@pytest.mark.parametrize("mode", ["before", "after"])
def test_ab_does_not_publish_wave_process_key(mode):
    env = {"other": "unchanged"}
    _apply_mode(mode, environment=env, route_package="q8-wave-scale")
    assert env == {"other": "unchanged"}


def test_pipelined_upgrade_is_registry_checked_and_leaf_only(monkeypatch):
    wave = linear.GGUFLinearDispatch(
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q8_0",
            "coltile8_rowbatch4_wave_scale_f32_f32_out",
        ),
        "raw",
    )
    upgrade = linear._raw_k_coltile_pipelined_dispatch
    # rows=1 (decode) is outside the checked full-row window, so this test
    # exercises the DPP/pipelined chain exactly as before that variant existed.
    shape = {"rows": 1, "in_features": 2560, "out_features": 10240}
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION", raising=False)
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_Q8_DPP_CHECKED_FULL_ROWS", raising=False)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    assert upgrade(wave, **shape).key.variant == (
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out"
    )
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION", "0")
    with linear.q8_dpp_reduction_session(False):
        assert upgrade(wave, **shape).key.variant == (
            "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out"
        )
    monkeypatch.setattr(linear, "is_registered", lambda key: "_dpp_" not in key.variant)
    assert upgrade(wave, **shape).key.variant == (
        "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out"
    )
    monkeypatch.setattr(linear, "is_registered", lambda key: True)
    # The unscaled exact parent and every other route keep their variant, so the
    # registered strict fallback chain and the dense-wide parents are untouched.
    for variant in (
        "coltile8_rowbatch4_f32_f32_out",
        "mmq128_token64_q8_1_d4x3_guarded_f32_f32_out",
        "prefill_f32_f32_out",
    ):
        other = linear.GGUFLinearDispatch(
            KernelKey("hip_gfx1151", "linear", "gguf_q8_0", variant), "raw"
        )
        assert upgrade(other, **shape) is other
    non_raw = linear.GGUFLinearDispatch(wave.key, "wmma_raw")
    assert upgrade(non_raw, **shape) is non_raw
    monkeypatch.setattr(linear, "is_registered", lambda key: False)
    assert upgrade(wave, **shape) is wave


def test_checked_full_rows_upgrade_is_shape_gated_and_owner_opt_out(monkeypatch):
    wave = linear.GGUFLinearDispatch(
        KernelKey(
            "hip_gfx1151", "linear", "gguf_q8_0",
            "coltile8_rowbatch4_wave_scale_f32_f32_out",
        ),
        "raw",
    )
    upgrade = linear._raw_k_coltile_pipelined_dispatch
    qualified = {"rows": 4096, "in_features": 2560, "out_features": 10240}
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION", raising=False)
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_Q8_DPP_CHECKED_FULL_ROWS", raising=False)
    monkeypatch.setattr(linear, "is_registered", lambda key: True)

    # Qualified prefill shape: the checked full-row sibling claims the launch.
    assert upgrade(wave, **qualified).key.variant == (
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
    )
    # The retired opt-out cannot change shape selection.
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q8_DPP_CHECKED_FULL_ROWS", "0")
    assert upgrade(wave, **qualified).key.variant == (
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_checked_full_rows_f32_f32_out"
    )
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_Q8_DPP_CHECKED_FULL_ROWS", raising=False)

    # The DPP family opt-out skips the checked sibling too: it is downstream of
    # the DPP leaf in the degradation chain.
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_Q8_DPP_REDUCTION", "0")
    with linear.q8_dpp_reduction_session(False):
        assert upgrade(wave, **qualified).key.variant == (
            "coltile8_rowbatch4_wave_scale_pipelined_f32_f32_out"
        )

    # Unqualified shapes keep the plain DPP leaf: decode rows, sub-512 rows and
    # geometry outside the declared dense Q8_0 set.
    for shape in (
        {"rows": 1, "in_features": 2560, "out_features": 10240},
        {"rows": 508, "in_features": 2560, "out_features": 10240},
        {"rows": 4096, "in_features": 2048, "out_features": 10240},
    ):
        assert upgrade(wave, **shape).key.variant == (
            "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out"
        )

    # Registry guard: an unregistered checked key degrades to the DPP parent.
    monkeypatch.setattr(
        linear, "is_registered",
        lambda key: "checked_full_rows" not in key.variant,
    )
    assert upgrade(wave, **qualified).key.variant == (
        "coltile8_rowbatch4_wave_scale_pipelined_dpp_f32_f32_out"
    )
