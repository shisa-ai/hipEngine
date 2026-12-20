"""An instance-owned mapping hint must survive remap without affecting data."""

import mmap
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.loading.qwen4_exp_materialize import Qwen4ExpPLEMMapTable
from tests._qwen4_exp_ple_fixtures import _iq4_nl_rows, _ple_tensor


def make_table(count=3):
    values = _iq4_nl_rows(tuple(float(i % 3 + 1) for i in range(count)))
    mappings = []

    class Raw:
        shape = values.shape

        def __init__(self):
            self.advice = []
            self._mmap = SimpleNamespace(madvise=self.advice.append, close=lambda: None)
            mappings.append(self)

        def __getitem__(self, ids):
            return values[ids]

    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: Raw()), _ple_tensor(count), semantic_rows=count,
    )
    return table, mappings


def test_mapping_policy_is_instance_owned_and_survives_remap():
    table, mappings = make_table()
    other, other_mappings = make_table()
    expected = table.gather_rows([2, 0, 2])
    assert table.configure_mapping_access("random")
    table.advise_cache("cold")
    assert mappings[0].advice == [mmap.MADV_RANDOM, mmap.MADV_DONTNEED]
    assert mappings[1].advice == [mmap.MADV_RANDOM]
    assert not other_mappings[0].advice
    assert table.gather_rows([2, 0, 2]).tobytes() == expected.tobytes()
    table.enable_telemetry()
    assert table.telemetry()["mapping_access_default"] == "random"
    assert table.telemetry()["mapping_access_applied"] is True
    table.close()
    other.close()


def test_explicit_normal_fallback_and_invalid_policy():
    table, mappings = make_table()
    table.configure_mapping_access("random")
    table.configure_mapping_access("normal")
    with pytest.raises(ValueError):
        table.configure_mapping_access("invalid")
    table.advise_cache("cold")
    assert mappings[-1].advice == [mmap.MADV_NORMAL]


def test_full_cache_warm_temporarily_restores_sequential_access():
    table, mappings = make_table()
    table.configure_mapping_access("random")
    table.warm_page_cache(chunk_rows=2)
    assert mappings[0].advice == [mmap.MADV_RANDOM, mmap.MADV_SEQUENTIAL, mmap.MADV_RANDOM]


def test_long_unique_cold_remap_and_full_warm_preserve_rows():
    table, mappings = make_table(1025)
    other, _ = make_table(1025)
    indices = np.random.default_rng(41).permutation(1025)
    expected = other.gather_rows(indices)
    try:
        for mode in ("random", "normal"):
            assert table.configure_mapping_access(mode)
            table.advise_cache("cold")
            np.testing.assert_array_equal(table.gather_rows(indices), expected)
            table.warm_page_cache(chunk_rows=73)
            np.testing.assert_array_equal(table.gather_rows(indices), expected)
            assert mappings[-1].advice[-1] == (
                mmap.MADV_RANDOM if mode == "random" else mmap.MADV_NORMAL)
    finally:
        table.close()
        other.close()


def test_background_warm_temporarily_uses_sequential_mapping_advice():
    table, mappings = make_table(8)
    assert table.configure_mapping_access("random")
    table.start_background_warm_page_cache(
        chunk_rows=2,
        min_available_bytes=0,
        available_memory=lambda: 1 << 40,
    )
    assert table.wait_for_background_warm_page_cache(timeout=2.0)
    assert mappings[0].advice == [
        mmap.MADV_RANDOM, mmap.MADV_SEQUENTIAL, mmap.MADV_RANDOM
    ]
    assert table.page_cache_warm_status()["complete"] is True
    table.close()


def test_missing_mapping_capability_is_a_safe_fallback():
    values = _iq4_nl_rows((1., 2., 3.))
    table = Qwen4ExpPLEMMapTable(
        SimpleNamespace(tensor_data=lambda _: values), _ple_tensor(3), semantic_rows=3,
    )
    assert table.configure_mapping_access("random") is False
    np.testing.assert_array_equal(table.gather_rows([0]), np.full((1, 160), -127., np.float32))


def test_production_binder_selects_random_with_strict_and_inert_process_input(monkeypatch):
    from hipengine.execution_profiles import ExecutionProfile
    from hipengine.generation.qwen4_exp_profiles import (
        _bind, _production_selections, _f16_route_selections, _strict_selections,
    )
    import os

    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_PLE_MAPPING_ACCESS", raising=False)
    calls = []
    table = SimpleNamespace(configure_mapping_access=lambda mode: calls.append(mode))
    generator = SimpleNamespace(_resident=SimpleNamespace(ple_table=table))
    profile = SimpleNamespace(
        manifest_sha256="test", profile=ExecutionProfile.PRODUCTION,
        fell_back_to_strict=False, manifest={
            "quant": "gguf_ud_q4_k_xl", "selections": [
                {"layer": r.layer, "scope": r.scope, "selected_variant": r.selected_variant,
                 "registry_quant": r.registry_quant}
                for r in _f16_route_selections()
            ],
        },
    )
    _bind(generator, profile, production=True)
    # The UD production composition enables the direct F16 route, whose
    # binder owns the row-split GDN variant. The multi-column route remains
    # the production owner for non-F16 quantizations below.
    assert generator.gdn_colwarps_prefill is True
    assert generator.gdn_tile16_variant == "qwen4exp_gdn_rowsplit_prefill"
    assert "HIPENGINE_QWEN4_EXP_GDN_COLWARPS_PREFILL" not in os.environ
    assert "HIPENGINE_QWEN4_EXP_GDN_TILE16_VARIANT" not in os.environ
    profile.manifest["selections"] = [
        {"layer": r.layer, "scope": r.scope, "selected_variant": r.selected_variant,
         "registry_quant": r.registry_quant}
        for r in _strict_selections(recovery=True)
    ]
    _bind(generator, profile, production=False)
    assert generator.gdn_tile16_variant is None
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_PLE_MAPPING_ACCESS", "normal")
    profile.manifest["selections"] = [
        {"layer": r.layer, "scope": r.scope, "selected_variant": r.selected_variant,
         "registry_quant": r.registry_quant}
        for r in _f16_route_selections()
    ]
    _bind(generator, profile, production=True)
    assert calls == ["random", "normal", "random"]
    monkeypatch.delenv("HIPENGINE_QWEN4_EXP_PLE_MAPPING_ACCESS")
    profile.manifest["quant"] = "gguf_q4_k_m"
    profile.manifest["selections"] = [
        {"layer": r.layer, "scope": r.scope, "selected_variant": r.selected_variant}
        for r in _production_selections()
    ]
    _bind(generator, profile, production=True)
    # The multi-column route supersedes the DPP route (measured 1.34x-1.68x at
    # Hk16/Hv48/Dk=Dv=128 on gfx1151, NMSE ~1.8e-14). This is the profile whose
    # colwarps gate is open, so this is where the binding has to appear. This test
    # pins the binding, so it moves with the default.
    assert generator.gdn_colwarps_prefill is True
    assert generator.gdn_tile16_variant == "qwen4exp_gdn_tiled16_multi_prefill"
    assert calls[-1] == "normal"
