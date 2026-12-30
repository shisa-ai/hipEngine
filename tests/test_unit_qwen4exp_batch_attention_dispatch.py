"""Capability-based exact attention selection for shared-batch decode."""
import pytest

import hipengine.runtime.qwen4_exp_batch_qsa as qsa
from hipengine.runtime import qwen4_exp_runner as runner


@pytest.mark.parametrize('rows,stride,heads,registered,expected', [
    (1, 2063, 16, True, True), (3, 512, 16, True, True), (8, 4096, 16, True, True),
    (9, 2063, 16, True, False), (2, 4097, 16, True, False),
    (5, 2063, 24, True, False), (4, 2063, 16, False, False),
])
def test_ordered_narrow_prefill_key(monkeypatch, rows, stride, heads, registered, expected):
    monkeypatch.setattr(runner, 'is_registered', lambda key: registered)
    key = runner._ordered_narrow_qsa_key('hip_gfx1100', rows, stride, 256, heads, 2, 256)
    assert (key is not None) is expected


@pytest.mark.parametrize('stride,split', [(127, False), (128, True), (2051, True), (4096, True)])
def test_split_narrow_key_requires_enablement_and_registration(monkeypatch, stride, split):
    for available in (False, True):
        monkeypatch.setattr(runner, 'is_registered', lambda key: available or
                            key.variant == runner.QSA_ORDERED_ROWS_VARIANT)
        for enabled in (False, True):
            key = runner._ordered_narrow_qsa_key('hip_gfx1100', 4, stride, 256, 16, 2, 256,
                                                 split_sparse=enabled)
            assert (key.variant == runner.QSA_SPLIT_VARIANT) is (split and available and enabled)
            # 24 heads have the split only.
            wide = runner._ordered_narrow_qsa_key('hip_gfx1100', 4, stride, 256, 24, 2, 256, split_sparse=enabled)
            assert (wide is not None) is (split and available and enabled)


@pytest.mark.parametrize("query_heads,kv_heads", [(24, 2), (8, 2), (2, 1)])
def test_compatible_geometry_selects_registered_head_pair(query_heads, kv_heads):
    fn, variant = qsa.batch_qsa_attention_implementation(
        head_dim=256, block_size=256, query_heads=query_heads, kv_heads=kv_heads,
    )
    assert fn is qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_h256_head_pair_rows_f32
    assert variant == "strict_h256_head_pair_rows_spans"


@pytest.mark.parametrize("rows,sparse,stride,workspace,registered,expected", [
    (1, True, 2063, True, True, True),
    (2, True, 2063, True, True, False),
    (1, False, 2063, True, True, False),
    (1, True, 4097, True, True, False),
    (1, True, 2063, False, True, False),
    (1, True, 2063, True, False, False),
])
def test_ordered_c1_preserves_batch_and_storage_fallbacks(monkeypatch, rows, sparse, stride, workspace, registered, expected):
    monkeypatch.setattr(qsa, "is_registered", lambda key: registered)
    key = qsa._ordered_c1_key(
        backend="hip_gfx1151", rows=rows, device_selection=sparse,
        selected_stride=stride, head_dim=256, block_size=256, query_heads=16,
        kv_heads=2, workspace_bytes=(16 * stride * 12 if workspace else 0),
    )
    assert (key is not None) is expected


@pytest.mark.parametrize("rows,dense,stride,expected", [
    (1, True, 2051, True),
    (2, True, 2051, False),
    (1, False, 2051, False),
    (1, True, 4097, False),
])
def test_ordered_c1_accepts_staged_dense_selection(monkeypatch, rows, dense, stride, expected):
    monkeypatch.setattr(qsa, "is_registered", lambda key: True)
    key = qsa._ordered_c1_key(
        backend="hip_gfx1151", rows=rows, device_selection=False, dense_selection=dense,
        selected_stride=stride, head_dim=256, block_size=256, query_heads=16,
        kv_heads=2, workspace_bytes=16 * stride * 12,
    )
    assert (key is not None) is expected


@pytest.mark.parametrize("changed", [
    {"head_dim": 128}, {"block_size": 128}, {"query_heads": 6},
    {"kv_heads": 0}, {"query_heads": 0}, {"query_heads": 5},
])
def test_other_geometries_keep_strict_rows(changed):
    shape = dict(head_dim=256, block_size=256, query_heads=24, kv_heads=2)
    shape.update(changed)
    fn, variant = qsa.batch_qsa_attention_implementation(**shape)
    assert fn is qsa.qwen4_exp_qsa_sparse_attention_paged_bf16_rows_f32
    assert variant == "strict_rows_spans"


@pytest.mark.parametrize("change,expected", [
    ({}, True), ({"rows": 64}, True), ({"query_heads": 24, "rows": 40}, True), ({"rows": 65}, False),
    ({"query_heads": 8}, False), ({"head_dim": 128}, False), ({"block_size": 128}, False), ({"stride": 127}, False),
    ({"enabled": False}, False), ({"registered": False}, False), ({"room": 63}, False),
])
def test_shared_steps_split_the_positions_where_the_plan_has_it(monkeypatch, change, expected):
    from types import SimpleNamespace as NS

    case = dict(rows=8, query_heads=16, kv_heads=2, head_dim=256, block_size=256, stride=2051, enabled=True,
                registered=True, room=64) | change
    enabled, registered, room = case.pop("enabled"), case.pop("registered"), case.pop("room")
    asked = []
    monkeypatch.setattr(qsa, "is_registered", lambda key: asked.append(key) or registered)
    monkeypatch.setattr(qsa, "resolve", lambda **key: "split")
    weights = NS(projections={"attn_output": NS(backend="hip_gfx1151")})
    # Room for 64 rows of 16 heads, or for fewer.
    workspace = NS(ptr=4096, nbytes=max(case["rows"], 1) * case["query_heads"] * case["stride"] * 12 * room // 64)
    chosen = qsa._split_rows_attention(weights, NS(split_sparse=enabled, split_workspace=workspace), **case)
    assert (chosen is not None) is expected
    if expected:
        kernel, options = chosen
        stats, partials = options["workspace"]
        assert kernel == "split" and asked[0].backend == "hip_gfx1151" and asked[0].variant == qsa.QSA_SPLIT_VARIANT
        assert stats.ptr == 4096 and partials.ptr == 4096 + stats.nbytes and partials.nbytes == 2 * stats.nbytes
