"""Scope, fallback and ordered-tree checks for the GR DPP candidate."""

from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pytest

from hipengine.kernels.registry import KernelKey
from hipengine.runtime import qwen4_exp_runner as runner

from scripts.qwen4exp_halo_box_campaign_ab import (
    _apply_mode, build_parser, gr_dpp_expected_calls, route_scope,
)
from scripts.qwen4exp_row4_state_gate import apply_state_gate_mode

PARENT = "coltile2_branch4_rowbatch4_wave_scale_f32_exact"
DPP = "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact"
K320_FULL = "coltile2_branch4_rowbatch4_wave_scale_dpp_k320_full_rows_f32_exact"


def test_dpp_route_is_opt_in_and_keeps_scope(monkeypatch):
    base = KernelKey("hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
                     "coltile2_branch4_rowbatch4_f32_exact")
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    # The DPP sibling is the owning runner's decision, not a process switch:
    # an unbound caller keeps the published wave-scale owner.
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=512, branches=4, published=True).variant == PARENT
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=9, branches=4, dpp=True).variant == DPP
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=8, branches=4, dpp=True) == base
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=512, branches=2, dpp=True) == base
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant != DPP)
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=512, branches=4, dpp=True).variant == PARENT
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert runner._qwen4_exp_gr_wave_scale_key(
        base, rows=512, branches=4, dpp=True) == base
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GR_K320_FULL_ROWS", "0")
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        KernelKey(base.backend, base.layer, base.quant, DPP),
        rows=512, branches=4, low_rank=320,
    ).variant == K320_FULL
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GR_K320_FULL_ROWS", "1")
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        KernelKey(base.backend, base.layer, base.quant, DPP),
        rows=512, branches=4, low_rank=320
    ).variant == K320_FULL
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        KernelKey(base.backend, base.layer, base.quant, DPP),
        rows=1024, branches=4, low_rank=320
    ).variant == K320_FULL
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        KernelKey(base.backend, base.layer, base.quant, DPP),
        rows=4096, branches=4, low_rank=320
    ).variant == K320_FULL
    for rows, branches, low_rank in ((257, 4, 320), (512, 2, 320), (512, 4, 321)):
        assert runner._qwen4_exp_gr_k320_full_rows_key(
            KernelKey(base.backend, base.layer, base.quant, DPP),
            rows=rows, branches=branches, low_rank=low_rank
        ) == KernelKey(base.backend, base.layer, base.quant, DPP)
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant != K320_FULL)
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        KernelKey(base.backend, base.layer, base.quant, DPP),
        rows=512, branches=4, low_rank=320
    ).variant == DPP


@pytest.mark.parametrize("rows,k,branches,hidden,selected", [
    (8, 256, 4, 2048, False), (9, 256, 4, 2048, False), (12, 256, 4, 2048, True), (256, 256, 4, 2048, True),
    (260, 256, 4, 2048, True), (780, 256, 4, 2048, True),
    (4096, 256, 4, 2048, True), (4100, 256, 4, 2048, False),
    (512, 320, 4, 2048, False), (512, 256, 4, 2560, False),
    (512, 256, 2, 2048, False),
])
def test_k256_route_scope_and_missing_registration(monkeypatch, rows, k, branches, hidden, selected):
    base = KernelKey("hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0", DPP)
    shape = dict(rows=rows, branches=branches, low_rank=k, hidden=hidden)
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    want = DPP.replace("dpp_f32", "dpp_k256_full_rows_f32") if selected else DPP
    parallel = want.replace("full_rows_f32", "full_rows_parallel_f32")
    assert runner._qwen4_exp_gr_k256_full_rows_key(base, **shape).variant == parallel
    monkeypatch.setattr(runner, "is_registered", lambda key: key.variant != parallel)
    assert runner._qwen4_exp_gr_k256_full_rows_key(base, **shape).variant == want
    monkeypatch.setattr(runner, "is_registered", lambda key: False)
    assert runner._qwen4_exp_gr_k256_full_rows_key(base, **shape) == base


def test_k320_route_ignores_retired_environment(monkeypatch):
    base = KernelKey("hip_gfx1151", "linear+gr_gated_mean", "gguf_q8_0",
                     "coltile2_branch4_rowbatch4_wave_scale_dpp_f32_exact")
    monkeypatch.setenv("HIPENGINE_QWEN4_EXP_GR_K320_FULL_ROWS", "0")
    monkeypatch.setattr(runner, "is_registered", lambda key: True)
    assert runner._qwen4_exp_gr_k320_full_rows_key(
        base, rows=512, branches=4, low_rank=320
    ).variant == K320_FULL


@pytest.mark.parametrize("mode", ["before", "after"])
def test_benchmark_binds_the_owner_and_writes_no_flag(mode):
    env = {"HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE": "1", "other": "untouched"}
    _apply_mode(mode, route_package="gr-dpp-reduction", environment=env)
    # The arm is request-local runner state, so neither the campaign mode nor
    # the state gate writes a process key for it.
    assert env == {"HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE": "1", "other": "untouched"}
    apply_state_gate_mode(None, "gr-dpp-reduction", "1" if mode == "after" else "0",
                          "HIPENGINE_QWEN4_EXP_GR_DPP_REDUCTION", environment=env)
    assert env == {"HIPENGINE_QWEN4_EXP_GR_WAVE_SCALE": "1", "other": "untouched"}
    owner = SimpleNamespace(gr_wave_scale=True, gr_wide=True, gr_dpp_reduction=False)
    with route_scope("gr-dpp-reduction", mode, owner, environment=env):
        assert owner.gr_dpp_reduction is (mode == "after")
        assert owner.gr_wide is False
        assert owner.gr_iu8_policy.up is False
        assert "HIPENGINE_QWEN4_EXP_GR_IU8" not in env
    assert owner.gr_dpp_reduction is False
    assert owner.gr_wide is True
    assert "HIPENGINE_QWEN4_EXP_GR_IU8" not in env
    parsed = build_parser().parse_args([
        "--route-package", "gr-dpp-reduction", "--model-root", "/unused",
        "--output", "/unused.json", "--prefill-chunk-size", "4096",
    ])
    assert parsed.route_package == "gr-dpp-reduction"


@pytest.mark.parametrize("tokens,chunk,expected", [
    (512, 512, 96), (1024, 512, 192), (4096, 512, 768),
    (4096, 1024, 384), (4096, 4096, 96), (512, 4096, 96),
    (4097, 4096, 96), (4353, 4096, 192), (512, 256, 0),
])
def test_gr_dpp_engagement_counts_scope(tokens, chunk, expected):
    assert gr_dpp_expected_calls(tokens, chunk) == expected


def test_helper_publishes_the_same_ordered_lane_zero_tree():
    """Check actual helper controls, not just an independently invented tree."""
    source = (Path(__file__).parents[1] / "hipengine/kernels/hip_gfx1100/quant/gguf_k_gemv.hip").read_text()
    start = source.index("__device__ inline void h7c_reduce_wave_accumulators_dpp(",
                         source.index("__device__ inline float h7c_dpp_add_row_shl1_f32"))
    body = source[start:source.index("template <typename out_t", start)]
    controls = [int(c, 16) for c in re.findall(r"h7c_dpp_move_f32<(0x[0-9a-fA-F]+)>", body)]
    assert controls == [0x108, 0x104, 0x102]  # row_shl, not row_shr.
    assert "h7c_permlanex16_f32" in body
    assert "h7c_dpp_add_row_shl1_f32" in body
    a = list(range(32))
    for offset in (16, 8, 4, 2, 1):
        old = a
        a = [(v, old[i + offset] if i + offset < 32 else v) for i, v in enumerate(old)]
    b = [(i, i ^ 16) for i in range(32)]
    for offset in [c - 0x100 for c in controls] + [1]:
        old = b
        b = [(v, old[i + offset] if (i % 16) + offset < 16 else 0)
             for i, v in enumerate(old)]
    assert a[0] == b[0]


@pytest.mark.parametrize("seed", [11, 20261005])
def test_ordered_dpp_lane_zero_bits(seed):
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((1000, 32)) * np.exp2(
        rng.integers(-15, 15, (1000, 32)))).astype(np.float32)
    x[0] = 0
    x[1] = np.resize(np.array([1e20, 1, -1e20, -1], np.float32), 32)
    shuffle = x.copy()
    for offset in (16, 8, 4, 2, 1):
        old = shuffle.copy()
        shuffle[:, :32 - offset] += old[:, offset:]
    dpp = x + x[:, np.arange(32) ^ 16]
    for offset in (8, 4, 2, 1):
        old = dpp.copy()
        lanes = np.arange(32)
        live = (lanes % 16) + offset < 16
        dpp[:, live] += old[:, lanes[live] + offset]
    np.testing.assert_array_equal(shuffle[:, 0].view(np.uint32), dpp[:, 0].view(np.uint32))
