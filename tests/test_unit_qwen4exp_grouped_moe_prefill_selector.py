"""R0146: the superseded grouped-MoE prefill switch is gone.

``HIPENGINE_QWEN4_EXP_Q5_K_IU8_EXACT`` is the exact, own-selector layer-2 Q5_K
route (``benchmarks/results/2026-09-09-framework-qwen4exp-q5k-iu8-*``), and the
certified WMMA-MoE27 transport is the owner field
``production_moe_prefill_enabled`` with its capability layer list. The grouped-WMMA Q5_K candidate those routes
replaced failed its complete profile gate
(``benchmarks/results/2026-08-31-...p1-layer2-grouped-profile-rejected.json``:
``status: rejected_correctness_default_off``, binding ``prefill_last`` /
``prefill_to_c1`` mean KL 0.0011791 > 0.001, ``next`` = pursue a new exact/T1
Q5_K dataflow), so its selector is removed rather than left default-off.

These are source-level assertions because the selector's only effect was to
enter the grouped branch inside ``run_qwen4_exp_moe``; the branch itself stays
covered by the device tests.
"""

from __future__ import annotations

import inspect

from hipengine.runtime import qwen4_exp_runner

RETIRED = "HIPENGINE_QWEN4_EXP_GROUPED_MOE_PREFILL"


def _grouped_selection_expression(source: str) -> str:
    """Return the ``grouped_prefill = (...)`` expression text."""

    start = source.index("grouped_prefill = (")
    depth = 0
    for offset, character in enumerate(source[start:], start):
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
            if depth == 0:
                return source[start:offset + 1]
    raise AssertionError("unterminated grouped_prefill expression")


def test_runner_no_longer_reads_the_retired_grouped_moe_prefill_switch() -> None:
    source = inspect.getsource(qwen4_exp_runner.run_qwen4_exp_moe)

    assert RETIRED not in source
    assert "GROUPED_MOE_PREFILL" not in source


def test_shared_gate_requires_matching_raw_weights_and_narrow_verification():
    from types import SimpleNamespace

    from hipengine.kernels.hip_gfx1100.qwen4_exp import register_qwen4_exp_kernels

    register_qwen4_exp_kernels()
    runner = qwen4_exp_runner

    def weight(quant='gguf_q8_0', layout=runner.LAYOUT_RAW_GGUF, backend='hip_gfx1100'):
        return SimpleNamespace(backend=backend, spec=SimpleNamespace(quant_key=quant, layout=layout))

    select = runner._shared_verify_gate_kernel
    gate = weight()
    assert select(gate, gate, 3, 2048, 512) is None
    assert select(gate, gate, 1, 2048, 512) is None
    token = runner.AR_CAPTURE.set(True)
    try:
        assert callable(select(gate, gate, 1, 2048, 512))
        assert select(gate, gate, 2, 2048, 512) is None
    finally:
        runner.AR_CAPTURE.reset(token)
    scope = runner._GDN_STATE_ROWS_CAPTURE
    token = scope.set({})
    try:
        for rows in (2, 3, 4):
            assert callable(select(gate, gate, rows, 2048, 512))
        for rows in (1, 9, 16):
            assert select(gate, gate, rows, 2048, 512) is None
        for up in (weight('gguf_q5_k'), weight(layout='packed'), weight(backend='other')):
            assert select(gate, up, 3, 2048, 512) is None
        assert select(gate, gate, 3, 2560, 512) is None
        assert select(gate, gate, 3, 2048, 640) is None
        other = weight('gguf_q5_k')
        assert select(other, other, 3, 2048, 512) is None
    finally:
        scope.reset(token)


def test_verify_combine_requires_grouped_eight_way_rows_and_registered_backend():
    select = qwen4_exp_runner._verify_combine_kernel
    assert select('hip_gfx1100', 3, 8) is None
    scope = qwen4_exp_runner._GDN_STATE_ROWS_CAPTURE
    token = scope.set({})
    try:
        for rows in (1, 2, 3, 4, 5, 8):
            assert callable(select('hip_gfx1100', rows, 8))
        for rows, top_k in ((0, 8), (9, 8), (3, 7), (3, 9)):
            assert select('hip_gfx1100', rows, top_k) is None
        assert select('unregistered_backend', 3, 8) is None
    finally:
        scope.reset(token)


def test_compact_map_requires_one_wave_and_one_tile_per_expert():
    select = qwen4_exp_runner._verify_map_kernel
    args = ('hip_gfx1100', 256)
    assert select(*args, 4, 32) is None
    scope = qwen4_exp_runner._GDN_STATE_ROWS_CAPTURE
    token = scope.set({})
    try:
        for rows, lanes in ((2, 16), (3, 24), (4, 32), (16, 32)):
            assert callable(select(*args, rows, lanes))
        assert select(*args, 3, 33) is None
        assert select(*args, 17, 17) is None
        assert select('hip_gfx1100', 128, 3, 24) is None
        assert select('unregistered_backend', 256, 3, 24) is None
    finally:
        scope.reset(token)


def test_grouped_selection_is_not_an_environment_switch() -> None:
    """The grouped branch is selected by route predicates and state, not env."""

    grouped = _grouped_selection_expression(
        inspect.getsource(qwen4_exp_runner.run_qwen4_exp_moe)
    )

    assert "os.environ" not in grouped
    # The exact Q5_K owner and the certified WMMA-MoE27 transport remain.
    assert "q5_k_iu8_exact" in grouped
    assert "production_grouped_moe" in grouped
    assert "exact_grouped_q4_gate" in grouped
    assert "exact_grouped_down" in grouped
    assert "routed_f16" in grouped
