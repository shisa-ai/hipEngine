"""Geometry, workspace layout and fail-closed contracts for the stream-K sibling."""

import pytest

from hipengine.kernels.hip_gfx1100.quant import gguf_q8_0_dense_wide as dw
from hipengine.runtime.gguf_linear import (
    wide_f16_activation_session,
    wide_f16_activation_workspace,
)


def test_streamk_plan_is_geometry_only_and_covers_the_long_k_window():
    slots = 2 * 40 * 128 * 128 * 4
    assert dw.dense_wide_streamk_slots_needed(512, 10240, 320) == slots
    assert dw.dense_wide_streamk_slots_needed(1024, 10240, 320) == slots
    assert dw.dense_wide_streamk_slots_needed(512, 10240, 512) == slots
    assert dw.dense_wide_streamk_slots_needed(128, 4096, 128) == slots
    # Row window, K threshold and underfilled-grid gate.
    assert dw.dense_wide_streamk_slots_needed(9, 10240, 320) == slots
    assert dw.dense_wide_streamk_slots_needed(8, 10240, 320) == 0
    assert dw.dense_wide_streamk_slots_needed(1025, 10240, 320) == 0
    assert dw.dense_wide_streamk_slots_needed(512, 2048, 320) == 0
    assert dw.dense_wide_streamk_slots_needed(512, 10240, 2560) == 0
    assert dw.dense_wide_streamk_slots_needed(512, 10240, 4096) == 0


def test_streamk_workspace_is_a_disjoint_tail_of_the_activation_workspace():
    slots = 2 * 40 * 128 * 128 * 4
    activation = 10_000
    with wide_f16_activation_session(
            workspace_ptr=4096, workspace_nbytes=activation + slots,
            streamk_nbytes=slots):
        workspace = wide_f16_activation_workspace()
        assert workspace is not None
        assert workspace.nbytes == activation
        assert workspace.streamk_ptr == 4096 + activation
        assert workspace.streamk_nbytes == slots
    with pytest.raises(ValueError, match="tail layout"):
        with wide_f16_activation_session(
                workspace_ptr=4096, workspace_nbytes=16, streamk_nbytes=slots):
            pass
    with pytest.raises(ValueError, match="stream-K workspace"):
        with wide_f16_activation_session(
                workspace_ptr=4096, workspace_nbytes=activation + slots + 1,
                streamk_nbytes=slots):
            pass


def test_streamk_workspace_is_fail_closed_and_variant_scoped():
    with pytest.raises(ValueError, match="only accepted"):
        dw._launch(
            "hipengine_gguf_q8_0_dense_wide256_f16in_f32_f32_out",
            1, 2, 3, 512, 10240, 320,
            streamk_ptr=4096, streamk_nbytes=1 << 20,
        )
    with pytest.raises(ValueError, match="invalid stream-K slot workspace"):
        dw._WRAPPERS["dense_wide128x128_f16in_f32_f32_out"](
            1, 2, 3, 512, 10240, 320,
            streamk_ptr=4096, streamk_nbytes=16,
        )
